// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Native C++ executor for TensorWorker.TensorStream op batches.
//
// Decodes raw proto3 wire bytes for StreamRequest (run_ops_batch / run_op)
// without libprotobuf, resolves ATen operators via c10::Dispatcher, and
// dispatches via c10::OperatorHandle::callBoxed under c10::NoGradGuard
// against a per-session C++ tensor handle table.

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/function_schema.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/jit_type.h>
#include <c10/core/Device.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/GradMode.h>
#include <c10/core/Layout.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/extension.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vxpu_stream_exec {
namespace {

constexpr uint64_t kClientHandleStart = uint64_t{1} << 63;
constexpr int kMaxProtoDepth = 64;

// Canonical gRPC status codes matching grpc.StatusCode values.
constexpr int kGrpcInvalidArgument = 3;
constexpr int kGrpcNotFound = 5;
constexpr int kGrpcFailedPrecondition = 9;
constexpr int kGrpcInternal = 13;

// Execution result status codes returned to Python.
constexpr int kStatusOk = 0;
constexpr int kStatusFallback = 1;
constexpr int kStatusError = 2;

// Process-wide PyTorch enum name lookup tables populated from Python at init.
struct EnumTables {
  std::mutex mu;
  bool initialized = false;
  std::unordered_map<std::string, int64_t> dtypes;
  std::unordered_map<std::string, int64_t> layouts;
  std::unordered_map<std::string, int64_t> memory_formats;
};

EnumTables& enum_tables() {
  static EnumTables tables;
  return tables;
}

void init_enums(
    const py::dict& dtypes,
    const py::dict& layouts,
    const py::dict& memory_formats) {
  auto& t = enum_tables();
  std::lock_guard<std::mutex> lock(t.mu);
  t.dtypes.clear();
  t.layouts.clear();
  t.memory_formats.clear();
  for (auto item : dtypes) {
    std::string name = py::cast<std::string>(item.first);
    PyObject* obj = item.second.ptr();
    if (THPDtype_Check(obj)) {
      t.dtypes.emplace(
          std::move(name),
          static_cast<int64_t>(reinterpret_cast<THPDtype*>(obj)->scalar_type));
    }
  }
  for (auto item : layouts) {
    std::string name = py::cast<std::string>(item.first);
    PyObject* obj = item.second.ptr();
    if (THPLayout_Check(obj)) {
      t.layouts.emplace(
          std::move(name),
          static_cast<int64_t>(reinterpret_cast<THPLayout*>(obj)->layout));
    }
  }
  for (auto item : memory_formats) {
    std::string name = py::cast<std::string>(item.first);
    PyObject* obj = item.second.ptr();
    if (THPMemoryFormat_Check(obj)) {
      t.memory_formats.emplace(
          std::move(name),
          static_cast<int64_t>(
              reinterpret_cast<THPMemoryFormat*>(obj)->memory_format));
    }
  }
  t.initialized = true;
}

// ---------------------------------------------------------------------------
// Minimal zero-copy proto3 wire reader for worker.proto StreamRunOpsBatch.
// ---------------------------------------------------------------------------

// Validates UTF-8 according to RFC 3629 so proto3 string fields never smuggle
// invalid bytes into pybind11 std::string conversions.
bool is_valid_utf8(const uint8_t* data, size_t len) {
  size_t i = 0;
  while (i < len) {
    uint8_t c = data[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    if ((c & 0xE0) == 0xC0) {
      if (i + 1 >= len) return false;
      uint8_t c1 = data[i + 1];
      if ((c1 & 0xC0) != 0x80 || c < 0xC2) return false;
      i += 2;
    } else if ((c & 0xF0) == 0xE0) {
      if (i + 2 >= len) return false;
      uint8_t c1 = data[i + 1];
      uint8_t c2 = data[i + 2];
      if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) return false;
      if (c == 0xE0 && c1 < 0xA0) return false;       // overlong
      if (c == 0xED && c1 >= 0xA0) return false;      // UTF-16 surrogates
      i += 3;
    } else if ((c & 0xF8) == 0xF0) {
      if (i + 3 >= len) return false;
      uint8_t c1 = data[i + 1];
      uint8_t c2 = data[i + 2];
      uint8_t c3 = data[i + 3];
      if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) {
        return false;
      }
      if (c == 0xF0 && c1 < 0x90) return false;       // overlong
      if (c > 0xF4 || (c == 0xF4 && c1 >= 0x90)) return false;  // > U+10FFFF
      i += 4;
    } else {
      return false;
    }
  }
  return true;
}

class ProtoReader {
 public:
  ProtoReader(const uint8_t* data, size_t len) : ptr_(data), end_(data + len) {}

  bool eof() const { return ptr_ >= end_; }
  size_t remaining() const { return static_cast<size_t>(end_ - ptr_); }

  bool read_varint(uint64_t& out) {
    uint64_t result = 0;
    int shift = 0;
    for (int i = 0; i < 10; ++i) {
      if (ptr_ >= end_) {
        return false;
      }
      uint8_t b = *ptr_++;
      if (i == 9 && (b > 1)) {
        return false;
      }
      result |= static_cast<uint64_t>(b & 0x7Fu) << shift;
      if ((b & 0x80u) == 0) {
        out = result;
        return true;
      }
      shift += 7;
    }
    return false;
  }

  bool read_tag(uint32_t& field_number, uint32_t& wire_type) {
    uint64_t tag = 0;
    if (!read_varint(tag) || tag == 0 || tag > 0xFFFFFFFFu) {
      return false;
    }
    field_number = static_cast<uint32_t>(tag >> 3);
    wire_type = static_cast<uint32_t>(tag & 0x7u);
    return field_number != 0;
  }

  bool read_fixed64_double(double& out) {
    if (remaining() < 8) {
      return false;
    }
    uint64_t bits = 0;
    std::memcpy(&bits, ptr_, 8);
    ptr_ += 8;
    std::memcpy(&out, &bits, 8);
    return true;
  }

  bool read_length_delimited(const uint8_t*& data, size_t& len) {
    uint64_t sz = 0;
    if (!read_varint(sz) || sz > remaining()) {
      return false;
    }
    data = ptr_;
    len = static_cast<size_t>(sz);
    ptr_ += len;
    return true;
  }

  bool read_string(std::string& out) {
    const uint8_t* data = nullptr;
    size_t len = 0;
    if (!read_length_delimited(data, len)) {
      return false;
    }
    if (!is_valid_utf8(data, len)) {
      return false;
    }
    out.assign(reinterpret_cast<const char*>(data), len);
    return true;
  }

  bool read_packed_uint64(std::vector<uint64_t>& out) {
    const uint8_t* data = nullptr;
    size_t len = 0;
    if (!read_length_delimited(data, len)) {
      return false;
    }
    ProtoReader sub(data, len);
    while (!sub.eof()) {
      uint64_t v = 0;
      if (!sub.read_varint(v)) {
        return false;
      }
      out.push_back(v);
    }
    return true;
  }

 private:
  const uint8_t* ptr_;
  const uint8_t* end_;
};

// ---------------------------------------------------------------------------
// Decoded AST for StreamRunOpsBatch / StreamRunOp / OpArg.
// ---------------------------------------------------------------------------

struct ParsedArg {
  enum class Kind : uint8_t {
    Unset = 0,
    TensorHandle = 1,
    Bool = 2,
    Int = 3,
    Float = 4,
    String = 5,
    None = 6,
    Dtype = 7,
    Device = 8,
    MemoryFormat = 9,
    Layout = 10,
    Sequence = 11,
    ValueSlot = 12,
  };

  Kind kind = Kind::Unset;
  bool bool_val = false;
  int64_t int_val = 0;
  uint64_t uint_val = 0;
  double float_val = 0.0;
  std::string str_val;
  bool is_tuple = false;
  std::vector<ParsedArg> seq_items;
};

struct ParsedKwarg {
  std::string name;
  ParsedArg value;
};

struct ParsedOp {
  enum class TargetKind : uint8_t {
    Unset = 0,
    OpId = 1,
    OpName = 2,
  };

  TargetKind target = TargetKind::Unset;
  uint32_t op_id = 0;
  std::string op_name;
  std::vector<ParsedArg> args;
  std::vector<ParsedKwarg> kwargs;
  std::vector<uint64_t> output_handles;
  std::vector<uint64_t> free_handles;
};

struct ParsedBatch {
  bool is_batch = true;
  std::vector<ParsedOp> ops;
  std::vector<uint64_t> free_handles;
};

bool decode_op_arg(ProtoReader& r, ParsedArg& out, int depth);

bool decode_op_arg_list(
    ProtoReader& r,
    std::vector<ParsedArg>& items,
    bool& is_tuple,
    int depth) {
  if (depth > kMaxProtoDepth) {
    return false;
  }
  while (!r.eof()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!r.read_tag(field, wire)) {
      return false;
    }
    if (field == 1 && wire == 2) {
      const uint8_t* data = nullptr;
      size_t len = 0;
      if (!r.read_length_delimited(data, len)) {
        return false;
      }
      ProtoReader sub(data, len);
      ParsedArg item;
      if (!decode_op_arg(sub, item, depth + 1)) {
        return false;
      }
      items.push_back(std::move(item));
    } else if (field == 2 && wire == 0) {
      uint64_t v = 0;
      if (!r.read_varint(v)) {
        return false;
      }
      is_tuple = (v != 0);
    } else {
      return false;
    }
  }
  return true;
}

bool decode_op_arg(ProtoReader& r, ParsedArg& out, int depth) {
  if (depth > kMaxProtoDepth) {
    return false;
  }
  while (!r.eof()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!r.read_tag(field, wire)) {
      return false;
    }
    auto reset_other = [&]() {
      out.str_val.clear();
      out.seq_items.clear();
      out.is_tuple = false;
    };
    switch (field) {
      case 1: {  // uint64 tensor_handle
        if (wire != 0) return false;
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        reset_other();
        out.kind = ParsedArg::Kind::TensorHandle;
        out.uint_val = v;
        break;
      }
      case 2: {  // bool bool_val
        if (wire != 0) return false;
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        reset_other();
        out.kind = ParsedArg::Kind::Bool;
        out.bool_val = (v != 0);
        break;
      }
      case 3: {  // int64 int_val
        if (wire != 0) return false;
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        reset_other();
        out.kind = ParsedArg::Kind::Int;
        out.int_val = static_cast<int64_t>(v);
        break;
      }
      case 4: {  // double float_val
        if (wire != 1) return false;
        double v = 0.0;
        if (!r.read_fixed64_double(v)) return false;
        reset_other();
        out.kind = ParsedArg::Kind::Float;
        out.float_val = v;
        break;
      }
      case 5: {  // string string_val
        if (wire != 2) return false;
        reset_other();
        if (!r.read_string(out.str_val)) return false;
        out.kind = ParsedArg::Kind::String;
        break;
      }
      case 6: {  // bool none_val
        if (wire != 0) return false;
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        reset_other();
        out.kind = ParsedArg::Kind::None;
        out.bool_val = (v != 0);
        break;
      }
      case 7: {  // string dtype_val
        if (wire != 2) return false;
        reset_other();
        if (!r.read_string(out.str_val)) return false;
        out.kind = ParsedArg::Kind::Dtype;
        break;
      }
      case 8: {  // string device_val
        if (wire != 2) return false;
        reset_other();
        if (!r.read_string(out.str_val)) return false;
        out.kind = ParsedArg::Kind::Device;
        break;
      }
      case 9: {  // string memory_format_val
        if (wire != 2) return false;
        reset_other();
        if (!r.read_string(out.str_val)) return false;
        out.kind = ParsedArg::Kind::MemoryFormat;
        break;
      }
      case 10: {  // string layout_val
        if (wire != 2) return false;
        reset_other();
        if (!r.read_string(out.str_val)) return false;
        out.kind = ParsedArg::Kind::Layout;
        break;
      }
      case 11: {  // OpArgList sequence_val
        if (wire != 2) return false;
        const uint8_t* data = nullptr;
        size_t len = 0;
        if (!r.read_length_delimited(data, len)) return false;
        if (out.kind != ParsedArg::Kind::Sequence) {
          reset_other();
          out.kind = ParsedArg::Kind::Sequence;
        }
        ProtoReader sub(data, len);
        if (!decode_op_arg_list(sub, out.seq_items, out.is_tuple, depth + 1)) {
          return false;
        }
        break;
      }
      case 12: {  // uint32 value_slot
        if (wire != 0) return false;
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        reset_other();
        out.kind = ParsedArg::Kind::ValueSlot;
        out.uint_val = v;
        break;
      }
      default:
        return false;
    }
  }
  return true;
}

bool decode_named_op_arg(ProtoReader& r, ParsedKwarg& out) {
  while (!r.eof()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!r.read_tag(field, wire)) {
      return false;
    }
    if (field == 1 && wire == 2) {
      if (!r.read_string(out.name)) return false;
    } else if (field == 2 && wire == 2) {
      const uint8_t* data = nullptr;
      size_t len = 0;
      if (!r.read_length_delimited(data, len)) return false;
      ProtoReader sub(data, len);
      if (!decode_op_arg(sub, out.value, 0)) return false;
    } else {
      return false;
    }
  }
  return true;
}

bool decode_stream_run_op(ProtoReader& r, ParsedOp& out) {
  while (!r.eof()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!r.read_tag(field, wire)) {
      return false;
    }
    switch (field) {
      case 1: {  // uint32 op_id
        if (wire != 0) return false;
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        out.target = ParsedOp::TargetKind::OpId;
        out.op_id = static_cast<uint32_t>(v);
        out.op_name.clear();
        break;
      }
      case 2: {  // string op
        if (wire != 2) return false;
        if (!r.read_string(out.op_name)) return false;
        out.target = ParsedOp::TargetKind::OpName;
        out.op_id = 0;
        break;
      }
      case 3: {  // repeated OpArg args
        if (wire != 2) return false;
        const uint8_t* data = nullptr;
        size_t len = 0;
        if (!r.read_length_delimited(data, len)) return false;
        ProtoReader sub(data, len);
        ParsedArg arg;
        if (!decode_op_arg(sub, arg, 0)) return false;
        out.args.push_back(std::move(arg));
        break;
      }
      case 4: {  // repeated NamedOpArg kwargs
        if (wire != 2) return false;
        const uint8_t* data = nullptr;
        size_t len = 0;
        if (!r.read_length_delimited(data, len)) return false;
        ProtoReader sub(data, len);
        ParsedKwarg kw;
        if (!decode_named_op_arg(sub, kw)) return false;
        out.kwargs.push_back(std::move(kw));
        break;
      }
      case 5: {  // repeated uint64 output_handles
        if (wire == 2) {
          if (!r.read_packed_uint64(out.output_handles)) return false;
        } else if (wire == 0) {
          uint64_t v = 0;
          if (!r.read_varint(v)) return false;
          out.output_handles.push_back(v);
        } else {
          return false;
        }
        break;
      }
      case 6: {  // repeated uint64 free_handles
        if (wire == 2) {
          if (!r.read_packed_uint64(out.free_handles)) return false;
        } else if (wire == 0) {
          uint64_t v = 0;
          if (!r.read_varint(v)) return false;
          out.free_handles.push_back(v);
        } else {
          return false;
        }
        break;
      }
      default:
        return false;
    }
  }
  return true;
}

bool decode_stream_run_ops_batch(ProtoReader& r, ParsedBatch& out) {
  out.is_batch = true;
  while (!r.eof()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!r.read_tag(field, wire)) {
      return false;
    }
    if (field == 1 && wire == 2) {
      const uint8_t* data = nullptr;
      size_t len = 0;
      if (!r.read_length_delimited(data, len)) return false;
      ProtoReader sub(data, len);
      ParsedOp op;
      if (!decode_stream_run_op(sub, op)) return false;
      out.ops.push_back(std::move(op));
    } else if (field == 2) {
      if (wire == 2) {
        if (!r.read_packed_uint64(out.free_handles)) return false;
      } else if (wire == 0) {
        uint64_t v = 0;
        if (!r.read_varint(v)) return false;
        out.free_handles.push_back(v);
      } else {
        return false;
      }
    } else {
      return false;
    }
  }
  return true;
}

// Decodes a top-level StreamRequest message if and only if it contains a single
// run_ops_batch (field 5) or run_op (field 4) payload. Any other frame kind,
// unknown field, duplicate frame field, or malformed bytes returns false so the
// caller falls back to Python protobuf decoding.
bool decode_stream_request_frame(
    const uint8_t* data,
    size_t len,
    ParsedBatch& out) {
  ProtoReader r(data, len);
  int seen_frames = 0;
  while (!r.eof()) {
    uint32_t field = 0;
    uint32_t wire = 0;
    if (!r.read_tag(field, wire)) {
      return false;
    }
    if (wire != 2 || (field != 4 && field != 5) || seen_frames > 0) {
      return false;
    }
    const uint8_t* sub_data = nullptr;
    size_t sub_len = 0;
    if (!r.read_length_delimited(sub_data, sub_len)) {
      return false;
    }
    ProtoReader sub(sub_data, sub_len);
    if (field == 5) {
      if (!decode_stream_run_ops_batch(sub, out)) {
        return false;
      }
    } else {
      out.is_batch = false;
      ParsedOp op;
      if (!decode_stream_run_op(sub, op)) {
        return false;
      }
      out.ops.push_back(std::move(op));
    }
    ++seen_frames;
  }
  return seen_frames == 1;
}

// ---------------------------------------------------------------------------
// Cached ATen Operator Schema Descriptor.
// ---------------------------------------------------------------------------

enum class LeafType : uint8_t {
  Unsupported = 0,
  Tensor,
  Int,
  Float,
  Bool,
  Number,
  String,
  Device,
  ScalarType,
  Layout,
  MemoryFormat,
  Generator,
  List,
};

struct SchemaTypeSpec {
  LeafType kind = LeafType::Unsupported;
  bool is_optional = false;
  LeafType elem_kind = LeafType::Unsupported;
  bool elem_optional = false;
  std::optional<int32_t> fixed_len;
};

struct AliasSpec {
  bool has_alias = false;
  bool is_write = false;
  bool wildcard = false;
  std::vector<c10::Symbol> sets;
};

struct ArgSpec {
  std::string name;
  SchemaTypeSpec type;
  bool kwarg_only = false;
  std::optional<c10::IValue> default_value;
  AliasSpec alias;
};

struct CompiledOp {
  std::string op_name;
  bool supported = false;
  std::optional<c10::OperatorHandle> handle;
  size_t positional_count = 0;
  std::vector<ArgSpec> args;
  std::unordered_map<std::string, size_t> kwarg_index;
  std::vector<AliasSpec> returns;
};

LeafType map_leaf_kind(c10::TypeKind tk) {
  switch (tk) {
    case c10::TypeKind::TensorType:
      return LeafType::Tensor;
    case c10::TypeKind::IntType:
    case c10::TypeKind::SymIntType:
      return LeafType::Int;
    case c10::TypeKind::FloatType:
    case c10::TypeKind::SymFloatType:
      return LeafType::Float;
    case c10::TypeKind::BoolType:
    case c10::TypeKind::SymBoolType:
      return LeafType::Bool;
    case c10::TypeKind::NumberType:
      return LeafType::Number;
    case c10::TypeKind::StringType:
      return LeafType::String;
    case c10::TypeKind::DeviceObjType:
      return LeafType::Device;
    case c10::TypeKind::ScalarTypeType:
      return LeafType::ScalarType;
    case c10::TypeKind::LayoutType:
      return LeafType::Layout;
    case c10::TypeKind::MemoryFormatType:
      return LeafType::MemoryFormat;
    case c10::TypeKind::GeneratorType:
      return LeafType::Generator;
    default:
      return LeafType::Unsupported;
  }
}

SchemaTypeSpec parse_schema_type(
    const c10::TypePtr& type_ptr,
    std::optional<int32_t> fixed_len) {
  SchemaTypeSpec spec;
  spec.fixed_len = fixed_len;
  c10::TypePtr inner = type_ptr;
  if (inner->kind() == c10::TypeKind::OptionalType) {
    spec.is_optional = true;
    inner = inner->castRaw<c10::OptionalType>()->getElementType();
  }
  if (inner->kind() == c10::TypeKind::ListType) {
    c10::TypePtr elem = inner->castRaw<c10::ListType>()->getElementType();
    if (elem->kind() == c10::TypeKind::OptionalType) {
      spec.elem_optional = true;
      elem = elem->castRaw<c10::OptionalType>()->getElementType();
    }
    spec.elem_kind = map_leaf_kind(elem->kind());
    // Support typed c10::List<T> element shapes only; rare optional scalar/str
    // lists or enum/device lists fall back cleanly to Python.
    bool elem_supported =
        (spec.elem_kind == LeafType::Tensor ||
         spec.elem_kind == LeafType::Int ||
         spec.elem_kind == LeafType::Float ||
         spec.elem_kind == LeafType::Bool ||
         (!spec.elem_optional &&
          (spec.elem_kind == LeafType::Number ||
           spec.elem_kind == LeafType::String)));
    spec.kind = elem_supported ? LeafType::List : LeafType::Unsupported;
    return spec;
  }
  spec.kind = map_leaf_kind(inner->kind());
  return spec;
}

void collect_alias_info(const c10::AliasInfo& ai, AliasSpec& spec) {
  spec.has_alias = true;
  if (ai.isWrite()) {
    spec.is_write = true;
  }
  auto add_sets = [&](const std::unordered_set<c10::Symbol>& s) {
    for (const auto& sym : s) {
      if (sym == c10::AliasInfo::wildcardSet()) {
        spec.wildcard = true;
      } else if (
          std::find(spec.sets.begin(), spec.sets.end(), sym) ==
          spec.sets.end()) {
        spec.sets.push_back(sym);
      }
    }
  };
  add_sets(ai.beforeSets());
  add_sets(ai.afterSets());
  // Recurse into container element annotations such as Tensor(a!)[] on
  // aten._foreach_*_ mutating ops where outer isWrite() is false.
  for (const auto& contained : ai.containedTypes()) {
    collect_alias_info(contained, spec);
  }
}

AliasSpec parse_alias_info(const c10::AliasInfo* ai) {
  AliasSpec spec;
  if (ai == nullptr) {
    return spec;
  }
  collect_alias_info(*ai, spec);
  if (!spec.wildcard && spec.sets.empty()) {
    spec.wildcard = true;
  }
  return spec;
}

bool is_valid_op_segment(std::string_view seg) {
  if (seg.empty()) return false;
  for (unsigned char c : seg) {
    if (!std::isalnum(c) && c != '_') return false;
  }
  return true;
}

std::shared_ptr<const CompiledOp> compile_op_uncached(
    const std::string& op_name) {
  auto out = std::make_shared<CompiledOp>();
  out->op_name = op_name;

  // Expect canonical 3-part name "aten.<op>.<overload>".
  size_t dot1 = op_name.find('.');
  if (dot1 == std::string::npos) return out;
  size_t dot2 = op_name.find('.', dot1 + 1);
  if (dot2 == std::string::npos) return out;
  if (op_name.find('.', dot2 + 1) != std::string::npos) return out;

  std::string_view ns(op_name.data(), dot1);
  std::string_view base(op_name.data() + dot1 + 1, dot2 - dot1 - 1);
  std::string_view overload(
      op_name.data() + dot2 + 1, op_name.size() - dot2 - 1);
  if (ns != "aten" || !is_valid_op_segment(base) ||
      !is_valid_op_segment(overload)) {
    return out;
  }

  // Storage- and shape-mutating ops (resize_, resize_as_, set_) require
  // TensorMemoryManager metadata refreshes and special read-only set_ guards;
  // route them through the Python fallback cleanly.
  if (base == "resize_" || base == "resize_as_" || base == "set_") {
    return out;
  }

  std::string qualified = "aten::";
  qualified.append(base.data(), base.size());
  std::string ov_str =
      (overload == "default") ? std::string() : std::string(overload);

  auto maybe_handle =
      c10::Dispatcher::singleton().findOp({qualified, ov_str});
  if (!maybe_handle.has_value() || !maybe_handle->hasSchema()) {
    return out;
  }

  // Ops tagged maybe_aliasing_or_mutating fall back to Python for full
  // aliasing and mutation checks.
  if (maybe_handle->hasTag(at::Tag::maybe_aliasing_or_mutating)) {
    return out;
  }

  const c10::FunctionSchema& schema = maybe_handle->schema();
  if (schema.is_vararg() || schema.is_varret()) {
    return out;
  }

  out->handle = *maybe_handle;
  const auto& s_args = schema.arguments();
  out->args.reserve(s_args.size());
  size_t pos_count = 0;
  for (size_t i = 0; i < s_args.size(); ++i) {
    const auto& a = s_args[i];
    ArgSpec spec;
    spec.name = a.name();
    spec.type = parse_schema_type(a.real_type(), a.N());
    spec.kwarg_only = a.kwarg_only();
    spec.default_value = a.default_value();
    spec.alias = parse_alias_info(a.alias_info());
    if (!spec.kwarg_only) {
      ++pos_count;
    }
    out->kwarg_index.emplace(spec.name, i);
    out->args.push_back(std::move(spec));
  }
  out->positional_count = pos_count;

  const auto& s_rets = schema.returns();
  out->returns.reserve(s_rets.size());
  for (const auto& r : s_rets) {
    out->returns.push_back(parse_alias_info(r.alias_info()));
  }

  out->supported = true;
  return out;
}

std::shared_ptr<const CompiledOp> get_or_compile_op(
    const std::string& op_name) {
  static std::mutex cache_mu;
  static std::unordered_map<std::string, std::shared_ptr<const CompiledOp>>
      cache;
  {
    std::lock_guard<std::mutex> lock(cache_mu);
    auto it = cache.find(op_name);
    if (it != cache.end()) {
      return it->second;
    }
  }
  auto compiled = compile_op_uncached(op_name);
  // Only cache resolved supported ops so arbitrary inline op strings cannot
  // grow the process-wide map unboundedly.
  if (!compiled->supported) {
    return compiled;
  }
  std::lock_guard<std::mutex> lock(cache_mu);
  auto [it, inserted] = cache.emplace(op_name, compiled);
  return it->second;
}

// ---------------------------------------------------------------------------
// Per-Stream Interned Op Table.
// ---------------------------------------------------------------------------

class StreamOpTable {
 public:
  void intern(uint32_t op_id, const std::string& op_name) {
    ops_[op_id] = get_or_compile_op(op_name);
  }

  std::shared_ptr<const CompiledOp> lookup(uint32_t op_id) const {
    auto it = ops_.find(op_id);
    if (it == ops_.end()) {
      return nullptr;
    }
    return it->second;
  }

  void clear() { ops_.clear(); }

 private:
  std::unordered_map<uint32_t, std::shared_ptr<const CompiledOp>> ops_;
};

// ---------------------------------------------------------------------------
// Per-Session Fast Handle Table with Lazy Delta Sync.
// ---------------------------------------------------------------------------

struct HandleEntry {
  at::Tensor tensor;
  bool read_only = false;
  std::vector<int64_t> shared_weight_ids;
  bool in_python = false;
};

c10::Device parse_device_str(const std::string& s) {
  if (s == "cpu" || s == "cpu:0") {
    return c10::Device(c10::kCPU);
  }
  return c10::Device(s);
}

class SessionHandleTable {
 public:
  explicit SessionHandleTable(const std::string& device_str)
      : device_(parse_device_str(device_str)) {}

  const c10::Device& device() const { return device_; }

  void reset_from_python(
      const py::list& entries,
      const std::vector<uint64_t>& protected_handles) {
    table_.clear();
    pending_creates_.clear();
    pending_frees_.clear();
    pending_free_bytes_ = 0;
    table_.reserve(entries.size() + 64);
    for (auto item : entries) {
      py::tuple tup = py::cast<py::tuple>(item);
      uint64_t handle = py::cast<uint64_t>(tup[0]);
      at::Tensor tensor = py::cast<at::Tensor>(tup[1]);
      bool read_only = py::cast<bool>(tup[2]);
      std::vector<int64_t> shared_ids =
          py::cast<std::vector<int64_t>>(tup[3]);
      table_.emplace(
          handle,
          HandleEntry{
              std::move(tensor), read_only, std::move(shared_ids), true});
    }
    set_protected_handles(protected_handles);
  }

  void put_from_python(
      uint64_t handle,
      at::Tensor tensor,
      bool read_only,
      std::vector<int64_t> shared_ids) {
    pending_creates_.erase(handle);
    clear_pending_free(handle);
    table_[handle] = HandleEntry{
        std::move(tensor), read_only, std::move(shared_ids), true};
  }

  void erase_from_python(const std::vector<uint64_t>& handles) {
    for (uint64_t h : handles) {
      table_.erase(h);
      pending_creates_.erase(h);
      clear_pending_free(h);
    }
  }

  void set_protected_handles(const std::vector<uint64_t>& handles) {
    protected_handles_.clear();
    protected_handles_.reserve(handles.size());
    for (uint64_t h : handles) {
      protected_handles_.insert(h);
    }
  }

  void clear() {
    table_.clear();
    pending_creates_.clear();
    pending_frees_.clear();
    pending_free_bytes_ = 0;
  }

  bool has_pending_changes() const {
    return !pending_creates_.empty() || !pending_frees_.empty();
  }

  size_t pending_free_count() const { return pending_frees_.size(); }

  size_t pending_free_bytes() const { return pending_free_bytes_; }

  size_t size() const { return table_.size(); }

  // Extracts pending frees and surviving newly-created handles for syncing
  // back into Python TensorMemoryManager, flipping synced creates to in_python.
  py::tuple take_pending_changes() {
    py::list frees;
    for (const auto& kv : pending_frees_) {
      frees.append(py::int_(kv.first));
    }
    py::list creates;
    for (uint64_t h : pending_creates_) {
      auto it = table_.find(h);
      if (it == table_.end()) {
        continue;
      }
      it->second.in_python = true;
      creates.append(py::make_tuple(
          py::int_(h),
          it->second.tensor,
          py::bool_(it->second.read_only),
          it->second.shared_weight_ids));
    }
    pending_frees_.clear();
    pending_free_bytes_ = 0;
    pending_creates_.clear();
    return py::make_tuple(std::move(frees), std::move(creates));
  }

  bool is_protected(uint64_t handle) const {
    return protected_handles_.find(handle) != protected_handles_.end();
  }

  bool has_protected() const { return !protected_handles_.empty(); }

  const HandleEntry* find(uint64_t handle) const {
    auto it = table_.find(handle);
    return it == table_.end() ? nullptr : &it->second;
  }

  struct UndoRecord {
    enum class Kind : uint8_t { Erase, Insert };
    Kind kind;
    uint64_t handle;
    HandleEntry prev_entry;
    bool was_in_pending_creates = false;
    bool was_in_pending_frees = false;
  };

  size_t erase_with_undo(uint64_t handle, std::vector<UndoRecord>& undo) {
    auto it = table_.find(handle);
    if (it == table_.end()) {
      return 0;
    }
    const size_t nbytes = tensor_nbytes(it->second.tensor);
    UndoRecord rec;
    rec.kind = UndoRecord::Kind::Erase;
    rec.handle = handle;
    rec.was_in_pending_creates = (pending_creates_.erase(handle) > 0);
    rec.was_in_pending_frees =
        (pending_frees_.find(handle) != pending_frees_.end());
    if (it->second.in_python) {
      record_pending_free(handle, nbytes);
    }
    rec.prev_entry = std::move(it->second);
    table_.erase(it);
    undo.push_back(std::move(rec));
    return nbytes;
  }

  void insert_with_undo(
      uint64_t handle,
      HandleEntry entry,
      std::vector<UndoRecord>& undo) {
    UndoRecord rec;
    rec.kind = UndoRecord::Kind::Insert;
    rec.handle = handle;
    rec.was_in_pending_creates =
        (pending_creates_.find(handle) != pending_creates_.end());
    entry.in_python = false;
    table_.emplace(handle, std::move(entry));
    pending_creates_.insert(handle);
    undo.push_back(std::move(rec));
  }

  void rollback(std::vector<UndoRecord>& undo) {
    for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
      if (it->kind == UndoRecord::Kind::Insert) {
        table_.erase(it->handle);
        if (!it->was_in_pending_creates) {
          pending_creates_.erase(it->handle);
        }
      } else {
        table_.emplace(it->handle, std::move(it->prev_entry));
        if (it->was_in_pending_creates) {
          pending_creates_.insert(it->handle);
        }
        if (!it->was_in_pending_frees) {
          clear_pending_free(it->handle);
        }
      }
    }
    undo.clear();
  }

 private:
  static size_t tensor_nbytes(const at::Tensor& t) {
    return t.defined() ? t.nbytes() : 0;
  }

  void record_pending_free(uint64_t handle, size_t nbytes) {
    auto [it, inserted] = pending_frees_.emplace(handle, nbytes);
    if (inserted) {
      pending_free_bytes_ += nbytes;
    }
  }

  void clear_pending_free(uint64_t handle) {
    auto it = pending_frees_.find(handle);
    if (it != pending_frees_.end()) {
      pending_free_bytes_ -= it->second;
      pending_frees_.erase(it);
    }
  }

  c10::Device device_;
  std::unordered_map<uint64_t, HandleEntry> table_;
  std::unordered_set<uint64_t> protected_handles_;
  std::unordered_set<uint64_t> pending_creates_;
  std::unordered_map<uint64_t, size_t> pending_frees_;
  size_t pending_free_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Execution Result & Device / Enum / Aliasing Helpers.
// ---------------------------------------------------------------------------

struct ExecResult {
  int status = kStatusOk;
  int grpc_code = 0;
  std::string message;
  uint64_t ops_executed = 0;
};

ExecResult make_ok(uint64_t ops_executed) {
  return ExecResult{kStatusOk, 0, {}, ops_executed};
}

ExecResult make_fallback() { return ExecResult{kStatusFallback, 0, {}, 0}; }

ExecResult make_error(int code, std::string msg) {
  return ExecResult{kStatusError, code, std::move(msg), 0};
}

// Resolves a device_val string for CPU and CUDA using explicit CUDA environment
// properties and remaps any valid device whose type matches session_device to
// session_device, matching worker_server._decode_literal_arg. Returns
// std::nullopt to trigger Python fallback for XLA, TPU, or invalid strings so
// Python produces the exact error or XLA resolution.
std::optional<c10::Device> resolve_device_arg_with_cuda_env(
    const std::string& spec,
    const c10::Device& session_device,
    bool cuda_available,
    int cuda_device_count,
    c10::DeviceIndex cuda_current_device) {
  if (spec.empty()) {
    return session_device;
  }
  auto remap = [&](const c10::Device& resolved) -> c10::Device {
    return resolved.type() == session_device.type() ? session_device : resolved;
  };
  if (spec == "cpu") {
    return remap(c10::Device(c10::kCPU));
  }
  if (spec.rfind("cpu:", 0) == 0) {
    const std::string idx_str = spec.substr(4);
    if (idx_str.empty()) return std::nullopt;
    for (unsigned char c : idx_str) {
      if (!std::isdigit(c)) return std::nullopt;
    }
    return remap(c10::Device(c10::kCPU));
  }
  if (spec == "cuda") {
    if (!cuda_available || cuda_current_device < 0 ||
        cuda_current_device >= cuda_device_count) {
      return std::nullopt;
    }
    return remap(c10::Device(c10::kCUDA, cuda_current_device));
  }
  if (spec.rfind("cuda:", 0) == 0) {
    if (!cuda_available) return std::nullopt;
    const std::string idx_str = spec.substr(5);
    if (idx_str.empty()) return std::nullopt;
    for (unsigned char c : idx_str) {
      if (!std::isdigit(c)) return std::nullopt;
    }
    try {
      int idx = std::stoi(idx_str);
      if (idx < 0 || idx >= cuda_device_count) return std::nullopt;
      return remap(
          c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(idx)));
    } catch (...) {
      return std::nullopt;
    }
  }
  return std::nullopt;
}

std::optional<c10::Device> try_resolve_device_arg(
    const std::string& spec,
    const c10::Device& session_device) {
  if (spec.empty()) {
    return session_device;
  }
  if (spec == "cpu" || spec.rfind("cpu:", 0) == 0) {
    return resolve_device_arg_with_cuda_env(spec, session_device, false, 0, -1);
  }
  if (spec != "cuda" && spec.rfind("cuda:", 0) != 0) {
    return std::nullopt;
  }
  if (!torch::cuda::is_available()) {
    return std::nullopt;
  }
  const int count = static_cast<int>(torch::cuda::device_count());
  c10::DeviceIndex current_device = -1;
  if (spec == "cuda") {
    const auto* impl = c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA);
    if (impl == nullptr) return std::nullopt;
    current_device = impl->getDevice().index();
  }
  return resolve_device_arg_with_cuda_env(
      spec, session_device, true, count, current_device);
}

std::optional<std::string> resolve_device_arg_py(
    const std::string& spec,
    const std::string& session_device_str,
    bool cuda_available,
    int cuda_device_count,
    int cuda_current_device) {
  const c10::Device session_device = parse_device_str(session_device_str);
  auto resolved = resolve_device_arg_with_cuda_env(
      spec,
      session_device,
      cuda_available,
      cuda_device_count,
      static_cast<c10::DeviceIndex>(cuda_current_device));
  if (!resolved.has_value()) {
    return std::nullopt;
  }
  return resolved->str();
}

bool tensor_aliases_source(
    const at::Tensor& tensor,
    const at::Tensor& src,
    bool op_may_alias) {
  if (!tensor.defined() || !src.defined()) {
    return false;
  }
  if (tensor.is_same(src)) {
    return true;
  }
  if (tensor.device() != src.device()) {
    return false;
  }
  if (!tensor.has_storage() || !src.has_storage()) {
    return op_may_alias;
  }
  const auto& t_stor = tensor.storage();
  const auto& s_stor = src.storage();
  const uintptr_t t_ptr = reinterpret_cast<uintptr_t>(t_stor.data());
  const size_t t_nbytes = t_stor.nbytes();
  const uintptr_t s_ptr = reinterpret_cast<uintptr_t>(s_stor.data());
  const size_t s_nbytes = s_stor.nbytes();
  if (t_ptr != 0 && s_ptr != 0 && t_nbytes > 0 && s_nbytes > 0) {
    const uintptr_t t_end = t_ptr + t_nbytes;
    const uintptr_t s_end = s_ptr + s_nbytes;
    if (t_ptr < s_end && s_ptr < t_end) {
      return true;
    }
  }
  if (tensor.is_view()) {
    const auto& t_base = tensor._base();
    if (t_base.defined()) {
      if (t_base.is_same(src)) return true;
      if (src.is_view() && src._base().defined() &&
          t_base.is_same(src._base())) {
        return true;
      }
    }
  }
  if (s_nbytes == 0 && t_nbytes == 0 && op_may_alias) {
    return true;
  }
  return false;
}

std::string format_handle_list(const std::vector<uint64_t>& handles) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < handles.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << handles[i];
  }
  oss << "]";
  return oss.str();
}

// ---------------------------------------------------------------------------
// Phase A: Pre-validation & Argument Binding Plan (zero side effects).
// ---------------------------------------------------------------------------

struct PlannedOp {
  std::shared_ptr<const CompiledOp> compiled;
  std::vector<const ParsedArg*> bound_args;
  std::vector<bool> bound_is_kwarg;
};

enum class CheckOutcome : uint8_t { Ok, Fallback, Error };

struct CheckResult {
  CheckOutcome outcome = CheckOutcome::Ok;
  int grpc_code = 0;
  std::string message;
};

CheckResult check_leaf_arg(
    const ParsedArg& arg,
    LeafType expected,
    bool allow_optional,
    const c10::Device& session_device,
    const std::string& err_prefix) {
  if (arg.kind == ParsedArg::Kind::Unset) {
    return {
        CheckOutcome::Error,
        kGrpcInvalidArgument,
        err_prefix + "OpArg kind is not set"};
  }
  if (arg.kind == ParsedArg::Kind::ValueSlot) {
    return {
        CheckOutcome::Error,
        kGrpcInvalidArgument,
        err_prefix + "value_slot is only valid inside DefineFunction"};
  }
  if (arg.kind == ParsedArg::Kind::None) {
    return allow_optional ? CheckResult{CheckOutcome::Ok, 0, {}}
                          : CheckResult{CheckOutcome::Fallback, 0, {}};
  }
  // Validate literal enum lookups even before schema compatibility so invalid
  // dtype/layout/memory_format names return exact INVALID_ARGUMENT errors.
  if (arg.kind == ParsedArg::Kind::Dtype) {
    auto& t = enum_tables();
    if (t.dtypes.find(arg.str_val) == t.dtypes.end()) {
      return {
          CheckOutcome::Error,
          kGrpcInvalidArgument,
          err_prefix + "unknown torch dtype '" + arg.str_val + "'"};
    }
    return expected == LeafType::ScalarType
        ? CheckResult{CheckOutcome::Ok, 0, {}}
        : CheckResult{CheckOutcome::Fallback, 0, {}};
  }
  if (arg.kind == ParsedArg::Kind::Layout) {
    auto& t = enum_tables();
    if (t.layouts.find(arg.str_val) == t.layouts.end()) {
      return {
          CheckOutcome::Error,
          kGrpcInvalidArgument,
          err_prefix + "unknown torch layout '" + arg.str_val + "'"};
    }
    return expected == LeafType::Layout
        ? CheckResult{CheckOutcome::Ok, 0, {}}
        : CheckResult{CheckOutcome::Fallback, 0, {}};
  }
  if (arg.kind == ParsedArg::Kind::MemoryFormat) {
    auto& t = enum_tables();
    if (t.memory_formats.find(arg.str_val) == t.memory_formats.end()) {
      return {
          CheckOutcome::Error,
          kGrpcInvalidArgument,
          err_prefix + "unknown torch memory_format '" + arg.str_val + "'"};
    }
    return expected == LeafType::MemoryFormat
        ? CheckResult{CheckOutcome::Ok, 0, {}}
        : CheckResult{CheckOutcome::Fallback, 0, {}};
  }
  if (arg.kind == ParsedArg::Kind::Device) {
    if (!try_resolve_device_arg(arg.str_val, session_device).has_value()) {
      return {CheckOutcome::Fallback, 0, {}};
    }
    return expected == LeafType::Device
        ? CheckResult{CheckOutcome::Ok, 0, {}}
        : CheckResult{CheckOutcome::Fallback, 0, {}};
  }

  switch (expected) {
    case LeafType::Tensor:
      return arg.kind == ParsedArg::Kind::TensorHandle
          ? CheckResult{CheckOutcome::Ok, 0, {}}
          : CheckResult{CheckOutcome::Fallback, 0, {}};
    case LeafType::Int:
      return arg.kind == ParsedArg::Kind::Int
          ? CheckResult{CheckOutcome::Ok, 0, {}}
          : CheckResult{CheckOutcome::Fallback, 0, {}};
    case LeafType::Float:
      return (arg.kind == ParsedArg::Kind::Float ||
              arg.kind == ParsedArg::Kind::Int)
          ? CheckResult{CheckOutcome::Ok, 0, {}}
          : CheckResult{CheckOutcome::Fallback, 0, {}};
    case LeafType::Bool:
      return arg.kind == ParsedArg::Kind::Bool
          ? CheckResult{CheckOutcome::Ok, 0, {}}
          : CheckResult{CheckOutcome::Fallback, 0, {}};
    case LeafType::Number:
      return (arg.kind == ParsedArg::Kind::Int ||
              arg.kind == ParsedArg::Kind::Float ||
              arg.kind == ParsedArg::Kind::Bool)
          ? CheckResult{CheckOutcome::Ok, 0, {}}
          : CheckResult{CheckOutcome::Fallback, 0, {}};
    case LeafType::String:
      return arg.kind == ParsedArg::Kind::String
          ? CheckResult{CheckOutcome::Ok, 0, {}}
          : CheckResult{CheckOutcome::Fallback, 0, {}};
    case LeafType::Generator:
    default:
      return {CheckOutcome::Fallback, 0, {}};
  }
}

CheckResult check_arg_against_spec(
    const ParsedArg& arg,
    const SchemaTypeSpec& spec,
    const c10::Device& session_device,
    const std::string& err_prefix) {
  if (arg.kind == ParsedArg::Kind::Unset) {
    return {
        CheckOutcome::Error,
        kGrpcInvalidArgument,
        err_prefix + "OpArg kind is not set"};
  }
  if (arg.kind == ParsedArg::Kind::ValueSlot) {
    return {
        CheckOutcome::Error,
        kGrpcInvalidArgument,
        err_prefix + "value_slot is only valid inside DefineFunction"};
  }
  if (arg.kind == ParsedArg::Kind::None) {
    return spec.is_optional ? CheckResult{CheckOutcome::Ok, 0, {}}
                            : CheckResult{CheckOutcome::Fallback, 0, {}};
  }
  if (spec.kind == LeafType::Unsupported) {
    return {CheckOutcome::Fallback, 0, {}};
  }
  if (spec.kind == LeafType::List) {
    if (arg.kind == ParsedArg::Kind::Sequence) {
      for (const auto& item : arg.seq_items) {
        auto r = check_leaf_arg(
            item,
            spec.elem_kind,
            spec.elem_optional,
            session_device,
            err_prefix);
        if (r.outcome != CheckOutcome::Ok) return r;
      }
      return {CheckOutcome::Ok, 0, {}};
    }
    // Fixed-length schema lists (e.g. int[1] in sum.dim_IntList, int[2] in
    // conv2d) accept a single scalar element and broadcast it to length N.
    if (spec.fixed_len.has_value() && *spec.fixed_len > 0) {
      return check_leaf_arg(
          arg, spec.elem_kind, spec.elem_optional, session_device, err_prefix);
    }
    return {CheckOutcome::Fallback, 0, {}};
  }
  return check_leaf_arg(
      arg, spec.kind, spec.is_optional, session_device, err_prefix);
}

// ---------------------------------------------------------------------------
// Phase B: Converting ParsedArg -> c10::IValue on torch::jit::Stack.
// ---------------------------------------------------------------------------

struct InputTracker {
  std::vector<const HandleEntry*> ro_inputs;
  std::vector<const HandleEntry*> shared_inputs;
  uint64_t missing_handle = 0;
  bool missing = false;

  const HandleEntry* resolve(
      const SessionHandleTable& sess,
      uint64_t handle,
      bool& param_has_ro) {
    const HandleEntry* entry = sess.find(handle);
    if (entry == nullptr) {
      if (!missing) {
        missing = true;
        missing_handle = handle;
      }
      return nullptr;
    }
    if (entry->read_only) {
      param_has_ro = true;
      ro_inputs.push_back(entry);
    }
    if (!entry->shared_weight_ids.empty()) {
      shared_inputs.push_back(entry);
    }
    return entry;
  }
};

c10::IValue convert_leaf_arg(
    const ParsedArg& arg,
    LeafType expected,
    const SessionHandleTable& sess,
    InputTracker& tracker,
    bool& param_has_ro) {
  if (arg.kind == ParsedArg::Kind::None) {
    return c10::IValue();
  }
  switch (expected) {
    case LeafType::Tensor: {
      const HandleEntry* e = tracker.resolve(sess, arg.uint_val, param_has_ro);
      if (e == nullptr) return c10::IValue();
      return c10::IValue(e->tensor);
    }
    case LeafType::Int:
      return c10::IValue(arg.int_val);
    case LeafType::Float:
      return c10::IValue(
          arg.kind == ParsedArg::Kind::Float
              ? arg.float_val
              : static_cast<double>(arg.int_val));
    case LeafType::Bool:
      return c10::IValue(arg.bool_val);
    case LeafType::Number:
      if (arg.kind == ParsedArg::Kind::Int) {
        return c10::IValue(c10::Scalar(arg.int_val));
      }
      if (arg.kind == ParsedArg::Kind::Float) {
        return c10::IValue(c10::Scalar(arg.float_val));
      }
      return c10::IValue(c10::Scalar(arg.bool_val));
    case LeafType::String:
      return c10::IValue(arg.str_val);
    case LeafType::Device: {
      auto dev = try_resolve_device_arg(arg.str_val, sess.device());
      return c10::IValue(*dev);
    }
    case LeafType::ScalarType: {
      auto& t = enum_tables();
      return c10::IValue(t.dtypes.at(arg.str_val));
    }
    case LeafType::Layout: {
      auto& t = enum_tables();
      return c10::IValue(t.layouts.at(arg.str_val));
    }
    case LeafType::MemoryFormat: {
      auto& t = enum_tables();
      return c10::IValue(t.memory_formats.at(arg.str_val));
    }
    case LeafType::Generator:
    default:
      return c10::IValue();
  }
}

c10::IValue convert_list_arg(
    const ParsedArg& arg,
    const SchemaTypeSpec& spec,
    const SessionHandleTable& sess,
    InputTracker& tracker,
    bool& param_has_ro) {
  const std::vector<ParsedArg>* items_ptr = nullptr;
  std::vector<ParsedArg> broadcast_buf;
  if (arg.kind == ParsedArg::Kind::Sequence) {
    items_ptr = &arg.seq_items;
  } else {
    broadcast_buf.assign(static_cast<size_t>(*spec.fixed_len), arg);
    items_ptr = &broadcast_buf;
  }
  const auto& items = *items_ptr;

  if (spec.elem_kind == LeafType::Tensor) {
    if (spec.elem_optional) {
      c10::List<std::optional<at::Tensor>> lst;
      lst.reserve(items.size());
      for (const auto& it : items) {
        if (it.kind == ParsedArg::Kind::None) {
          lst.push_back(std::nullopt);
        } else {
          const HandleEntry* e =
              tracker.resolve(sess, it.uint_val, param_has_ro);
          if (e == nullptr) return c10::IValue();
          lst.push_back(e->tensor);
        }
      }
      return c10::IValue(std::move(lst));
    }
    c10::List<at::Tensor> lst;
    lst.reserve(items.size());
    for (const auto& it : items) {
      const HandleEntry* e = tracker.resolve(sess, it.uint_val, param_has_ro);
      if (e == nullptr) return c10::IValue();
      lst.push_back(e->tensor);
    }
    return c10::IValue(std::move(lst));
  }

  if (spec.elem_kind == LeafType::Int) {
    if (spec.elem_optional) {
      c10::List<std::optional<int64_t>> lst;
      lst.reserve(items.size());
      for (const auto& it : items) {
        if (it.kind == ParsedArg::Kind::None) {
          lst.push_back(std::nullopt);
        } else {
          lst.push_back(it.int_val);
        }
      }
      return c10::IValue(std::move(lst));
    }
    c10::List<int64_t> lst;
    lst.reserve(items.size());
    for (const auto& it : items) {
      lst.push_back(it.int_val);
    }
    return c10::IValue(std::move(lst));
  }

  if (spec.elem_kind == LeafType::Float) {
    if (spec.elem_optional) {
      c10::List<std::optional<double>> lst;
      lst.reserve(items.size());
      for (const auto& it : items) {
        if (it.kind == ParsedArg::Kind::None) {
          lst.push_back(std::nullopt);
        } else {
          lst.push_back(
              it.kind == ParsedArg::Kind::Float
                  ? it.float_val
                  : static_cast<double>(it.int_val));
        }
      }
      return c10::IValue(std::move(lst));
    }
    c10::List<double> lst;
    lst.reserve(items.size());
    for (const auto& it : items) {
      lst.push_back(
          it.kind == ParsedArg::Kind::Float
              ? it.float_val
              : static_cast<double>(it.int_val));
    }
    return c10::IValue(std::move(lst));
  }

  if (spec.elem_kind == LeafType::Bool) {
    if (spec.elem_optional) {
      c10::List<std::optional<bool>> lst;
      lst.reserve(items.size());
      for (const auto& it : items) {
        if (it.kind == ParsedArg::Kind::None) {
          lst.push_back(std::nullopt);
        } else {
          lst.push_back(it.bool_val);
        }
      }
      return c10::IValue(std::move(lst));
    }
    c10::List<bool> lst;
    lst.reserve(items.size());
    for (const auto& it : items) {
      lst.push_back(it.bool_val);
    }
    return c10::IValue(std::move(lst));
  }

  if (spec.elem_kind == LeafType::Number) {
    c10::List<at::Scalar> lst;
    lst.reserve(items.size());
    for (const auto& it : items) {
      if (it.kind == ParsedArg::Kind::Int) {
        lst.push_back(c10::Scalar(it.int_val));
      } else if (it.kind == ParsedArg::Kind::Float) {
        lst.push_back(c10::Scalar(it.float_val));
      } else {
        lst.push_back(c10::Scalar(it.bool_val));
      }
    }
    return c10::IValue(std::move(lst));
  }

  // Remaining supported list element type: non-optional String.
  c10::List<std::string> lst;
  lst.reserve(items.size());
  for (const auto& it : items) {
    lst.push_back(it.str_val);
  }
  return c10::IValue(std::move(lst));
}

c10::IValue convert_arg(
    const ParsedArg& arg,
    const SchemaTypeSpec& spec,
    const SessionHandleTable& sess,
    InputTracker& tracker,
    bool& param_has_ro) {
  if (arg.kind == ParsedArg::Kind::None) {
    return c10::IValue();
  }
  if (spec.kind == LeafType::List) {
    return convert_list_arg(arg, spec, sess, tracker, param_has_ro);
  }
  return convert_leaf_arg(arg, spec.kind, sess, tracker, param_has_ro);
}

struct CollectedTensor {
  at::Tensor tensor;
  size_t ret_idx = 0;
};

void collect_output_tensors(
    const c10::IValue& val,
    size_t ret_idx,
    std::vector<CollectedTensor>& out) {
  if (val.isTensor()) {
    // Backward ops with disabled output_mask slots return undefined at::Tensor()
    // values that Python surfaces as None and omits from output_handles.
    const at::Tensor& t = val.toTensor();
    if (t.defined()) {
      out.push_back(CollectedTensor{t, ret_idx});
    }
  } else if (val.isTensorList()) {
    for (const auto& elem : val.toTensorList()) {
      at::Tensor tt = elem;
      if (tt.defined()) {
        out.push_back(CollectedTensor{std::move(tt), ret_idx});
      }
    }
  } else if (val.isList()) {
    for (const c10::IValue& elem : val.toListRef()) {
      collect_output_tensors(elem, ret_idx, out);
    }
  } else if (val.isTuple()) {
    for (const c10::IValue& elem : val.toTupleRef().elements()) {
      collect_output_tensors(elem, ret_idx, out);
    }
  }
}

bool return_aliases_ro(
    const AliasSpec& ret_alias,
    bool ro_wildcard,
    const std::vector<c10::Symbol>& ro_sets) {
  if (!ret_alias.has_alias) return false;
  if (!ro_wildcard && ro_sets.empty()) return false;
  if (ro_wildcard || ret_alias.wildcard) return true;
  for (const auto& rs : ret_alias.sets) {
    if (std::find(ro_sets.begin(), ro_sets.end(), rs) != ro_sets.end()) {
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Core Batch Execution Engine (Phase A: plan_batch, Phase B: execute_planned_op).
// ---------------------------------------------------------------------------

std::optional<ExecResult> plan_batch(
    const SessionHandleTable& sess,
    const StreamOpTable& op_table,
    const ParsedBatch& batch,
    std::vector<PlannedOp>& planned) {
  planned.clear();
  planned.reserve(batch.ops.size());

  for (size_t op_idx = 0; op_idx < batch.ops.size(); ++op_idx) {
    const ParsedOp& pop = batch.ops[op_idx];
    std::string prep_prefix = batch.is_batch
        ? ("batch_op[" + std::to_string(op_idx) + "]: ")
        : std::string();

    std::shared_ptr<const CompiledOp> compiled;
    if (pop.target == ParsedOp::TargetKind::OpId) {
      compiled = op_table.lookup(pop.op_id);
      if (!compiled) {
        return make_error(
            kGrpcInvalidArgument,
            prep_prefix + "unknown interned op_id " +
                std::to_string(pop.op_id));
      }
      if (!compiled->supported) {
        return make_fallback();
      }
    } else if (pop.target == ParsedOp::TargetKind::OpName) {
      if (pop.op_name.empty()) {
        return make_error(kGrpcInvalidArgument, prep_prefix + "op is required");
      }
      compiled = get_or_compile_op(pop.op_name);
      if (!compiled->supported) {
        return make_fallback();
      }
    } else {
      return make_error(
          kGrpcInvalidArgument, prep_prefix + "StreamRunOp requires op_id or op");
    }

    // Validate client-assigned output handles (>= 2^63, unique within op).
    for (size_t i = 0; i < pop.output_handles.size(); ++i) {
      uint64_t h = pop.output_handles[i];
      if (h < kClientHandleStart) {
        return make_error(
            kGrpcInvalidArgument,
            prep_prefix + "output handle " + std::to_string(h) +
                " must be >= " + std::to_string(kClientHandleStart));
      }
      for (size_t j = 0; j < i; ++j) {
        if (pop.output_handles[j] == h) {
          return make_error(
              kGrpcInvalidArgument,
              prep_prefix + "duplicate output handle " + std::to_string(h));
        }
      }
    }

    if (pop.args.size() > compiled->positional_count) {
      return make_fallback();
    }
    PlannedOp plan;
    plan.compiled = compiled;
    plan.bound_args.assign(compiled->args.size(), nullptr);
    plan.bound_is_kwarg.assign(compiled->args.size(), false);

    for (size_t i = 0; i < pop.args.size(); ++i) {
      auto chk = check_arg_against_spec(
          pop.args[i], compiled->args[i].type, sess.device(), prep_prefix);
      if (chk.outcome == CheckOutcome::Error) {
        return make_error(chk.grpc_code, std::move(chk.message));
      }
      if (chk.outcome == CheckOutcome::Fallback) {
        return make_fallback();
      }
      plan.bound_args[i] = &pop.args[i];
    }

    for (const auto& kw : pop.kwargs) {
      if (kw.name.empty()) {
        return make_error(
            kGrpcInvalidArgument, prep_prefix + "kwarg name must not be empty");
      }
      auto it = compiled->kwarg_index.find(kw.name);
      if (it == compiled->kwarg_index.end()) {
        return make_fallback();
      }
      size_t slot = it->second;
      if (plan.bound_args[slot] != nullptr) {
        return make_fallback();
      }
      auto chk = check_arg_against_spec(
          kw.value, compiled->args[slot].type, sess.device(), prep_prefix);
      if (chk.outcome == CheckOutcome::Error) {
        return make_error(chk.grpc_code, std::move(chk.message));
      }
      if (chk.outcome == CheckOutcome::Fallback) {
        return make_fallback();
      }
      plan.bound_args[slot] = &kw.value;
      plan.bound_is_kwarg[slot] = true;
    }

    for (size_t i = 0; i < compiled->args.size(); ++i) {
      if (plan.bound_args[i] == nullptr &&
          !compiled->args[i].default_value.has_value()) {
        return make_fallback();
      }
    }

    planned.push_back(std::move(plan));
  }

  // Batch-level protected handles check before running any op.
  if (!batch.free_handles.empty() && sess.has_protected()) {
    std::vector<uint64_t> blocked;
    for (uint64_t h : batch.free_handles) {
      if (sess.is_protected(h)) {
        blocked.push_back(h);
      }
    }
    if (!blocked.empty()) {
      return make_error(
          kGrpcFailedPrecondition,
          "cannot free engine-managed tensor handles " +
              format_handle_list(blocked));
    }
  }

  return std::nullopt;
}

struct ExecScratch {
  torch::jit::Stack stack;
  std::vector<CollectedTensor> collected_outputs;
  std::vector<bool> param_has_ro;
  std::vector<c10::Symbol> ro_alias_sets;
  std::vector<bool> ret_may_alias_ro;

  ExecScratch() {
    stack.reserve(16);
    collected_outputs.reserve(4);
  }
};

struct ExecFlushOptions {
  const py::object* flush_cb = nullptr;
  const py::object* oom_reclaim_cb = nullptr;
  size_t flush_free_count = 0;
  size_t flush_free_bytes = 0;
};

std::optional<ExecResult> invoke_python_cb(
    const py::object* cb,
    const std::string& err_prefix) {
  if (cb == nullptr) {
    return std::nullopt;
  }
  py::gil_scoped_acquire acquire;
  try {
    (*cb)();
  } catch (py::error_already_set& e) {
    std::string msg = e.what();
    e.restore();
    PyErr_Clear();
    return make_error(kGrpcInternal, err_prefix + msg);
  } catch (const std::exception& e) {
    return make_error(kGrpcInternal, err_prefix + e.what());
  }
  return std::nullopt;
}

std::optional<ExecResult> execute_planned_op(
    SessionHandleTable& sess,
    const ParsedOp& pop,
    const PlannedOp& plan,
    size_t op_idx,
    bool is_batch,
    std::vector<SessionHandleTable::UndoRecord>& undo,
    size_t& undo_erased_bytes,
    ExecScratch& scratch,
    const ExecFlushOptions& flush_opts) {
  const CompiledOp& op = *plan.compiled;
  auto make_err_prefix = [&]() -> std::string {
    if (!is_batch) return {};
    return "batch_op[" + std::to_string(op_idx) + "] (" + op.op_name + "): ";
  };
  auto make_op_prefix = [&]() -> std::string {
    if (!is_batch) return op.op_name + ": ";
    return "batch_op[" + std::to_string(op_idx) + "] (" + op.op_name + "): ";
  };

  // 1. Check per-op protected free handles.
  if (!pop.free_handles.empty() && sess.has_protected()) {
    std::vector<uint64_t> blocked;
    for (uint64_t h : pop.free_handles) {
      if (sess.is_protected(h)) blocked.push_back(h);
    }
    if (!blocked.empty()) {
      return make_error(
          kGrpcFailedPrecondition,
          make_err_prefix() + "cannot free engine-managed tensor handles " +
              format_handle_list(blocked));
    }
  }

  // 2. Check output handle collisions against protected & surviving handles.
  for (uint64_t h : pop.output_handles) {
    if (sess.is_protected(h)) {
      return make_error(
          kGrpcInvalidArgument,
          make_err_prefix() + "output handle " + std::to_string(h) +
              " collides with a protected tensor handle");
    }
    bool freed_first =
        std::find(pop.free_handles.begin(), pop.free_handles.end(), h) !=
        pop.free_handles.end();
    if (!freed_first && sess.find(h) != nullptr) {
      return make_error(
          kGrpcInvalidArgument,
          make_err_prefix() + "output handle " + std::to_string(h) +
              " already exists in session");
    }
  }

  // 3. Apply per-op free_handles before executing the op.
  for (uint64_t h : pop.free_handles) {
    undo_erased_bytes += sess.erase_with_undo(h, undo);
  }

  for (int attempt = 0; attempt < 2; ++attempt) {
    // 4. Populate torch::jit::Stack and track read-only & shared inputs.
    scratch.stack.clear();
    InputTracker tracker;
    scratch.param_has_ro.assign(op.args.size(), false);
    for (size_t i = 0; i < op.args.size(); ++i) {
      const ParsedArg* bound = plan.bound_args[i];
      if (bound == nullptr) {
        scratch.stack.push_back(*op.args[i].default_value);
      } else {
        bool has_ro = false;
        scratch.stack.push_back(
            convert_arg(*bound, op.args[i].type, sess, tracker, has_ro));
        scratch.param_has_ro[i] = has_ro;
        if (tracker.missing) {
          return make_error(
              kGrpcNotFound,
              make_err_prefix() + "tensor handle " +
                  std::to_string(tracker.missing_handle) + " not found");
        }
      }
    }

    // 5. Read-only mutation guard & per-return aliasing computation.
    bool ro_wildcard = false;
    scratch.ro_alias_sets.clear();
    scratch.ret_may_alias_ro.assign(op.returns.size(), false);
    if (!tracker.ro_inputs.empty()) {
      for (size_t i = 0; i < op.args.size(); ++i) {
        if (!scratch.param_has_ro[i]) continue;
        const AliasSpec& ai = op.args[i].alias;
        if (!ai.has_alias) continue;
        if (ai.is_write) {
          const char* label = plan.bound_is_kwarg[i] ? "kwarg" : "arg";
          return make_error(
              kGrpcFailedPrecondition,
              make_err_prefix() + "cannot mutate read-only tensor with " +
                  op.op_name + " (" + label + " '" + op.args[i].name + "')");
        }
        if (ai.wildcard) {
          ro_wildcard = true;
        } else {
          for (const auto& sym : ai.sets) {
            scratch.ro_alias_sets.push_back(sym);
          }
        }
      }
      for (size_t r = 0; r < op.returns.size(); ++r) {
        scratch.ret_may_alias_ro[r] = return_aliases_ro(
            op.returns[r], ro_wildcard, scratch.ro_alias_sets);
      }
    }

    // Flush deferred frees mid-batch after validating this op's inputs and
    // read-only constraints, before callBoxed allocates the output tensor.
    if (attempt == 0 && !pop.free_handles.empty() &&
        flush_opts.flush_cb != nullptr) {
      const bool count_hit =
          flush_opts.flush_free_count > 0 &&
          sess.pending_free_count() >= flush_opts.flush_free_count;
      const bool bytes_hit =
          flush_opts.flush_free_bytes > 0 &&
          (sess.pending_free_bytes() >= flush_opts.flush_free_bytes ||
           undo_erased_bytes >= flush_opts.flush_free_bytes);
      if (count_hit || bytes_hit) {
        undo.clear();
        undo_erased_bytes = 0;
        if (sess.pending_free_count() > 0) {
          if (auto err =
                  invoke_python_cb(flush_opts.flush_cb, make_err_prefix());
              err.has_value()) {
            return err;
          }
        }
      }
    }

    // 6. Dispatch via c10::Dispatcher::callBoxed and collect outputs under one
    // exception guard so any c10::Error rolls back uncommitted ops since the
    // last mid-batch flush.
    try {
      op.handle->callBoxed(&scratch.stack);

      if (!pop.output_handles.empty()) {
        scratch.collected_outputs.clear();
        for (size_t r = 0; r < scratch.stack.size(); ++r) {
          collect_output_tensors(
              scratch.stack[r], r, scratch.collected_outputs);
        }
        if (scratch.collected_outputs.size() != pop.output_handles.size()) {
          return make_error(
              kGrpcInvalidArgument,
              make_op_prefix() + "expected " +
                  std::to_string(pop.output_handles.size()) +
                  " output tensor(s) for output_handles, got " +
                  std::to_string(scratch.collected_outputs.size()));
        }

        for (size_t i = 0; i < scratch.collected_outputs.size(); ++i) {
          auto& co = scratch.collected_outputs[i];
          bool out_ro = false;
          if (!tracker.ro_inputs.empty()) {
            bool may_alias_this =
                (co.ret_idx < scratch.ret_may_alias_ro.size() &&
                 scratch.ret_may_alias_ro[co.ret_idx]);
            for (const HandleEntry* src : tracker.ro_inputs) {
              if (tensor_aliases_source(
                      co.tensor, src->tensor, may_alias_this)) {
                out_ro = true;
                break;
              }
            }
          }
          std::vector<int64_t> out_shared_ids;
          if (!tracker.shared_inputs.empty()) {
            bool may_alias_ret =
                (co.ret_idx < op.returns.size() &&
                 op.returns[co.ret_idx].has_alias);
            for (const HandleEntry* src : tracker.shared_inputs) {
              if (tensor_aliases_source(
                      co.tensor, src->tensor, may_alias_ret)) {
                for (int64_t sid : src->shared_weight_ids) {
                  if (std::find(
                          out_shared_ids.begin(), out_shared_ids.end(), sid) ==
                      out_shared_ids.end()) {
                    out_shared_ids.push_back(sid);
                  }
                }
              }
            }
          }
          sess.insert_with_undo(
              pop.output_handles[i],
              HandleEntry{
                  std::move(co.tensor),
                  out_ro,
                  std::move(out_shared_ids),
                  false},
              undo);
        }
        scratch.collected_outputs.clear();
      }
      break;
    } catch (const c10::OutOfMemoryError& e) {
      scratch.stack.clear();
      scratch.collected_outputs.clear();
      const bool has_reclaimable =
          sess.pending_free_count() > 0 || undo_erased_bytes > 0 ||
          sess.device().is_cuda();
      if (attempt == 0 && has_reclaimable &&
          flush_opts.oom_reclaim_cb != nullptr) {
        undo.clear();
        undo_erased_bytes = 0;
        if (auto err = invoke_python_cb(
                flush_opts.oom_reclaim_cb, make_err_prefix());
            err.has_value()) {
          return err;
        }
        continue;
      }
      return make_error(
          kGrpcInternal, make_op_prefix() + e.what_without_backtrace());
    } catch (const c10::TypeError& e) {
      return make_error(
          kGrpcInvalidArgument, make_op_prefix() + e.what_without_backtrace());
    } catch (const c10::ValueError& e) {
      return make_error(
          kGrpcInvalidArgument, make_op_prefix() + e.what_without_backtrace());
    } catch (const c10::IndexError& e) {
      return make_error(
          kGrpcInvalidArgument, make_op_prefix() + e.what_without_backtrace());
    } catch (const c10::Error& e) {
      return make_error(
          kGrpcInternal, make_op_prefix() + e.what_without_backtrace());
    } catch (const std::exception& e) {
      return make_error(kGrpcInternal, make_op_prefix() + e.what());
    }
  }

  scratch.stack.clear();
  return std::nullopt;
}

ExecResult execute_parsed_batch(
    SessionHandleTable& sess,
    const StreamOpTable& op_table,
    const ParsedBatch& batch,
    const ExecFlushOptions& flush_opts) {
  std::vector<PlannedOp> planned;
  if (auto early = plan_batch(sess, op_table, batch, planned);
      early.has_value()) {
    return std::move(*early);
  }

  c10::NoGradGuard no_grad;
  std::optional<c10::Device> guard_device;
  if (sess.device().is_cuda() && sess.device().has_index() &&
      torch::cuda::is_available() && sess.device().index() >= 0 &&
      sess.device().index() < static_cast<int>(torch::cuda::device_count())) {
    guard_device = sess.device();
  }
  c10::OptionalDeviceGuard device_guard(guard_device);
  std::vector<SessionHandleTable::UndoRecord> undo;
  undo.reserve(batch.ops.size() * 2);
  size_t undo_erased_bytes = 0;
  ExecScratch scratch;

  for (size_t op_idx = 0; op_idx < batch.ops.size(); ++op_idx) {
    if (auto err = execute_planned_op(
            sess,
            batch.ops[op_idx],
            planned[op_idx],
            op_idx,
            batch.is_batch,
            undo,
            undo_erased_bytes,
            scratch,
            flush_opts);
        err.has_value()) {
      sess.rollback(undo);
      return std::move(*err);
    }
  }

  for (uint64_t h : batch.free_handles) {
    sess.erase_with_undo(h, undo);
  }

  return make_ok(static_cast<uint64_t>(batch.ops.size()));
}

ExecResult execute_stream_frame_bytes(
    SessionHandleTable& sess,
    const StreamOpTable& op_table,
    const py::bytes& raw_frame,
    const py::object& flush_cb,
    const py::object& oom_reclaim_cb,
    size_t flush_free_count,
    size_t flush_free_bytes) {
  char* buf = nullptr;
  Py_ssize_t len = 0;
  if (PyBytes_AsStringAndSize(raw_frame.ptr(), &buf, &len) != 0) {
    throw py::error_already_set();
  }
  const auto* data = reinterpret_cast<const uint8_t*>(buf);
  const size_t size = static_cast<size_t>(len);
  ExecFlushOptions flush_opts;
  flush_opts.flush_cb = flush_cb.is_none() ? nullptr : &flush_cb;
  flush_opts.oom_reclaim_cb =
      oom_reclaim_cb.is_none() ? nullptr : &oom_reclaim_cb;
  flush_opts.flush_free_count = flush_free_count;
  flush_opts.flush_free_bytes = flush_free_bytes;

  py::gil_scoped_release release;
  ParsedBatch batch;
  if (!decode_stream_request_frame(data, size, batch)) {
    return make_fallback();
  }
  return execute_parsed_batch(sess, op_table, batch, flush_opts);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() =
      "C++ TensorStream batch decoder and c10::Dispatcher::callBoxed executor";

  m.attr("STATUS_OK") = kStatusOk;
  m.attr("STATUS_FALLBACK") = kStatusFallback;
  m.attr("STATUS_ERROR") = kStatusError;

  m.def(
      "init_enums",
      &init_enums,
      "Populate dtype, layout, and memory_format lookup tables from Python.");

  m.def(
      "resolve_device_arg",
      &resolve_device_arg_py,
      py::arg("spec"),
      py::arg("session_device"),
      py::arg("cuda_available"),
      py::arg("cuda_device_count"),
      py::arg("cuda_current_device") = 0,
      "Resolve a device_val string for a session device and CUDA environment.");

  py::class_<ExecResult>(m, "ExecResult")
      .def_readonly("status", &ExecResult::status)
      .def_readonly("grpc_code", &ExecResult::grpc_code)
      .def_readonly("message", &ExecResult::message)
      .def_readonly("ops_executed", &ExecResult::ops_executed);

  py::class_<StreamOpTable>(m, "StreamOpTable")
      .def(py::init<>())
      .def("intern", &StreamOpTable::intern)
      .def("clear", &StreamOpTable::clear);

  py::class_<SessionHandleTable>(m, "SessionHandleTable")
      .def(py::init<const std::string&>())
      .def("reset_from_python", &SessionHandleTable::reset_from_python)
      .def("put_from_python", &SessionHandleTable::put_from_python)
      .def("erase_from_python", &SessionHandleTable::erase_from_python)
      .def("set_protected_handles", &SessionHandleTable::set_protected_handles)
      .def("clear", &SessionHandleTable::clear)
      .def("has_pending_changes", &SessionHandleTable::has_pending_changes)
      .def("pending_free_count", &SessionHandleTable::pending_free_count)
      .def("pending_free_bytes", &SessionHandleTable::pending_free_bytes)
      .def("take_pending_changes", &SessionHandleTable::take_pending_changes)
      .def("size", &SessionHandleTable::size);

  m.def(
      "execute_stream_frame",
      &execute_stream_frame_bytes,
      py::arg("sess"),
      py::arg("op_table"),
      py::arg("raw_frame"),
      py::arg("flush_cb") = py::none(),
      py::arg("oom_reclaim_cb") = py::none(),
      py::arg("flush_free_count") = static_cast<size_t>(0),
      py::arg("flush_free_bytes") = static_cast<size_t>(0),
      "Decode a raw StreamRequest proto3 frame and execute run_ops_batch/run_op in C++.");
}

}  // namespace vxpu_stream_exec
