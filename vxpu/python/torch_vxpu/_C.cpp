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

// Exploratory C++ PrivateUse1 backend extension for vxpu (torch_vxpu).
//
// Registers "vxpu" on PyTorch's PrivateUse1 dispatch key with a zero-byte
// handle-backed c10::DeviceAllocator, a minimal DeviceGuardImplInterface and
// PrivateUse1HooksInterface, minimal ATen kernels (empty, empty_strided,
// _copy_from, resize_, as_strided, _local_scalar_dense), and a boxed catch-all
// fallback that batches ops in C++ and flushes them via Python RPC callbacks.

#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/InferSize.h>
#include <ATen/TensorUtils.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/Allocator.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/DeviceType.h>
#include <c10/core/GeneratorImpl.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/ScalarType.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vxpu_ext {
namespace {

constexpr uint64_t kClientHandleStart = uint64_t{1} << 63;
constexpr size_t kDefaultOpBatchLimit = 256;
constexpr size_t kDefaultMaxStreamInternedOps = 4096;

struct HandleContext {
  std::mutex mu;
  uint64_t handle = 0;
  uint64_t session_epoch = 0;
  size_t nbytes = 0;
  std::vector<int64_t> lazy_sizes;
  std::vector<int64_t> lazy_strides;
  c10::ScalarType lazy_dtype = c10::ScalarType::Undefined;
};

struct EncodedArg;
struct EncodedSeq {
  bool is_tuple = false;
  std::vector<EncodedArg> items;
};

struct EncodedArg {
  enum class Kind : uint8_t {
    None = 0,
    Bool = 1,
    Int = 2,
    Double = 3,
    String = 4,
    Dtype = 5,
    Device = 6,
    MemoryFormat = 7,
    Layout = 8,
    TensorHandle = 9,
    Seq = 10,
  };
  Kind kind = Kind::None;
  bool bool_val = false;
  int64_t int_val = 0;
  double double_val = 0.0;
  uint64_t handle_val = 0;
  std::string str_val;
  std::shared_ptr<EncodedSeq> seq_val;

  static EncodedArg none() { return {}; }
  static EncodedArg of_bool(bool v) { EncodedArg a; a.kind = Kind::Bool; a.bool_val = v; return a; }
  static EncodedArg of_int(int64_t v) { EncodedArg a; a.kind = Kind::Int; a.int_val = v; return a; }
  static EncodedArg of_double(double v) { EncodedArg a; a.kind = Kind::Double; a.double_val = v; return a; }
  static EncodedArg of_str(Kind k, std::string v) { EncodedArg a; a.kind = k; a.str_val = std::move(v); return a; }
  static EncodedArg of_handle(uint64_t h) { EncodedArg a; a.kind = Kind::TensorHandle; a.handle_val = h; return a; }
  static EncodedArg of_seq(bool is_tuple, std::vector<EncodedArg> items) {
    EncodedArg a;
    a.kind = Kind::Seq;
    a.seq_val = std::make_shared<EncodedSeq>(EncodedSeq{is_tuple, std::move(items)});
    return a;
  }
};

struct QueuedOp {
  std::string op_name;
  std::vector<EncodedArg> args;
  std::vector<std::pair<std::string, EncodedArg>> kwargs;
  std::vector<uint64_t> free_handles;
  std::vector<uint64_t> output_handles;
};

struct RuntimeStats {
  std::atomic<uint64_t> queued_ops{0};
  std::atomic<uint64_t> flushes{0};
  std::atomic<uint64_t> fallback_calls{0};
  std::atomic<uint64_t> out_fast_path_calls{0};
  std::atomic<uint64_t> fused_out_calls{0};
  std::atomic<uint64_t> cpp_shape_fast_path_calls{0};
  std::atomic<uint64_t> meta_fast_path_calls{0};
  std::atomic<uint64_t> sync_fallback_calls{0};
  std::atomic<uint64_t> put_calls{0};
  std::atomic<uint64_t> get_calls{0};

  void reset() {
    queued_ops.store(0, std::memory_order_relaxed);
    flushes.store(0, std::memory_order_relaxed);
    fallback_calls.store(0, std::memory_order_relaxed);
    out_fast_path_calls.store(0, std::memory_order_relaxed);
    fused_out_calls.store(0, std::memory_order_relaxed);
    cpp_shape_fast_path_calls.store(0, std::memory_order_relaxed);
    meta_fast_path_calls.store(0, std::memory_order_relaxed);
    sync_fallback_calls.store(0, std::memory_order_relaxed);
    put_calls.store(0, std::memory_order_relaxed);
    get_calls.store(0, std::memory_order_relaxed);
  }
};

struct RuntimeState {
  // Lock order: stream_flush_mu -> Python GIL -> cb_mu / queue_mu / frees_mu.
  std::mutex stream_flush_mu;
  std::mutex queue_mu;
  std::mutex frees_mu;
  std::mutex cb_mu;
  std::atomic<uint64_t> session_epoch{0};
  // Monotonically increasing across sessions; never reset on disconnect.
  std::atomic<uint64_t> next_session_epoch{1};
  std::atomic<uint64_t> next_client_handle{kClientHandleStart};
  std::atomic<size_t> batch_limit{kDefaultOpBatchLimit};
  std::atomic<uint64_t> live_contexts{0};
  std::atomic<bool> has_async_get{false};

  std::vector<QueuedOp> pending_ops;
  std::vector<std::pair<uint64_t, uint64_t>> pending_frees;
  // Guarded by stream_flush_mu.
  std::unordered_map<std::string, uint32_t> stream_interned_ops;
  size_t stream_max_interned_ops = kDefaultMaxStreamInternedOps;
  bool use_stream_wire = false;
  RuntimeStats stats;

  py::object put_tensor_cb = py::none();
  py::object get_tensor_cb = py::none();
  py::object get_tensor_async_cb = py::none();
  py::object flush_ops_cb = py::none();
  py::object flush_stream_frames_cb = py::none();
  py::object run_op_sync_cb = py::none();
  py::object free_tensors_cb = py::none();
  py::object sync_cb = py::none();
  py::object record_event_cb = py::none();
  py::object query_event_cb = py::none();
  py::object sync_event_cb = py::none();

  bool has_session() const { return session_epoch.load(std::memory_order_acquire) != 0; }
};

RuntimeState& state() {
  // Intentionally leaked so storage deleters remain safe during process exit.
  static auto* s = new RuntimeState();
  return *s;
}

uint64_t alloc_client_handle() {
  return state().next_client_handle.fetch_add(1, std::memory_order_relaxed);
}

void enqueue_free_handle(uint64_t epoch, uint64_t handle) {
  auto& st = state();
  if (handle == 0 || epoch == 0 || epoch != st.session_epoch.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lock(st.frees_mu);
  st.pending_frees.emplace_back(epoch, handle);
}

std::vector<uint64_t> drain_pending_frees(uint64_t active_epoch) {
  auto& st = state();
  std::vector<std::pair<uint64_t, uint64_t>> raw;
  {
    std::lock_guard<std::mutex> lock(st.frees_mu);
    raw.swap(st.pending_frees);
  }
  std::vector<uint64_t> out;
  out.reserve(raw.size());
  for (const auto& [epoch, h] : raw) {
    if (epoch == active_epoch && h != 0) {
      out.push_back(h);
    }
  }
  return out;
}

void restore_pending_frees(uint64_t epoch, const std::vector<uint64_t>& frees) {
  auto& st = state();
  if (frees.empty() || st.session_epoch.load(std::memory_order_acquire) != epoch) {
    return;
  }
  std::lock_guard<std::mutex> lock(st.frees_mu);
  for (uint64_t h : frees) {
    if (h != 0) {
      st.pending_frees.emplace_back(epoch, h);
    }
  }
}

constexpr size_t kSmallPoolCutoff = size_t{1} << 20;

void flush_pending_ops();
void vxpu_handle_deleter(void* ptr);

struct VxpuAllocator final : public c10::DeviceAllocator {
  c10::DataPtr allocate(size_t nbytes) override {
    auto& st = state();
    auto* ctx = new HandleContext();
    ctx->session_epoch = st.session_epoch.load(std::memory_order_acquire);
    ctx->nbytes = nbytes;
    st.live_contexts.fetch_add(1, std::memory_order_relaxed);
    record_alloc(nbytes);
    return c10::DataPtr(ctx, ctx, &vxpu_handle_deleter, c10::Device(c10::DeviceType::PrivateUse1, 0));
  }
  c10::DeleterFnPtr raw_deleter() const override { return &vxpu_handle_deleter; }
  void copy_data(void*, const void*, std::size_t) const override {
    TORCH_CHECK(false, "VxpuAllocator::copy_data is not supported");
  }
  bool initialized() override { return true; }
  void emptyCache(c10::MempoolId_t /*mempool_id*/ = {0, 0}) override {
    if (!state().has_session()) {
      return;
    }
    flush_pending_ops();
  }
  void recordStream(const c10::DataPtr& /*ptr*/, c10::Stream stream) override {
    TORCH_CHECK(stream.device().is_privateuseone(), "expected vxpu stream, got ", stream.device());
    TORCH_CHECK(stream.device_index() == 0, "vxpu prototype supports only device index 0");
  }
  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(c10::DeviceIndex device) override {
    TORCH_CHECK(device == 0, "vxpu prototype supports only device index 0");
    std::lock_guard<std::mutex> lock(stats_mu_);
    return stats_;
  }
  void resetAccumulatedStats(c10::DeviceIndex device) override {
    TORCH_CHECK(device == 0, "vxpu prototype supports only device index 0");
    std::lock_guard<std::mutex> lock(stats_mu_);
    for_each_stat_array([](c10::CachingAllocator::Stat& s) { s.reset_accumulated(); });
    stats_.oversize_allocations.reset_accumulated();
    stats_.oversize_segments.reset_accumulated();
    stats_.num_alloc_retries = 0;
    stats_.num_ooms = 0;
    stats_.num_sync_all_streams = 0;
    stats_.num_device_alloc = 0;
    stats_.num_device_free = 0;
    stats_.num_oom_rejections = 0;
  }
  void resetPeakStats(c10::DeviceIndex device) override {
    TORCH_CHECK(device == 0, "vxpu prototype supports only device index 0");
    std::lock_guard<std::mutex> lock(stats_mu_);
    for_each_stat_array([](c10::CachingAllocator::Stat& s) { s.reset_peak(); });
    stats_.oversize_allocations.reset_peak();
    stats_.oversize_segments.reset_peak();
  }

  void record_alloc(size_t nbytes) {
    const size_t agg = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    const size_t pool = static_cast<size_t>(
        nbytes < kSmallPoolCutoff
            ? c10::CachingAllocator::StatType::SMALL_POOL
            : c10::CachingAllocator::StatType::LARGE_POOL);
    std::lock_guard<std::mutex> lock(stats_mu_);
    for (size_t idx : {agg, pool}) {
      stats_.allocation[idx].increase(1);
      stats_.active[idx].increase(1);
      stats_.allocated_bytes[idx].increase(nbytes);
      stats_.reserved_bytes[idx].increase(nbytes);
      stats_.active_bytes[idx].increase(nbytes);
      stats_.requested_bytes[idx].increase(nbytes);
    }
    stats_.num_device_alloc += 1;
  }

  void record_free(size_t nbytes) {
    const size_t agg = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    const size_t pool = static_cast<size_t>(
        nbytes < kSmallPoolCutoff
            ? c10::CachingAllocator::StatType::SMALL_POOL
            : c10::CachingAllocator::StatType::LARGE_POOL);
    std::lock_guard<std::mutex> lock(stats_mu_);
    for (size_t idx : {agg, pool}) {
      stats_.allocation[idx].decrease(1);
      stats_.active[idx].decrease(1);
      stats_.allocated_bytes[idx].decrease(nbytes);
      stats_.reserved_bytes[idx].decrease(nbytes);
      stats_.active_bytes[idx].decrease(nbytes);
      stats_.requested_bytes[idx].decrease(nbytes);
    }
    stats_.num_device_free += 1;
  }

 private:
  template <typename Fn>
  void for_each_stat_array(Fn&& fn) {
    for (auto* arr : {
             &stats_.allocation,
             &stats_.segment,
             &stats_.active,
             &stats_.inactive_split,
             &stats_.allocated_bytes,
             &stats_.reserved_bytes,
             &stats_.active_bytes,
             &stats_.inactive_split_bytes,
             &stats_.requested_bytes}) {
      for (auto& s : *arr) {
        fn(s);
      }
    }
  }

  std::mutex stats_mu_;
  c10::CachingDeviceAllocator::DeviceStats stats_;
};

VxpuAllocator& vxpu_allocator() {
  static auto* alloc = new VxpuAllocator();
  return *alloc;
}

void vxpu_handle_deleter(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  auto* ctx = static_cast<HandleContext*>(ptr);
  enqueue_free_handle(ctx->session_epoch, ctx->handle);
  const size_t nbytes = ctx->nbytes;
  delete ctx;
  vxpu_allocator().record_free(nbytes);
  state().live_contexts.fetch_sub(1, std::memory_order_relaxed);
}

HandleContext* get_handle_ctx(const at::Tensor& t) {
  TORCH_CHECK(t.device().is_privateuseone(), "expected a vxpu tensor, got device ", t.device());
  TORCH_CHECK(t.has_storage(), "vxpu tensor has no storage");
  auto* ctx = static_cast<HandleContext*>(t.storage().data_ptr().get_context());
  TORCH_CHECK(ctx != nullptr, "vxpu tensor storage is missing HandleContext");
  return ctx;
}

std::string scalar_type_to_name(c10::ScalarType st) {
  switch (st) {
    case c10::ScalarType::Byte: return "uint8";
    case c10::ScalarType::Char: return "int8";
    case c10::ScalarType::Short: return "int16";
    case c10::ScalarType::Int: return "int32";
    case c10::ScalarType::Long: return "int64";
    case c10::ScalarType::Half: return "float16";
    case c10::ScalarType::Float: return "float32";
    case c10::ScalarType::Double: return "float64";
    case c10::ScalarType::BFloat16: return "bfloat16";
    case c10::ScalarType::Bool: return "bool";
    case c10::ScalarType::ComplexHalf: return "complex32";
    case c10::ScalarType::ComplexFloat: return "complex64";
    case c10::ScalarType::ComplexDouble: return "complex128";
    case c10::ScalarType::Float8_e4m3fn: return "float8_e4m3fn";
    case c10::ScalarType::Float8_e5m2: return "float8_e5m2";
    case c10::ScalarType::Float8_e8m0fnu: return "float8_e8m0fnu";
    default: TORCH_CHECK(false, "unsupported vxpu dtype: ", c10::toString(st));
  }
}

c10::ScalarType checked_scalar_type(int dtype_int) {
  TORCH_CHECK(
      dtype_int >= 0 && dtype_int < static_cast<int>(c10::ScalarType::NumOptions),
      "invalid ScalarType enum value: ", dtype_int);
  auto st = static_cast<c10::ScalarType>(dtype_int);
  (void)scalar_type_to_name(st);
  return st;
}

std::string memory_format_to_name(c10::MemoryFormat mf) {
  switch (mf) {
    case c10::MemoryFormat::Contiguous: return "contiguous_format";
    case c10::MemoryFormat::Preserve: return "preserve_format";
    case c10::MemoryFormat::ChannelsLast: return "channels_last";
    case c10::MemoryFormat::ChannelsLast3d: return "channels_last_3d";
    default: TORCH_CHECK(false, "unsupported memory_format");
  }
}

std::string layout_to_name(c10::Layout layout) {
  switch (layout) {
    case c10::Layout::Strided: return "strided";
    case c10::Layout::Sparse: return "sparse_coo";
    default: TORCH_CHECK(false, "unsupported layout");
  }
}

EncodedArg encode_int_seq(at::IntArrayRef vals) {
  std::vector<EncodedArg> items;
  items.reserve(vals.size());
  for (int64_t v : vals) {
    items.push_back(EncodedArg::of_int(v));
  }
  return EncodedArg::of_seq(false, std::move(items));
}

py::object encoded_arg_to_py(const EncodedArg& arg) {
  int tag = static_cast<int>(arg.kind);
  switch (arg.kind) {
    case EncodedArg::Kind::None: return py::make_tuple(tag, py::none());
    case EncodedArg::Kind::Bool: return py::make_tuple(tag, py::bool_(arg.bool_val));
    case EncodedArg::Kind::Int: return py::make_tuple(tag, py::int_(arg.int_val));
    case EncodedArg::Kind::Double: return py::make_tuple(tag, py::float_(arg.double_val));
    case EncodedArg::Kind::TensorHandle: return py::make_tuple(tag, py::int_(arg.handle_val));
    case EncodedArg::Kind::String:
    case EncodedArg::Kind::Dtype:
    case EncodedArg::Kind::Device:
    case EncodedArg::Kind::MemoryFormat:
    case EncodedArg::Kind::Layout:
      return py::make_tuple(tag, py::str(arg.str_val));
    case EncodedArg::Kind::Seq: {
      py::list items;
      for (const auto& item : arg.seq_val->items) {
        items.append(encoded_arg_to_py(item));
      }
      return py::make_tuple(tag, py::bool_(arg.seq_val->is_tuple), std::move(items));
    }
  }
  return py::make_tuple(0, py::none());
}

py::object queued_op_to_py(const QueuedOp& op) {
  py::list args, kwargs, frees, outs;
  for (const auto& a : op.args) args.append(encoded_arg_to_py(a));
  for (const auto& [k, v] : op.kwargs) kwargs.append(py::make_tuple(py::str(k), encoded_arg_to_py(v)));
  for (uint64_t h : op.free_handles) frees.append(py::int_(h));
  for (uint64_t h : op.output_handles) outs.append(py::int_(h));
  return py::make_tuple(py::str(op.op_name), std::move(args), std::move(kwargs), std::move(frees), std::move(outs));
}

// Releases the Python GIL on entry when held and restores it on scope exit so
// stream_flush_mu is always acquired outside the GIL.
struct OptionalGilRelease {
  PyThreadState* saved = nullptr;
  OptionalGilRelease() {
    if (Py_IsInitialized() && PyGILState_Check()) {
      saved = PyEval_SaveThread();
    }
  }
  ~OptionalGilRelease() {
    if (saved != nullptr) {
      PyEval_RestoreThread(saved);
    }
  }
  OptionalGilRelease(const OptionalGilRelease&) = delete;
  OptionalGilRelease& operator=(const OptionalGilRelease&) = delete;
};

size_t encode_varint_raw(uint64_t val, uint8_t out[10]) {
  size_t n = 0;
  while (val >= 0x80) {
    out[n++] = static_cast<uint8_t>((val & 0x7F) | 0x80);
    val >>= 7;
  }
  out[n++] = static_cast<uint8_t>(val);
  return n;
}

void write_varint(std::string& out, uint64_t val) {
  uint8_t buf[10];
  const size_t n = encode_varint_raw(val, buf);
  out.append(reinterpret_cast<const char*>(buf), n);
}

void write_tag(std::string& out, uint32_t field_number, uint32_t wire_type) {
  write_varint(out, (static_cast<uint64_t>(field_number) << 3) | wire_type);
}

void write_fixed64_double(std::string& out, double val) {
  uint64_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  char buf[8];
  for (int i = 0; i < 8; ++i) {
    buf[i] = static_cast<char>((bits >> (8 * i)) & 0xFF);
  }
  out.append(buf, 8);
}

void write_string_field(std::string& out, uint32_t field_number, const std::string& s) {
  write_tag(out, field_number, 2);
  write_varint(out, s.size());
  out.append(s.data(), s.size());
}

template <typename Fn>
void write_submessage(std::string& out, uint32_t field_number, Fn&& write_body) {
  write_tag(out, field_number, 2);
  const size_t len_pos = out.size();
  out.push_back('\0');
  const size_t body_start = out.size();
  write_body(out);
  const size_t body_len = out.size() - body_start;
  if (body_len < 128) {
    out[len_pos] = static_cast<char>(body_len);
    return;
  }
  uint8_t len_buf[10];
  const size_t len_bytes = encode_varint_raw(body_len, len_buf);
  out.resize(out.size() + (len_bytes - 1));
  std::memmove(out.data() + body_start + (len_bytes - 1), out.data() + body_start, body_len);
  std::memcpy(out.data() + len_pos, len_buf, len_bytes);
}

void write_packed_u64(std::string& out, uint32_t field_number, const std::vector<uint64_t>& vals) {
  if (vals.empty()) {
    return;
  }
  write_submessage(out, field_number, [&](std::string& b) {
    for (uint64_t v : vals) {
      write_varint(b, v);
    }
  });
}

void write_op_arg(std::string& out, const EncodedArg& arg);

void write_op_arg_list(std::string& out, const EncodedSeq& seq) {
  for (const auto& item : seq.items) {
    write_submessage(out, /*items=*/1, [&](std::string& b) { write_op_arg(b, item); });
  }
  if (seq.is_tuple) {
    write_tag(out, /*is_tuple=*/2, 0);
    write_varint(out, 1);
  }
}

void write_op_arg(std::string& out, const EncodedArg& arg) {
  // All OpArg fields belong to `oneof kind`, so every branch writes its tag
  // even for default scalar values (0, false, 0.0, "") to preserve presence.
  switch (arg.kind) {
    case EncodedArg::Kind::TensorHandle:
      write_tag(out, /*tensor_handle=*/1, 0);
      write_varint(out, arg.handle_val);
      return;
    case EncodedArg::Kind::Bool:
      write_tag(out, /*bool_val=*/2, 0);
      write_varint(out, arg.bool_val ? 1 : 0);
      return;
    case EncodedArg::Kind::Int:
      write_tag(out, /*int_val=*/3, 0);
      write_varint(out, static_cast<uint64_t>(arg.int_val));
      return;
    case EncodedArg::Kind::Double:
      write_tag(out, /*float_val=*/4, 1);
      write_fixed64_double(out, arg.double_val);
      return;
    case EncodedArg::Kind::String:
      write_string_field(out, /*string_val=*/5, arg.str_val);
      return;
    case EncodedArg::Kind::None:
      write_tag(out, /*none_val=*/6, 0);
      write_varint(out, 1);
      return;
    case EncodedArg::Kind::Dtype:
      write_string_field(out, /*dtype_val=*/7, arg.str_val);
      return;
    case EncodedArg::Kind::Device:
      write_string_field(out, /*device_val=*/8, arg.str_val);
      return;
    case EncodedArg::Kind::MemoryFormat:
      write_string_field(out, /*memory_format_val=*/9, arg.str_val);
      return;
    case EncodedArg::Kind::Layout:
      write_string_field(out, /*layout_val=*/10, arg.str_val);
      return;
    case EncodedArg::Kind::Seq:
      write_submessage(out, /*sequence_val=*/11, [&](std::string& b) {
        if (arg.seq_val) {
          write_op_arg_list(b, *arg.seq_val);
        }
      });
      return;
  }
}

void write_named_op_arg(std::string& out, const std::string& name, const EncodedArg& val) {
  if (!name.empty()) {
    write_string_field(out, /*name=*/1, name);
  }
  write_submessage(out, /*value=*/2, [&](std::string& b) { write_op_arg(b, val); });
}

void write_stream_run_op(std::string& out, const QueuedOp& op, uint32_t op_id) {
  if (op_id != 0) {
    write_tag(out, /*op_id=*/1, 0);
    write_varint(out, op_id);
  } else {
    write_string_field(out, /*op=*/2, op.op_name);
  }
  for (const auto& a : op.args) {
    write_submessage(out, /*args=*/3, [&](std::string& b) { write_op_arg(b, a); });
  }
  for (const auto& [k, v] : op.kwargs) {
    write_submessage(out, /*kwargs=*/4, [&](std::string& b) { write_named_op_arg(b, k, v); });
  }
  write_packed_u64(out, /*output_handles=*/5, op.output_handles);
  write_packed_u64(out, /*free_handles=*/6, op.free_handles);
}

std::string encode_stream_intern_op_frame(uint32_t op_id, const std::string& op_name) {
  std::string out;
  out.reserve(op_name.size() + 16);
  write_submessage(out, /*StreamRequest.intern_op=*/2, [&](std::string& b) {
    if (op_id != 0) {
      write_tag(b, /*op_id=*/1, 0);
      write_varint(b, op_id);
    }
    if (!op_name.empty()) {
      write_string_field(b, /*op_name=*/2, op_name);
    }
  });
  return out;
}

std::string encode_stream_run_ops_batch_frame(
    const std::vector<QueuedOp>& ops,
    const std::vector<uint32_t>& op_ids,
    const std::vector<uint64_t>& frees) {
  TORCH_CHECK(ops.size() == op_ids.size(), "ops and op_ids length mismatch");
  std::string out;
  out.reserve(ops.size() * 64 + frees.size() * 12 + 32);
  write_submessage(out, /*StreamRequest.run_ops_batch=*/5, [&](std::string& b) {
    for (size_t i = 0; i < ops.size(); ++i) {
      write_submessage(b, /*ops=*/1, [&](std::string& op_b) {
        write_stream_run_op(op_b, ops[i], op_ids[i]);
      });
    }
    write_packed_u64(b, /*free_handles=*/2, frees);
  });
  return out;
}

void restore_ops_and_frees(
    uint64_t epoch,
    std::vector<QueuedOp>& ops,
    const std::vector<uint64_t>& frees) {
  auto& st = state();
  if (!ops.empty() && st.session_epoch.load(std::memory_order_acquire) == epoch) {
    std::lock_guard<std::mutex> lock(st.queue_mu);
    st.pending_ops.insert(
        st.pending_ops.begin(),
        std::make_move_iterator(ops.begin()),
        std::make_move_iterator(ops.end()));
  }
  restore_pending_frees(epoch, frees);
}

void flush_pending_ops() {
  auto& st = state();
  OptionalGilRelease release_gil;
  std::lock_guard<std::mutex> flush_lock(st.stream_flush_mu);

  uint64_t epoch = st.session_epoch.load(std::memory_order_acquire);
  std::vector<QueuedOp> ops;
  {
    std::lock_guard<std::mutex> lock(st.queue_mu);
    ops.swap(st.pending_ops);
  }
  std::vector<uint64_t> frees = drain_pending_frees(epoch);
  if (ops.empty() && frees.empty()) {
    return;
  }
  if (epoch == 0) {
    TORCH_CHECK(false, "torch_vxpu has no active session; call torch_vxpu.connect() first");
  }

  if (st.use_stream_wire && !ops.empty()) {
    // Plan op interning and encode StreamRequest wire frames without holding the GIL.
    // New intern IDs commit only after flush_stream_frames_cb succeeds so failed
    // flushes can safely retry without losing StreamInternOp frames.
    std::vector<uint32_t> op_ids;
    op_ids.reserve(ops.size());
    std::vector<std::pair<std::string, uint32_t>> new_interns;
    std::unordered_map<std::string, uint32_t> pending_interns;
    size_t total_interned = st.stream_interned_ops.size();
    for (const auto& op : ops) {
      auto it = st.stream_interned_ops.find(op.op_name);
      if (it != st.stream_interned_ops.end()) {
        op_ids.push_back(it->second);
        continue;
      }
      if (!pending_interns.empty()) {
        auto pit = pending_interns.find(op.op_name);
        if (pit != pending_interns.end()) {
          op_ids.push_back(pit->second);
          continue;
        }
      }
      if (total_interned < st.stream_max_interned_ops) {
        uint32_t op_id = static_cast<uint32_t>(++total_interned);
        pending_interns.emplace(op.op_name, op_id);
        new_interns.emplace_back(op.op_name, op_id);
        op_ids.push_back(op_id);
      } else {
        op_ids.push_back(0);
      }
    }

    std::vector<std::string> raw_frames;
    raw_frames.reserve(new_interns.size() + 1);
    for (const auto& [name, op_id] : new_interns) {
      raw_frames.push_back(encode_stream_intern_op_frame(op_id, name));
    }
    raw_frames.push_back(encode_stream_run_ops_batch_frame(ops, op_ids, frees));

    py::gil_scoped_acquire gil;
    py::object stream_cb;
    {
      std::lock_guard<std::mutex> lock(st.cb_mu);
      stream_cb = st.flush_stream_frames_cb;
    }
    if (stream_cb.is_none()) {
      restore_ops_and_frees(epoch, ops, frees);
      TORCH_CHECK(false, "torch_vxpu flush_stream_frames callback is not set");
    }
    py::list py_frames(raw_frames.size());
    for (size_t i = 0; i < raw_frames.size(); ++i) {
      py_frames[i] = py::bytes(raw_frames[i]);
    }
    st.stats.flushes.fetch_add(1, std::memory_order_relaxed);
    try {
      stream_cb(py_frames);
    } catch (...) {
      restore_ops_and_frees(epoch, ops, frees);
      throw;
    }
    if (st.session_epoch.load(std::memory_order_acquire) == epoch) {
      for (auto& [name, op_id] : new_interns) {
        st.stream_interned_ops.emplace(std::move(name), op_id);
      }
    }
    return;
  }

  py::gil_scoped_acquire gil;
  py::object flush_cb;
  py::object free_cb;
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    flush_cb = st.flush_ops_cb;
    free_cb = st.free_tensors_cb;
  }

  if (!ops.empty()) {
    if (flush_cb.is_none()) {
      restore_ops_and_frees(epoch, ops, frees);
      TORCH_CHECK(false, "torch_vxpu flush_ops callback is not set");
    }
    py::list py_ops;
    py::list py_frees;
    for (const auto& op : ops) py_ops.append(queued_op_to_py(op));
    for (uint64_t h : frees) py_frees.append(py::int_(h));
    st.stats.flushes.fetch_add(1, std::memory_order_relaxed);
    try {
      flush_cb(py_ops, py_frees);
    } catch (...) {
      restore_ops_and_frees(epoch, ops, frees);
      throw;
    }
    if (!frees.empty() && !free_cb.is_none()) {
      try {
        free_cb(py_frees);
      } catch (...) {
        restore_pending_frees(epoch, frees);
        throw;
      }
    }
  } else if (!frees.empty() && !free_cb.is_none()) {
    py::list py_frees;
    for (uint64_t h : frees) py_frees.append(py::int_(h));
    try {
      free_cb(py_frees);
    } catch (...) {
      restore_pending_frees(epoch, frees);
      throw;
    }
  }
}

bool enqueue_op_only(QueuedOp op, uint64_t epoch) {
  auto& st = state();
  auto piggyback = drain_pending_frees(epoch);
  op.free_handles.insert(op.free_handles.end(), piggyback.begin(), piggyback.end());
  std::lock_guard<std::mutex> lock(st.queue_mu);
  st.pending_ops.push_back(std::move(op));
  st.stats.queued_ops.fetch_add(1, std::memory_order_relaxed);
  return st.pending_ops.size() >= st.batch_limit.load(std::memory_order_relaxed);
}

void enqueue_op_and_maybe_flush(QueuedOp op) {
  uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
  TORCH_CHECK(epoch != 0, "torch_vxpu has no active session; call torch_vxpu.connect() first");
  if (enqueue_op_only(std::move(op), epoch)) {
    flush_pending_ops();
  }
}

uint64_t materialize_if_lazy(const at::Tensor& t) {
  auto* ctx = get_handle_ctx(t);
  uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
  TORCH_CHECK(epoch != 0, "torch_vxpu has no active session; call torch_vxpu.connect() first");

  bool should_flush = false;
  uint64_t h = 0;
  {
    std::lock_guard<std::mutex> ctx_lock(ctx->mu);
    if (ctx->handle != 0) {
      TORCH_CHECK(ctx->session_epoch == epoch, "vxpu tensor belongs to a closed or different session");
      return ctx->handle;
    }
    auto sizes = ctx->lazy_dtype != c10::ScalarType::Undefined
        ? ctx->lazy_sizes
        : std::vector<int64_t>(t.sizes().begin(), t.sizes().end());
    auto strides = ctx->lazy_dtype != c10::ScalarType::Undefined
        ? ctx->lazy_strides
        : std::vector<int64_t>(t.strides().begin(), t.strides().end());
    c10::ScalarType dtype = ctx->lazy_dtype != c10::ScalarType::Undefined ? ctx->lazy_dtype : t.scalar_type();

    h = alloc_client_handle();
    QueuedOp qop;
    qop.op_name = "aten.empty_strided.default";
    qop.args.push_back(encode_int_seq(sizes));
    qop.args.push_back(encode_int_seq(strides));
    qop.kwargs.emplace_back("dtype", EncodedArg::of_str(EncodedArg::Kind::Dtype, scalar_type_to_name(dtype)));
    qop.kwargs.emplace_back("device", EncodedArg::of_str(EncodedArg::Kind::Device, ""));
    qop.output_handles.push_back(h);

    ctx->handle = h;
    ctx->session_epoch = epoch;
    ctx->lazy_sizes.clear();
    ctx->lazy_strides.clear();
    // Enqueue empty_strided while holding ctx->mu (lock order: ctx->mu -> queue_mu)
    // so concurrent readers observe empty_strided ordered before any op using h.
    should_flush = enqueue_op_only(std::move(qop), epoch);
  }
  if (should_flush) {
    flush_pending_ops();
  }
  return h;
}

at::Tensor make_vxpu_tensor(
    uint64_t handle,
    at::IntArrayRef sizes,
    at::IntArrayRef strides,
    int64_t storage_offset,
    c10::ScalarType dtype) {
  size_t nbytes = at::detail::computeStorageNbytes(
      sizes, strides, c10::elementSize(dtype), static_cast<size_t>(std::max<int64_t>(0, storage_offset)));
  c10::Storage storage(c10::Storage::use_byte_size_t(), nbytes, &vxpu_allocator(), /*resizable=*/true);
  auto* ctx = static_cast<HandleContext*>(storage.data_ptr().get_context());
  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    ctx->handle = handle;
    ctx->session_epoch = state().session_epoch.load(std::memory_order_acquire);
  }
  auto impl = c10::make_intrusive<at::TensorImpl>(
      std::move(storage), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), caffe2::TypeMeta::fromScalarType(dtype));
  impl->set_sizes_and_strides(sizes, strides, storage_offset);
  return at::Tensor(std::move(impl));
}

uint64_t upload_cpu_tensor(const at::Tensor& cpu_tensor) {
  auto& st = state();
  TORCH_CHECK(st.has_session(), "torch_vxpu has no active session; call torch_vxpu.connect() first");
  py::gil_scoped_acquire gil;
  py::object put_cb;
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    put_cb = st.put_tensor_cb;
  }
  TORCH_CHECK(!put_cb.is_none(), "torch_vxpu put_tensor callback is not set");
  st.stats.put_calls.fetch_add(1, std::memory_order_relaxed);
  return put_cb(cpu_tensor).cast<uint64_t>();
}

at::Tensor download_vxpu_tensor(uint64_t handle, int64_t expected_nbytes) {
  auto& st = state();
  TORCH_CHECK(st.has_session(), "torch_vxpu has no active session; call torch_vxpu.connect() first");
  flush_pending_ops();
  py::gil_scoped_acquire gil;
  py::object get_cb;
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    get_cb = st.get_tensor_cb;
  }
  TORCH_CHECK(!get_cb.is_none(), "torch_vxpu get_tensor callback is not set");
  st.stats.get_calls.fetch_add(1, std::memory_order_relaxed);
  return get_cb(py::int_(handle), py::int_(expected_nbytes)).cast<at::Tensor>();
}

bool try_download_vxpu_tensor_async(
    uint64_t handle,
    const at::Tensor& dst,
    c10::ScalarType expected_dtype,
    int64_t expected_nbytes) {
  auto& st = state();
  TORCH_CHECK(st.has_session(), "torch_vxpu has no active session; call torch_vxpu.connect() first");
  if (!st.has_async_get.load(std::memory_order_acquire)) return false;
  flush_pending_ops();
  py::gil_scoped_acquire gil;
  py::object async_get_cb;
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    async_get_cb = st.get_tensor_async_cb;
  }
  if (async_get_cb.is_none()) return false;
  bool ok = async_get_cb(
      py::int_(handle),
      dst,
      py::int_(static_cast<int>(expected_dtype)),
      py::int_(expected_nbytes)).cast<bool>();
  if (ok) st.stats.get_calls.fetch_add(1, std::memory_order_relaxed);
  return ok;
}

void sync_remote() {
  auto& st = state();
  if (!st.has_session()) return;
  flush_pending_ops();
  py::gil_scoped_acquire gil;
  py::object sync_cb;
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    sync_cb = st.sync_cb;
  }
  if (!sync_cb.is_none()) sync_cb();
}

bool has_pending_ops() {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.queue_mu);
  return !st.pending_ops.empty();
}

struct VxpuEvent {
  std::mutex mu;
  uint64_t session_epoch = 0;
  uint64_t marker_id = 0;
};

bool read_event_marker(void* event, uint64_t& epoch, uint64_t& marker) {
  if (event == nullptr) return false;
  auto* ev = static_cast<VxpuEvent*>(event);
  std::lock_guard<std::mutex> lock(ev->mu);
  epoch = ev->session_epoch;
  marker = ev->marker_id;
  return epoch != 0 && marker != 0;
}

// Acquires a Python event callback if the session epoch still matches.
// Caller must hold the Python GIL.
py::object get_epoch_cb_gil(uint64_t epoch, py::object RuntimeState::*member) {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.cb_mu);
  if (st.session_epoch.load(std::memory_order_acquire) != epoch) return py::none();
  return st.*member;
}

void record_event_marker(uint64_t& out_epoch, uint64_t& out_marker) {
  auto& st = state();
  out_epoch = 0;
  out_marker = 0;
  if (!st.has_session()) return;
  // Flush only pending ops so dead-handle frees from a just-issued async copy
  // do not inject a frame between StreamGetTensor and Event.record().
  if (has_pending_ops()) flush_pending_ops();
  py::gil_scoped_acquire gil;
  py::object cb;
  uint64_t epoch = 0;
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    epoch = st.session_epoch.load(std::memory_order_acquire);
    cb = st.record_event_cb;
  }
  if (epoch == 0 || cb.is_none()) return;
  out_epoch = epoch;
  out_marker = cb().cast<uint64_t>();
}

// ---------------------------------------------------------------------------
// DeviceGuardImplInterface and PrivateUse1HooksInterface
// ---------------------------------------------------------------------------

struct VxpuGeneratorImpl final : public c10::GeneratorImpl {
  explicit VxpuGeneratorImpl(c10::DeviceIndex idx = 0)
      : c10::GeneratorImpl(c10::Device(c10::DeviceType::PrivateUse1, idx), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1)) {}
  void set_current_seed(uint64_t seed) override { seed_ = seed; }
  void set_offset(uint64_t offset) override { offset_ = offset; }
  uint64_t get_offset() const override { return offset_; }
  uint64_t current_seed() const override { return seed_; }
  uint64_t seed() override { seed_ = c10::default_rng_seed_val; return seed_; }
  void set_state(const c10::TensorImpl&) override {}
  c10::intrusive_ptr<c10::TensorImpl> get_state() const override {
    return at::zeros({8}, at::TensorOptions().dtype(at::kByte).device(at::kCPU)).getIntrusivePtr();
  }
  c10::DeviceType device_type() { return c10::DeviceType::PrivateUse1; }
 private:
  VxpuGeneratorImpl* clone_impl() const override {
    auto* g = new VxpuGeneratorImpl(device().index());
    g->seed_ = seed_;
    g->offset_ = offset_;
    return g;
  }
  uint64_t seed_ = c10::default_rng_seed_val;
  uint64_t offset_ = 0;
};

struct VxpuGuardImpl final : public c10::impl::DeviceGuardImplInterface {
  c10::DeviceType type() const override { return c10::DeviceType::PrivateUse1; }
  c10::Device exchangeDevice(c10::Device d) const override {
    setDevice(d);
    return c10::Device(c10::DeviceType::PrivateUse1, 0);
  }
  c10::Device getDevice() const override { return c10::Device(c10::DeviceType::PrivateUse1, 0); }
  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.is_privateuseone(), "expected vxpu device, got ", d);
    TORCH_CHECK(!d.has_index() || d.index() == 0, "vxpu prototype supports only device index 0");
  }
  void uncheckedSetDevice(c10::Device) const noexcept override {}
  c10::Stream getStream(c10::Device) const noexcept override {
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::DeviceType::PrivateUse1, 0));
  }
  c10::Stream getDefaultStream(c10::Device d) const override { return getStream(d); }
  c10::Stream exchangeStream(c10::Stream s) const noexcept override { return s; }
  c10::DeviceIndex deviceCount() const noexcept override { return 1; }
  void record(
      void** event,
      const c10::Stream& stream,
      const c10::DeviceIndex device_index,
      const c10::EventFlag flag) const override {
    (void)flag;
    TORCH_CHECK(stream.device().is_privateuseone(), "expected vxpu stream, got ", stream.device());
    TORCH_CHECK(
        stream.device_index() == 0 && (device_index == -1 || device_index == 0),
        "vxpu prototype supports only device index 0");
    uint64_t epoch = 0, marker = 0;
    record_event_marker(epoch, marker);
    auto* ev = static_cast<VxpuEvent*>(*event);
    if (ev == nullptr) {
      ev = new VxpuEvent();
      *event = ev;
    }
    std::lock_guard<std::mutex> lock(ev->mu);
    ev->session_epoch = epoch;
    ev->marker_id = marker;
  }
  void block(void* event, const c10::Stream& stream) const override {
    (void)event;
    TORCH_CHECK(stream.device().is_privateuseone(), "expected vxpu stream, got ", stream.device());
    TORCH_CHECK(stream.device_index() == 0, "vxpu prototype supports only device index 0");
  }
  bool queryEvent(void* event) const override {
    uint64_t epoch = 0, marker = 0;
    if (!read_event_marker(event, epoch, marker)) return true;
    if (state().session_epoch.load(std::memory_order_acquire) != epoch) return true;
    py::gil_scoped_acquire gil;
    py::object cb = get_epoch_cb_gil(epoch, &RuntimeState::query_event_cb);
    return cb.is_none() ? true : cb(py::int_(marker)).cast<bool>();
  }
  void synchronizeEvent(void* event) const override {
    uint64_t epoch = 0, marker = 0;
    if (!read_event_marker(event, epoch, marker)) return;
    if (state().session_epoch.load(std::memory_order_acquire) != epoch) return;
    py::gil_scoped_acquire gil;
    py::object cb = get_epoch_cb_gil(epoch, &RuntimeState::sync_event_cb);
    if (!cb.is_none()) cb(py::int_(marker));
  }
  void destroyEvent(void* event, const c10::DeviceIndex) const noexcept override {
    delete static_cast<VxpuEvent*>(event);
  }
  bool queryStream(const c10::Stream&) const override { return true; }
  void synchronizeStream(const c10::Stream&) const override { sync_remote(); }
  void synchronizeDevice(const c10::DeviceIndex) const override { sync_remote(); }
};

struct VxpuHooksInterface final : public at::PrivateUse1HooksInterface {
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return true; }
  bool hasPrimaryContext(c10::DeviceIndex) const override { return true; }
  const at::Generator& getDefaultGenerator(c10::DeviceIndex) const override {
    static auto* default_gen = new at::Generator(at::make_generator<VxpuGeneratorImpl>(0));
    return *default_gen;
  }
  at::Generator getNewGenerator(c10::DeviceIndex idx = -1) const override {
    return at::make_generator<VxpuGeneratorImpl>(idx < 0 ? 0 : idx);
  }
  c10::Allocator* getPinnedMemoryAllocator() const override {
    return c10::GetAllocator(c10::DeviceType::CPU);
  }
};

// ---------------------------------------------------------------------------
// Minimal ATen kernels for PrivateUse1
// ---------------------------------------------------------------------------

void record_lazy_meta_locked(HandleContext* ctx, const at::Tensor& t, c10::ScalarType dtype) {
  ctx->lazy_sizes.assign(t.sizes().begin(), t.sizes().end());
  ctx->lazy_strides.assign(t.strides().begin(), t.strides().end());
  ctx->lazy_dtype = dtype;
}

void record_lazy_meta(const at::Tensor& t, c10::ScalarType dtype) {
  auto* ctx = get_handle_ctx(t);
  std::lock_guard<std::mutex> lock(ctx->mu);
  record_lazy_meta_locked(ctx, t, dtype);
}

at::Tensor vxpu_empty_memory_format(
    at::IntArrayRef size,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> device_opt,
    std::optional<bool>,
    std::optional<at::MemoryFormat> memory_format_opt) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == at::kStrided, "vxpu only supports strided layout");
  TORCH_CHECK(!device_opt.has_value() || device_opt->is_privateuseone(), "expected vxpu device");
  at::ScalarType dtype = c10::dtype_or_default(dtype_opt);
  at::Tensor t(at::detail::empty_generic(
      size, &vxpu_allocator(), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), dtype, memory_format_opt));
  record_lazy_meta(t, dtype);
  return t;
}

at::Tensor vxpu_empty_strided(
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<at::ScalarType> dtype_opt,
    std::optional<at::Layout> layout_opt,
    std::optional<at::Device> device_opt,
    std::optional<bool>) {
  TORCH_CHECK(!layout_opt.has_value() || *layout_opt == at::kStrided, "vxpu only supports strided layout");
  TORCH_CHECK(!device_opt.has_value() || device_opt->is_privateuseone(), "expected vxpu device");
  at::ScalarType dtype = c10::dtype_or_default(dtype_opt);
  at::Tensor t(at::detail::empty_strided_generic(
      size, stride, &vxpu_allocator(), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), dtype));
  record_lazy_meta(t, dtype);
  return t;
}

std::vector<int64_t> compute_contiguous_strides(at::IntArrayRef sizes);
bool is_fast_real_or_bool_dtype(c10::ScalarType dt);

bool is_lazy_contiguous_target(const at::Tensor& t) {
  if (!t.defined() || !t.device().is_privateuseone() ||
      !t.has_storage() || t.layout() != c10::Layout::Strided) {
    return false;
  }
  if (t.storage_offset() != 0 ||
      t.storage().use_count() != 1 ||
      t.nbytes() != t.storage().nbytes()) {
    return false;
  }
  std::vector<int64_t> contig = compute_contiguous_strides(t.sizes());
  return t.strides() == at::IntArrayRef(contig);
}

bool try_fuse_lazy_target_op(const at::Tensor& target, QueuedOp& qop, uint64_t epoch) {
  TORCH_CHECK(epoch != 0, "torch_vxpu has no active session; call torch_vxpu.connect() first");
  auto* ctx = get_handle_ctx(target);
  bool should_flush = false;
  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    if (ctx->handle != 0) return false;
    uint64_t out_h = alloc_client_handle();
    ctx->handle = out_h;
    ctx->session_epoch = epoch;
    ctx->lazy_sizes.clear();
    ctx->lazy_strides.clear();
    qop.output_handles.push_back(out_h);
    should_flush = enqueue_op_only(std::move(qop), epoch);
  }
  if (should_flush) flush_pending_ops();
  state().stats.fused_out_calls.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool try_encode_scalar(const at::Scalar& s, EncodedArg& out) {
  if (s.isBoolean()) {
    out = EncodedArg::of_bool(s.toBool());
    return true;
  }
  if (s.isIntegral(/*includeBool=*/false)) {
    out = EncodedArg::of_int(s.toLong());
    return true;
  }
  if (s.isFloatingPoint()) {
    out = EncodedArg::of_double(s.toDouble());
    return true;
  }
  return false;
}

at::Tensor vxpu_copy_from(const at::Tensor& self, const at::Tensor& dst, bool non_blocking) {
  if (self.device().is_cpu() && dst.device().is_privateuseone()) {
    at::Tensor cpu_src = self;
    if (cpu_src.scalar_type() != dst.scalar_type()) cpu_src = cpu_src.to(dst.scalar_type());
    if (cpu_src.sizes() != dst.sizes()) cpu_src = cpu_src.expand(dst.sizes());
    uint64_t uploaded = upload_cpu_tensor(cpu_src.contiguous());
    auto* dst_ctx = get_handle_ctx(dst);
    uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> lock(dst_ctx->mu);
      if (dst_ctx->handle == 0 && dst.is_contiguous() && dst.storage_offset() == 0 &&
          dst.storage().use_count() == 1 && dst.nbytes() == dst.storage().nbytes()) {
        dst_ctx->handle = uploaded;
        dst_ctx->session_epoch = epoch;
        dst_ctx->lazy_sizes.clear();
        dst_ctx->lazy_strides.clear();
        return dst;
      }
    }
    uint64_t dst_h = materialize_if_lazy(dst);
    uint64_t discard_h = alloc_client_handle();
    QueuedOp qop{"aten.copy_.default", {EncodedArg::of_handle(dst_h), EncodedArg::of_handle(uploaded)}, {}, {}, {discard_h}};
    enqueue_op_and_maybe_flush(std::move(qop));
    enqueue_free_handle(epoch, discard_h);
    enqueue_free_handle(epoch, uploaded);
    return dst;
  }
  if (self.device().is_privateuseone() && dst.device().is_cpu()) {
    uint64_t src_h = materialize_if_lazy(self);
    const int64_t src_nbytes = static_cast<int64_t>(self.nbytes());
    if (non_blocking) {
      if (dst.sizes() != self.sizes()) {
        auto bcast = at::infer_size(dst.sizes(), self.sizes());
        TORCH_CHECK(
            at::IntArrayRef(bcast) == dst.sizes(),
            "output with shape ", dst.sizes(), " doesn't match the broadcast shape ", bcast);
      }
      if (try_download_vxpu_tensor_async(src_h, dst, self.scalar_type(), src_nbytes)) {
        return dst;
      }
    }
    at::Tensor downloaded = download_vxpu_tensor(src_h, src_nbytes);
    TORCH_CHECK(
        downloaded.scalar_type() == self.scalar_type(),
        "vxpu worker tensor dtype ", downloaded.scalar_type(),
        " does not match client tensor dtype ", self.scalar_type());
    dst.copy_(downloaded, non_blocking);
    return dst;
  }
  if (self.device().is_privateuseone() && dst.device().is_privateuseone()) {
    uint64_t src_h = materialize_if_lazy(self);
    uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
    // Fuse empty_strided + copy_ (from clone / _to_copy / contiguous / dtype cast)
    // into a single functional clone or _to_copy op when dst is a fresh lazy buffer
    // matching self's shape and contiguous layout.
    if (self.sizes() == dst.sizes() && is_lazy_contiguous_target(dst)) {
      QueuedOp fused_op;
      if (self.scalar_type() == dst.scalar_type()) {
        fused_op.op_name = "aten.clone.default";
        fused_op.args = {EncodedArg::of_handle(src_h)};
        fused_op.kwargs = {
            {"memory_format", EncodedArg::of_str(EncodedArg::Kind::MemoryFormat, "contiguous_format")},
        };
      } else {
        fused_op.op_name = "aten._to_copy.default";
        fused_op.args = {EncodedArg::of_handle(src_h)};
        fused_op.kwargs = {
            {"dtype", EncodedArg::of_str(EncodedArg::Kind::Dtype, scalar_type_to_name(dst.scalar_type()))},
            {"memory_format", EncodedArg::of_str(EncodedArg::Kind::MemoryFormat, "contiguous_format")},
        };
      }
      if (try_fuse_lazy_target_op(dst, fused_op, epoch)) {
        return dst;
      }
    }
    uint64_t dst_h = materialize_if_lazy(dst);
    uint64_t discard_h = alloc_client_handle();
    QueuedOp qop{"aten.copy_.default", {EncodedArg::of_handle(dst_h), EncodedArg::of_handle(src_h)}, {}, {}, {discard_h}};
    enqueue_op_and_maybe_flush(std::move(qop));
    enqueue_free_handle(epoch, discard_h);
    return dst;
  }
  TORCH_CHECK(false, "vxpu _copy_from does not support copy from ", self.device(), " to ", dst.device());
}

at::Tensor vxpu_copy_from_and_resize(const at::Tensor& self, const at::Tensor& dst) {
  dst.resize_(self.sizes());
  return vxpu_copy_from(self, dst, false);
}

const at::Tensor& vxpu_resize_(
    const at::Tensor& self,
    at::IntArrayRef size,
    std::optional<at::MemoryFormat> memory_format_opt) {
  if (memory_format_opt.has_value()) {
    c10::MemoryFormat mf = *memory_format_opt;
    TORCH_CHECK(mf != c10::MemoryFormat::Preserve, "unsupported memory format ", mf);
    if (mf == c10::MemoryFormat::ChannelsLast) {
      TORCH_CHECK(size.size() == 4, "required rank 4 tensor to use channels_last format");
    } else if (mf == c10::MemoryFormat::ChannelsLast3d) {
      TORCH_CHECK(size.size() == 5, "required rank 5 tensor to use channels_last_3d format");
    }
  }

  auto* ctx = get_handle_ctx(self);
  uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
  uint64_t handle = 0;
  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    handle = ctx->handle;
    if (handle != 0) {
      TORCH_CHECK(epoch != 0, "torch_vxpu has no active session; call torch_vxpu.connect() first");
      TORCH_CHECK(ctx->session_epoch == epoch, "vxpu tensor belongs to a closed or different session");
    }
  }

  auto* impl = self.unsafeGetTensorImpl();
  if (memory_format_opt.has_value() && *memory_format_opt == c10::MemoryFormat::ChannelsLast) {
    impl->set_sizes_and_strides(size, c10::get_channels_last_strides_2d(size));
  } else if (memory_format_opt.has_value() && *memory_format_opt == c10::MemoryFormat::ChannelsLast3d) {
    impl->set_sizes_and_strides(size, c10::get_channels_last_strides_3d(size));
  } else {
    impl->set_sizes_contiguous(size);
  }
  size_t needed = at::detail::computeStorageNbytes(
      self.sizes(),
      self.strides(),
      impl->itemsize(),
      static_cast<size_t>(std::max<int64_t>(0, self.storage_offset())));
  if (needed > self.storage().nbytes()) {
    self.storage().set_nbytes(needed);
  }

  if (handle == 0) {
    std::lock_guard<std::mutex> lock(ctx->mu);
    if (ctx->handle == 0) {
      record_lazy_meta_locked(ctx, self, self.scalar_type());
      return self;
    }
    TORCH_CHECK(epoch != 0 && ctx->session_epoch == epoch, "vxpu tensor belongs to a closed or different session");
    handle = ctx->handle;
  }

  uint64_t discard_h = alloc_client_handle();
  QueuedOp qop{"aten.resize_.default", {EncodedArg::of_handle(handle), encode_int_seq(size)}, {}, {}, {discard_h}};
  if (memory_format_opt.has_value()) {
    qop.kwargs.emplace_back(
        "memory_format", EncodedArg::of_str(EncodedArg::Kind::MemoryFormat, memory_format_to_name(*memory_format_opt)));
  }
  enqueue_op_and_maybe_flush(std::move(qop));
  enqueue_free_handle(epoch, discard_h);
  return self;
}

at::Tensor vxpu_as_strided(
    const at::Tensor& self,
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<int64_t> storage_offset_opt) {
  uint64_t src_h = materialize_if_lazy(self);
  int64_t offset = storage_offset_opt.value_or(self.storage_offset());
  uint64_t out_h = alloc_client_handle();
  QueuedOp qop{
      "aten.as_strided.default",
      {EncodedArg::of_handle(src_h), encode_int_seq(size), encode_int_seq(stride), EncodedArg::of_int(offset)},
      {},
      {},
      {out_h},
  };
  enqueue_op_and_maybe_flush(std::move(qop));
  return make_vxpu_tensor(out_h, size, stride, offset, self.scalar_type());
}

const at::Tensor& vxpu_as_strided_(
    const at::Tensor& self,
    at::IntArrayRef size,
    at::IntArrayRef stride,
    std::optional<int64_t> storage_offset_opt) {
  int64_t offset = storage_offset_opt.value_or(self.storage_offset());
  uint64_t src_h = materialize_if_lazy(self);
  uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
  self.unsafeGetTensorImpl()->set_sizes_and_strides(size, stride, offset);
  uint64_t discard_h = alloc_client_handle();
  QueuedOp qop{
      "aten.as_strided_.default",
      {EncodedArg::of_handle(src_h), encode_int_seq(size), encode_int_seq(stride), EncodedArg::of_int(offset)},
      {},
      {},
      {discard_h},
  };
  enqueue_op_and_maybe_flush(std::move(qop));
  enqueue_free_handle(epoch, discard_h);
  return self;
}

std::vector<int64_t> compute_contiguous_strides(at::IntArrayRef sizes) {
  std::vector<int64_t> strides(sizes.size(), 1);
  int64_t acc = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = acc;
    acc *= std::max<int64_t>(sizes[static_cast<size_t>(i)], 1);
  }
  return strides;
}

at::Tensor vxpu_view_impl(const at::Tensor& self, at::IntArrayRef size, const char* op_name, bool count_fast_path) {
  std::vector<int64_t> out_sizes = at::infer_size(size, self.numel());
  auto out_strides = at::detail::computeStride(self.sizes(), self.strides(), out_sizes);
  TORCH_CHECK(
      out_strides.has_value(),
      "view size is not compatible with input tensor's size and stride (at least in one dimension spans across two contiguous subspaces). Use .reshape(...) instead.");
  uint64_t src_h = materialize_if_lazy(self);
  uint64_t out_h = alloc_client_handle();
  enqueue_op_and_maybe_flush(
      QueuedOp{op_name, {EncodedArg::of_handle(src_h), encode_int_seq(out_sizes)}, {}, {}, {out_h}});
  if (count_fast_path) {
    state().stats.cpp_shape_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
  }
  return make_vxpu_tensor(out_h, out_sizes, *out_strides, self.storage_offset(), self.scalar_type());
}

at::Tensor vxpu_view(const at::Tensor& self, at::IntArrayRef size) {
  return vxpu_view_impl(self, size, "aten.view.default", /*count_fast_path=*/true);
}

at::Tensor vxpu_unsafe_view(const at::Tensor& self, at::IntArrayRef size) {
  return vxpu_view_impl(self, size, "aten._unsafe_view.default", /*count_fast_path=*/false);
}

at::Tensor vxpu_reshape_alias(
    const at::Tensor& self,
    at::IntArrayRef size,
    at::IntArrayRef stride) {
  TORCH_CHECK(size.size() == stride.size(), "_reshape_alias: size and stride rank mismatch");
  for (int64_t s : size) TORCH_CHECK(s >= 0, "_reshape_alias: negative size ", s);
  for (int64_t st : stride) TORCH_CHECK(st >= 0, "_reshape_alias: negative stride ", st);
  TORCH_CHECK(c10::multiply_integers(size) == self.numel(), "_reshape_alias: invalid shape for numel ", self.numel());
  uint64_t src_h = materialize_if_lazy(self);
  uint64_t out_h = alloc_client_handle();
  enqueue_op_and_maybe_flush(QueuedOp{
      "aten._reshape_alias.default",
      {EncodedArg::of_handle(src_h), encode_int_seq(size), encode_int_seq(stride)},
      {},
      {},
      {out_h},
  });
  state().stats.cpp_shape_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
  return make_vxpu_tensor(out_h, size, stride, self.storage_offset(), self.scalar_type());
}

at::Tensor& vxpu_fill_or_zero_impl(at::Tensor& self, const std::optional<at::Scalar>& value_opt) {
  EncodedArg val_arg;
  if (value_opt.has_value()) {
    TORCH_CHECK(try_encode_scalar(*value_opt, val_arg), "vxpu fill_.Scalar does not support scalar type");
  }
  uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
  TORCH_CHECK(epoch != 0, "torch_vxpu has no active session; call torch_vxpu.connect() first");
  if (is_fast_real_or_bool_dtype(self.scalar_type()) && is_lazy_contiguous_target(self)) {
    std::vector<EncodedArg> fused_args = {encode_int_seq(self.sizes())};
    if (value_opt.has_value()) fused_args.push_back(val_arg);
    QueuedOp fused_op{
        value_opt.has_value() ? "aten.full.default" : "aten.zeros.default",
        std::move(fused_args),
        {{"dtype", EncodedArg::of_str(EncodedArg::Kind::Dtype, scalar_type_to_name(self.scalar_type()))},
         {"device", EncodedArg::of_str(EncodedArg::Kind::Device, "")}},
        {},
        {},
    };
    if (try_fuse_lazy_target_op(self, fused_op, epoch)) {
      state().stats.out_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
      return self;
    }
  }
  uint64_t h = materialize_if_lazy(self);
  uint64_t discard_h = alloc_client_handle();
  std::vector<EncodedArg> args = {EncodedArg::of_handle(h)};
  if (value_opt.has_value()) args.push_back(std::move(val_arg));
  enqueue_op_and_maybe_flush(
      QueuedOp{value_opt.has_value() ? "aten.fill_.Scalar" : "aten.zero_.default", std::move(args), {}, {}, {discard_h}});
  enqueue_free_handle(epoch, discard_h);
  state().stats.out_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
  return self;
}

at::Tensor& vxpu_fill_scalar(at::Tensor& self, const at::Scalar& value) {
  return vxpu_fill_or_zero_impl(self, value);
}

at::Tensor& vxpu_zero_(at::Tensor& self) {
  return vxpu_fill_or_zero_impl(self, std::nullopt);
}

at::Scalar vxpu_local_scalar_dense(const at::Tensor& self) {
  return download_vxpu_tensor(materialize_if_lazy(self), static_cast<int64_t>(self.nbytes())).item();
}

// ---------------------------------------------------------------------------
// Catch-all boxed fallback for PrivateUse1
// ---------------------------------------------------------------------------

std::string format_op_name(const c10::FunctionSchema& schema) {
  std::string name = schema.name();
  if (auto pos = name.find("::"); pos != std::string::npos) {
    name.replace(pos, 2, ".");
  }
  const std::string& overload = schema.overload_name();
  return name + "." + (overload.empty() ? "default" : overload);
}

const c10::TypePtr& unwrap_optional_type(const c10::TypePtr& t) {
  return (t && t->kind() == c10::TypeKind::OptionalType)
      ? t->castRaw<c10::OptionalType>()->getElementType()
      : t;
}

uint64_t queue_scalar_tensor_from_cpu(const at::Tensor& cpu_scalar, std::vector<uint64_t>& temp_handles) {
  c10::Scalar s = cpu_scalar.item();
  EncodedArg val_arg;
  if (!try_encode_scalar(s, val_arg)) {
    uint64_t h = upload_cpu_tensor(cpu_scalar.contiguous());
    temp_handles.push_back(h);
    return h;
  }
  uint64_t h = alloc_client_handle();
  QueuedOp qop{
      "aten.scalar_tensor.default",
      {std::move(val_arg)},
      {{"dtype", EncodedArg::of_str(EncodedArg::Kind::Dtype, scalar_type_to_name(cpu_scalar.scalar_type()))},
       {"device", EncodedArg::of_str(EncodedArg::Kind::Device, "")}},
      {},
      {h},
  };
  enqueue_op_and_maybe_flush(std::move(qop));
  temp_handles.push_back(h);
  return h;
}

EncodedArg encode_ivalue(
    const c10::IValue& iv,
    const c10::TypePtr& real_type,
    std::vector<uint64_t>& temp_handles) {
  if (iv.isNone() || iv.isGenerator()) return EncodedArg::none();
  const auto& unwrapped = unwrap_optional_type(real_type);
  if (iv.isInt() && unwrapped) {
    if (unwrapped->kind() == c10::TypeKind::ScalarTypeType)
      return EncodedArg::of_str(EncodedArg::Kind::Dtype, scalar_type_to_name(iv.toScalarType()));
    if (unwrapped->kind() == c10::TypeKind::LayoutType)
      return EncodedArg::of_str(EncodedArg::Kind::Layout, layout_to_name(iv.toLayout()));
    if (unwrapped->kind() == c10::TypeKind::MemoryFormatType)
      return EncodedArg::of_str(EncodedArg::Kind::MemoryFormat, memory_format_to_name(iv.toMemoryFormat()));
  }
  if (iv.isBool()) return EncodedArg::of_bool(iv.toBool());
  if (iv.isInt()) return EncodedArg::of_int(iv.toInt());
  if (iv.isSymInt()) return EncodedArg::of_int(iv.toSymInt().expect_int());
  if (iv.isDouble()) return EncodedArg::of_double(iv.toDouble());
  if (iv.isString()) return EncodedArg::of_str(EncodedArg::Kind::String, iv.toStringRef());
  if (iv.isDevice()) {
    c10::Device d = iv.toDevice();
    return EncodedArg::of_str(EncodedArg::Kind::Device, d.is_privateuseone() ? "" : d.str());
  }
  if (iv.isTensor()) {
    const at::Tensor& t = iv.toTensor();
    if (!t.defined()) return EncodedArg::none();
    if (t.device().is_privateuseone()) return EncodedArg::of_handle(materialize_if_lazy(t));
    if (t.device().is_cpu()) {
      if (t.dim() == 0) return EncodedArg::of_handle(queue_scalar_tensor_from_cpu(t, temp_handles));
      uint64_t h = upload_cpu_tensor(t.contiguous());
      temp_handles.push_back(h);
      return EncodedArg::of_handle(h);
    }
    TORCH_CHECK(false, "vxpu cannot mix tensor on device ", t.device());
  }
  if (iv.isList()) {
    c10::TypePtr elem_type = (unwrapped && unwrapped->kind() == c10::TypeKind::ListType)
        ? unwrapped->castRaw<c10::ListType>()->getElementType()
        : nullptr;
    std::vector<EncodedArg> items;
    for (const c10::IValue& elem : iv.toList()) {
      items.push_back(encode_ivalue(elem, elem_type, temp_handles));
    }
    return EncodedArg::of_seq(false, std::move(items));
  }
  if (iv.isTuple()) {
    std::vector<EncodedArg> items;
    for (const c10::IValue& elem : iv.toTupleRef().elements()) {
      items.push_back(encode_ivalue(elem, nullptr, temp_handles));
    }
    return EncodedArg::of_seq(true, std::move(items));
  }
  TORCH_CHECK(false, "vxpu_fallback: unsupported IValue tag ", iv.tagKind());
}

at::Tensor make_meta_like(const at::Tensor& t) {
  if (!t.defined()) return t;
  if (t.device().is_cpu() && t.dim() == 0) {
    if (t.unsafeGetTensorImpl()->is_wrapped_number()) return t;
    return at::Tensor(at::detail::empty_meta({}, t.scalar_type()));
  }
  if (t.storage_offset() == 0) {
    return at::Tensor(at::detail::empty_strided_meta(t.sizes(), t.strides(), t.scalar_type()));
  }
  size_t itemsize = c10::elementSize(t.scalar_type());
  size_t nbytes = at::detail::computeStorageNbytes(
      t.sizes(), t.strides(), itemsize, static_cast<size_t>(std::max<int64_t>(0, t.storage_offset())));
  at::Tensor base(at::detail::empty_meta({static_cast<int64_t>((nbytes + itemsize - 1) / itemsize)}, t.scalar_type()));
  return base.as_strided(t.sizes(), t.strides(), t.storage_offset());
}

bool to_meta_ivalue(const c10::IValue& iv, c10::IValue& out) {
  if (iv.isNone() || iv.isBool() || iv.isInt() || iv.isDouble() || iv.isString() || iv.isSymInt() || iv.isGenerator()) {
    out = iv;
    return true;
  }
  if (iv.isDevice()) {
    out = iv.toDevice().is_privateuseone() ? c10::IValue(c10::Device(c10::DeviceType::Meta)) : iv;
    return true;
  }
  if (iv.isTensor()) {
    const at::Tensor& t = iv.toTensor();
    if (!t.defined()) { out = iv; return true; }
    if (t.device().is_privateuseone() || (t.device().is_cpu() && t.dim() == 0)) {
      out = c10::IValue(make_meta_like(t));
      return true;
    }
    return false;
  }
  if (iv.isTensorList()) {
    c10::List<at::Tensor> meta_list;
    for (const at::Tensor& t : iv.toTensorList()) {
      if (!t.defined()) { meta_list.push_back(t); continue; }
      if (!t.device().is_privateuseone() && !(t.device().is_cpu() && t.dim() == 0)) return false;
      meta_list.push_back(make_meta_like(t));
    }
    out = c10::IValue(std::move(meta_list));
    return true;
  }
  if (iv.isList()) {
    auto in_list = iv.toList();
    auto kind = in_list.elementType()->kind();
    if (kind == c10::TypeKind::IntType || kind == c10::TypeKind::SymIntType ||
        kind == c10::TypeKind::FloatType || kind == c10::TypeKind::BoolType || kind == c10::TypeKind::StringType) {
      out = iv;
      return true;
    }
    c10::impl::GenericList meta_list(in_list.elementType());
    for (const c10::IValue& elem : in_list) {
      c10::IValue c;
      if (!to_meta_ivalue(elem, c)) return false;
      meta_list.push_back(std::move(c));
    }
    out = c10::IValue(std::move(meta_list));
    return true;
  }
  if (iv.isTuple()) {
    std::vector<c10::IValue> elems;
    for (const c10::IValue& elem : iv.toTupleRef().elements()) {
      c10::IValue c;
      if (!to_meta_ivalue(elem, c)) return false;
      elems.push_back(std::move(c));
    }
    out = c10::ivalue::Tuple::create(std::move(elems));
    return true;
  }
  return false;
}

bool wrap_meta_output(const c10::IValue& meta_iv, c10::IValue& out, std::vector<uint64_t>& output_handles) {
  if (meta_iv.isNone()) { out = meta_iv; return true; }
  if (meta_iv.isTensor()) {
    const at::Tensor& m = meta_iv.toTensor();
    if (!m.defined()) { out = meta_iv; return true; }
    if (!m.is_meta() || m.layout() != c10::Layout::Strided) return false;
    uint64_t h = alloc_client_handle();
    output_handles.push_back(h);
    out = c10::IValue(make_vxpu_tensor(h, m.sizes(), m.strides(), m.storage_offset(), m.scalar_type()));
    return true;
  }
  if (meta_iv.isTensorList()) {
    c10::List<at::Tensor> wrapped;
    for (const at::Tensor& m : meta_iv.toTensorList()) {
      if (!m.defined()) { wrapped.push_back(m); continue; }
      if (!m.is_meta() || m.layout() != c10::Layout::Strided) return false;
      uint64_t h = alloc_client_handle();
      output_handles.push_back(h);
      wrapped.push_back(make_vxpu_tensor(h, m.sizes(), m.strides(), m.storage_offset(), m.scalar_type()));
    }
    out = c10::IValue(std::move(wrapped));
    return true;
  }
  if (meta_iv.isTuple()) {
    std::vector<c10::IValue> wrapped;
    for (const c10::IValue& elem : meta_iv.toTupleRef().elements()) {
      c10::IValue w;
      if (!wrap_meta_output(elem, w, output_handles)) return false;
      wrapped.push_back(std::move(w));
    }
    out = c10::ivalue::Tuple::create(std::move(wrapped));
    return true;
  }
  return false;
}

size_t count_tensors_in_ivalue(const c10::IValue& iv) {
  if (iv.isTensor()) return iv.toTensor().defined() ? 1 : 0;
  size_t n = 0;
  if (iv.isTensorList()) {
    for (const at::Tensor& t : iv.toTensorList()) n += t.defined() ? 1 : 0;
  } else if (iv.isTuple()) {
    for (const c10::IValue& e : iv.toTupleRef().elements()) n += count_tensors_in_ivalue(e);
  }
  return n;
}

// Checks whether every return of schema aliases a write-annotated input tensor
// (e.g., aten::add.out, aten::mm.out, aten::zero_, aten::fill_.Scalar).
bool match_mutating_returns(
    const c10::FunctionSchema& schema,
    const torch::jit::Stack& stack,
    size_t stack_base,
    std::vector<c10::IValue>& matched_returns,
    size_t& num_discard_handles) {
  matched_returns.clear();
  num_discard_handles = 0;
  const auto& args = schema.arguments();
  for (const auto& ret : schema.returns()) {
    const auto* ret_alias = ret.alias_info();
    if (ret_alias == nullptr || !ret_alias->isWrite()) return false;
    int matched = -1;
    for (size_t i = 0; i < args.size() && matched < 0; ++i) {
      const auto* arg_alias = args[i].alias_info();
      if (arg_alias == nullptr || !arg_alias->isWrite()) continue;
      for (const auto& sym : ret_alias->beforeSets()) {
        if (arg_alias->beforeSets().count(sym) > 0) {
          matched = static_cast<int>(i);
          break;
        }
      }
    }
    if (matched < 0) return false;
    const c10::IValue& arg_iv = stack[stack_base + static_cast<size_t>(matched)];
    if (!arg_iv.isTensor() && !arg_iv.isTensorList()) return false;
    num_discard_handles += count_tensors_in_ivalue(arg_iv);
    matched_returns.push_back(arg_iv);
  }
  return true;
}

c10::IValue decode_py_sync_result(const py::object& obj) {
  if (obj.is_none()) return {};
  py::tuple tagged = obj.cast<py::tuple>();
  switch (tagged[0].cast<int>()) {
    case 0: return {};
    case 1: return c10::IValue(tagged[1].cast<bool>());
    case 2: return c10::IValue(tagged[1].cast<int64_t>());
    case 3: return c10::IValue(tagged[1].cast<double>());
    case 4: return c10::IValue(tagged[1].cast<std::string>());
    case 5: {
      return c10::IValue(make_vxpu_tensor(
          tagged[1].cast<uint64_t>(),
          tagged[2].cast<std::vector<int64_t>>(),
          tagged[3].cast<std::vector<int64_t>>(),
          0,
          checked_scalar_type(tagged[4].cast<int>())));
    }
    case 6: {
      bool is_tuple = tagged[1].cast<bool>();
      py::list items = tagged[2].cast<py::list>();
      std::vector<c10::IValue> elems;
      bool all_tensors = true;
      for (const auto& item : items) {
        c10::IValue val = decode_py_sync_result(py::reinterpret_borrow<py::object>(item));
        all_tensors &= val.isTensor();
        elems.push_back(std::move(val));
      }
      if (is_tuple) return c10::ivalue::Tuple::create(std::move(elems));
      if (all_tensors) {
        c10::List<at::Tensor> tlist;
        for (const auto& e : elems) tlist.push_back(e.toTensor());
        return c10::IValue(std::move(tlist));
      }
      c10::impl::GenericList glist(c10::AnyType::get());
      for (auto& e : elems) glist.push_back(std::move(e));
      return c10::IValue(std::move(glist));
    }
    default: TORCH_CHECK(false, "unknown sync result kind");
  }
}

void sync_mutated_tensor_metadata(const at::Tensor& dst, const at::Tensor& meta_out) {
  if (!dst.defined() || !meta_out.defined() || !dst.device().is_privateuseone()) return;
  if (dst.sizes() == meta_out.sizes() && dst.strides() == meta_out.strides() &&
      dst.storage_offset() == meta_out.storage_offset()) {
    return;
  }
  auto* impl = dst.unsafeGetTensorImpl();
  impl->set_sizes_and_strides(meta_out.sizes(), meta_out.strides(), meta_out.storage_offset());
  size_t needed = at::detail::computeStorageNbytes(
      meta_out.sizes(),
      meta_out.strides(),
      impl->itemsize(),
      static_cast<size_t>(std::max<int64_t>(0, meta_out.storage_offset())));
  if (needed > dst.storage().nbytes()) dst.storage().set_nbytes(needed);
  auto* ctx = get_handle_ctx(dst);
  std::lock_guard<std::mutex> lock(ctx->mu);
  if (ctx->handle == 0) record_lazy_meta_locked(ctx, dst, dst.scalar_type());
}

void resize_out_tensor_metadata_if_needed(
    const at::Tensor& dst,
    at::IntArrayRef target_sizes,
    at::IntArrayRef target_strides) {
  if (!dst.defined() || !dst.device().is_privateuseone()) return;
  if (dst.sizes() == target_sizes) return;
  auto* impl = dst.unsafeGetTensorImpl();
  const size_t prev_storage_nbytes = dst.storage().nbytes();
  impl->set_sizes_and_strides(target_sizes, target_strides, dst.storage_offset());
  size_t needed = at::detail::computeStorageNbytes(
      target_sizes,
      target_strides,
      impl->itemsize(),
      static_cast<size_t>(std::max<int64_t>(0, dst.storage_offset())));
  if (needed > prev_storage_nbytes) {
    dst.storage().set_nbytes(needed);
    auto* ctx = get_handle_ctx(dst);
    std::lock_guard<std::mutex> lock(ctx->mu);
    if (ctx->handle == 0) record_lazy_meta_locked(ctx, dst, dst.scalar_type());
  }
}

enum class FastShapeKind : uint8_t {
  None = 0,
  UnarySameFloatOrInt,
  UnarySameFloat,
  UnaryGelu,
  UnaryFloatPromote,
  UnaryBitwiseNot,
  BinaryAdd,
  BinarySub,
  BinaryMul,
  BinaryDiv,
  BinaryDivMode,
  BinaryCompare,
  BinaryBitwise,
  ScalarAdd,
  ScalarSub,
  ScalarMul,
  ScalarDiv,
  ScalarDivMode,
  ScalarCompare,
  PowScalar,
  WhereSelf,
  Cat,
  IndexSelect,
  AllReduceSame,
  AllReduceBool,
  MeanDim,
  BoolReduceDim,
  Argmax,
  Mm,
  Bmm,
  Addmm,
  ThresholdBackward,
};

struct InferredTensorMeta {
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  c10::ScalarType dtype = c10::ScalarType::Undefined;
};

struct OpDispatchInfo {
  std::string op_name;
  bool is_single_kwarg_out = false;
  size_t out_arg_idx = 0;
  std::optional<c10::OperatorHandle> functional_op;
  std::string functional_op_name;
  FastShapeKind fast_shape_kind = FastShapeKind::None;
  bool is_same_shape_pointwise_out_op = false;
  bool is_positional_metadata_mutator = false;
  bool is_arange_start_out = false;
};

bool is_fast_float_dtype(c10::ScalarType dt) {
  return dt == c10::ScalarType::Half || dt == c10::ScalarType::Float ||
      dt == c10::ScalarType::Double || dt == c10::ScalarType::BFloat16;
}

bool is_fast_int_dtype(c10::ScalarType dt) {
  return dt == c10::ScalarType::Byte || dt == c10::ScalarType::Char ||
      dt == c10::ScalarType::Short || dt == c10::ScalarType::Int ||
      dt == c10::ScalarType::Long;
}

bool is_fast_real_or_bool_dtype(c10::ScalarType dt) {
  return is_fast_float_dtype(dt) || is_fast_int_dtype(dt) || dt == c10::ScalarType::Bool;
}

bool is_fast_tensor_input(const at::Tensor& t) {
  return t.defined() &&
      (t.device().is_privateuseone() || (t.device().is_cpu() && t.dim() == 0));
}

bool is_contiguous_memory_format(const at::Tensor& t) {
  return t.is_contiguous() && t.suggest_memory_format() == c10::MemoryFormat::Contiguous;
}

bool try_broadcast_shapes(at::IntArrayRef a, at::IntArrayRef b, std::vector<int64_t>& out) {
  const size_t ndim_a = a.size();
  const size_t ndim_b = b.size();
  const size_t ndim = std::max(ndim_a, ndim_b);
  out.resize(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    int64_t da = (i < ndim - ndim_a) ? 1 : a[i - (ndim - ndim_a)];
    int64_t db = (i < ndim - ndim_b) ? 1 : b[i - (ndim - ndim_b)];
    if (da == db) {
      out[i] = da;
    } else if (da == 1) {
      out[i] = db;
    } else if (db == 1) {
      out[i] = da;
    } else {
      return false;
    }
  }
  return true;
}

FastShapeKind classify_fast_shape(const c10::FunctionSchema& schema) {
  if (schema.returns().size() != 1 ||
      schema.returns()[0].type()->kind() != c10::TypeKind::TensorType ||
      schema.returns()[0].alias_info() != nullptr) {
    return FastShapeKind::None;
  }
  const std::string& name = schema.name();
  const std::string& ov = schema.overload_name();
  const size_t nargs = schema.arguments().size();

  if (ov.empty()) {
    if (nargs == 1 && (name == "aten::relu" || name == "aten::neg" || name == "aten::abs")) {
      return FastShapeKind::UnarySameFloatOrInt;
    }
    if (nargs == 1 && name == "aten::silu") {
      return FastShapeKind::UnarySameFloat;
    }
    if (nargs == 2 && name == "aten::gelu") {
      return FastShapeKind::UnaryGelu;
    }
    if (nargs == 1 &&
        (name == "aten::sigmoid" || name == "aten::tanh" || name == "aten::exp" ||
         name == "aten::log" || name == "aten::rsqrt" || name == "aten::sqrt" ||
         name == "aten::sin" || name == "aten::cos")) {
      return FastShapeKind::UnaryFloatPromote;
    }
    if (nargs == 1 && name == "aten::bitwise_not") return FastShapeKind::UnaryBitwiseNot;
    if (nargs == 2 && name == "aten::cat") return FastShapeKind::Cat;
    if (nargs == 3 && name == "aten::index_select") return FastShapeKind::IndexSelect;
    if (nargs == 1 && (name == "aten::max" || name == "aten::min")) return FastShapeKind::AllReduceSame;
    if (nargs == 1 && (name == "aten::all" || name == "aten::any")) return FastShapeKind::AllReduceBool;
    if (nargs == 3 && name == "aten::argmax") return FastShapeKind::Argmax;
    if (nargs == 2 && name == "aten::mm") return FastShapeKind::Mm;
    if (nargs == 2 && name == "aten::bmm") return FastShapeKind::Bmm;
    if (nargs == 5 && name == "aten::addmm") return FastShapeKind::Addmm;
    if (nargs == 3 && name == "aten::threshold_backward") return FastShapeKind::ThresholdBackward;
    return FastShapeKind::None;
  }
  if (ov == "Tensor") {
    if (nargs == 3 && name == "aten::add") return FastShapeKind::BinaryAdd;
    if (nargs == 3 && name == "aten::sub") return FastShapeKind::BinarySub;
    if (nargs == 2 && name == "aten::mul") return FastShapeKind::BinaryMul;
    if (nargs == 2 && name == "aten::div") return FastShapeKind::BinaryDiv;
    if (nargs == 2 &&
        (name == "aten::eq" || name == "aten::ne" || name == "aten::lt" ||
         name == "aten::le" || name == "aten::gt" || name == "aten::ge")) {
      return FastShapeKind::BinaryCompare;
    }
    if (nargs == 2 &&
        (name == "aten::bitwise_and" || name == "aten::bitwise_or" || name == "aten::bitwise_xor")) {
      return FastShapeKind::BinaryBitwise;
    }
    return FastShapeKind::None;
  }
  if (ov == "Tensor_mode" && nargs == 3 && name == "aten::div") {
    return FastShapeKind::BinaryDivMode;
  }
  if (ov == "Scalar") {
    if (nargs == 3 && name == "aten::add") return FastShapeKind::ScalarAdd;
    if (nargs == 3 && name == "aten::sub") return FastShapeKind::ScalarSub;
    if (nargs == 2 && name == "aten::mul") return FastShapeKind::ScalarMul;
    if (nargs == 2 && name == "aten::div") return FastShapeKind::ScalarDiv;
    if (nargs == 2 &&
        (name == "aten::eq" || name == "aten::ne" || name == "aten::lt" ||
         name == "aten::le" || name == "aten::gt" || name == "aten::ge")) {
      return FastShapeKind::ScalarCompare;
    }
    return FastShapeKind::None;
  }
  if (ov == "Scalar_mode" && nargs == 3 && name == "aten::div") {
    return FastShapeKind::ScalarDivMode;
  }
  if (ov == "Tensor_Scalar" && nargs == 2 && name == "aten::pow") {
    return FastShapeKind::PowScalar;
  }
  if (ov == "self" && nargs == 3 && name == "aten::where") {
    return FastShapeKind::WhereSelf;
  }
  if (ov == "dim") {
    if (nargs == 4 && name == "aten::mean") return FastShapeKind::MeanDim;
    if (nargs == 3 && (name == "aten::all" || name == "aten::any")) return FastShapeKind::BoolReduceDim;
  }
  return FastShapeKind::None;
}

bool schema_matches_functional_counterpart(
    const c10::FunctionSchema& out_schema,
    size_t out_arg_idx,
    const c10::FunctionSchema& cand_schema) {
  if (cand_schema.returns().size() != 1) return false;
  const auto& ret = cand_schema.returns()[0];
  if (ret.type()->kind() != c10::TypeKind::TensorType || ret.alias_info() != nullptr) {
    return false;
  }
  const auto& out_args = out_schema.arguments();
  const auto& cand_args = cand_schema.arguments();
  if (cand_args.size() + 1 != out_args.size()) return false;
  for (size_t i = 0; i < out_args.size(); ++i) {
    if (i == out_arg_idx) continue;
    size_t k = i < out_arg_idx ? i : i - 1;
    if (cand_args[k].name() != out_args[i].name() ||
        cand_args[k].kwarg_only() != out_args[i].kwarg_only() ||
        *cand_args[k].real_type() != *out_args[i].real_type()) {
      return false;
    }
    if (cand_args[k].alias_info() != nullptr && cand_args[k].alias_info()->isWrite()) {
      return false;
    }
  }
  return true;
}

std::optional<c10::OperatorHandle> find_matching_functional_op(
    const c10::FunctionSchema& out_schema,
    size_t out_arg_idx) {
  const std::string& name = out_schema.name();
  if (name.rfind("aten::", 0) != 0) return std::nullopt;
  const std::string& ov = out_schema.overload_name();

  std::vector<std::string> candidates;
  if (ov == "out" || ov == "grad_input") {
    candidates.emplace_back("");
    candidates.emplace_back("Tensor");
    candidates.emplace_back("dim");
  } else if (ov.size() > 4 && ov.compare(ov.size() - 4, 4, "_out") == 0) {
    std::string prefix = ov.substr(0, ov.size() - 4);
    candidates.push_back(prefix);
    candidates.push_back("dim_" + prefix);
    candidates.emplace_back("");
  } else if (ov.size() > 4 && ov.compare(0, 4, "out_") == 0) {
    std::string suffix = ov.substr(4);
    candidates.push_back("Tensor_" + suffix);
    candidates.push_back(suffix);
    candidates.emplace_back("");
  } else {
    return std::nullopt;
  }

  auto& dispatcher = c10::Dispatcher::singleton();
  for (const std::string& cand_ov : candidates) {
    auto found = dispatcher.findSchema({name, cand_ov});
    if (found.has_value() && schema_matches_functional_counterpart(out_schema, out_arg_idx, found->schema())) {
      return found;
    }
  }
  return std::nullopt;
}

OpDispatchInfo build_op_dispatch_info(const c10::OperatorHandle& op) {
  static const auto* kPointwiseOutOps = new std::unordered_set<std::string>{
      "aten.add.out", "aten.sub.out", "aten.mul.out", "aten.div.out",
      "aten.neg.out", "aten.abs.out", "aten.exp.out", "aten.log.out",
      "aten.sqrt.out", "aten.rsqrt.out", "aten.relu.out", "aten.silu.out",
      "aten.gelu.out", "aten.sigmoid.out", "aten.tanh.out", "aten.clamp.out",
      "aten.eq.Tensor_out", "aten.lt.Tensor_out", "aten.gt.Tensor_out",
      "aten.threshold_backward.grad_input",
  };

  const c10::FunctionSchema& schema = op.schema();
  OpDispatchInfo info;
  info.op_name = format_op_name(schema);
  info.is_same_shape_pointwise_out_op = kPointwiseOutOps->count(info.op_name) > 0;
  info.is_positional_metadata_mutator =
      schema.name() == "aten::set_" || schema.name() == "aten::resize_as_";
  info.is_arange_start_out = (info.op_name == "aten.arange.start_out");

  // Check whether schema is a single-output *.out op aliasing one kwarg-only Tensor.
  if (schema.returns().size() == 1 &&
      schema.returns()[0].type()->kind() == c10::TypeKind::TensorType &&
      schema.returns()[0].alias_info() != nullptr &&
      schema.returns()[0].alias_info()->isWrite()) {
    const auto* ret_alias = schema.returns()[0].alias_info();
    const auto& args = schema.arguments();
    int write_idx = -1;
    bool multiple_writes = false;
    for (size_t i = 0; i < args.size(); ++i) {
      const auto* arg_alias = args[i].alias_info();
      if (arg_alias == nullptr || !arg_alias->isWrite()) continue;
      if (write_idx >= 0) {
        multiple_writes = true;
        break;
      }
      write_idx = static_cast<int>(i);
    }
    if (!multiple_writes && write_idx >= 0) {
      const auto& out_arg = args[static_cast<size_t>(write_idx)];
      if (out_arg.kwarg_only() && out_arg.type()->kind() == c10::TypeKind::TensorType) {
        bool aliases_ret = false;
        for (const auto& sym : ret_alias->beforeSets()) {
          if (out_arg.alias_info()->beforeSets().count(sym) > 0) {
            aliases_ret = true;
            break;
          }
        }
        if (aliases_ret) {
          info.is_single_kwarg_out = true;
          info.out_arg_idx = static_cast<size_t>(write_idx);
          info.functional_op = find_matching_functional_op(schema, info.out_arg_idx);
          if (info.functional_op.has_value()) {
            info.functional_op_name = format_op_name(info.functional_op->schema());
            info.fast_shape_kind = classify_fast_shape(info.functional_op->schema());
          }
        }
      }
    }
  }

  if (!info.is_single_kwarg_out) {
    info.fast_shape_kind = classify_fast_shape(schema);
  }
  return info;
}

const OpDispatchInfo& get_op_dispatch_info(const c10::OperatorHandle& op) {
  const c10::FunctionSchema& schema = op.schema();
  if (schema.name().rfind("aten::", 0) == 0) {
    thread_local std::unordered_map<const c10::FunctionSchema*, OpDispatchInfo> cache;
    auto it = cache.find(&schema);
    if (it != cache.end()) return it->second;
    auto [inserted, _] = cache.emplace(&schema, build_op_dispatch_info(op));
    return inserted->second;
  }
  thread_local OpDispatchInfo scratch;
  scratch = build_op_dispatch_info(op);
  return scratch;
}

const c10::IValue& stack_arg_skipping(
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    size_t k) {
  return stack[stack_base + (k < skip_idx ? k : k + 1)];
}

bool check_alpha_arg(const c10::IValue& alpha_iv, c10::ScalarType out_dt) {
  if (!alpha_iv.isInt() && !alpha_iv.isDouble() && !alpha_iv.isBool()) return false;
  if (alpha_iv.isBool() && out_dt != c10::ScalarType::Bool) return false;
  if (alpha_iv.isDouble() && !is_fast_float_dtype(out_dt)) return false;
  return true;
}

bool finalize_div_dtype(c10::ScalarType rt, const c10::IValue* mode_iv, c10::ScalarType& out_dt) {
  if (mode_iv == nullptr || mode_iv->isNone()) {
    out_dt = is_fast_float_dtype(rt) ? rt : at::typeMetaToScalarType(at::get_default_dtype());
    return true;
  }
  if (!mode_iv->isString()) return false;
  const std::string& mode = mode_iv->toStringRef();
  if (mode == "trunc" || mode == "floor") {
    if (rt == c10::ScalarType::Bool) return false;
    out_dt = rt;
    return true;
  }
  return false;
}

bool finalize_binary_dtype(
    FastShapeKind kind,
    c10::ScalarType rt,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    c10::ScalarType& out_dt) {
  if (kind == FastShapeKind::BinaryCompare || kind == FastShapeKind::ScalarCompare) {
    out_dt = c10::ScalarType::Bool;
    return true;
  }
  if (kind == FastShapeKind::BinaryAdd || kind == FastShapeKind::ScalarAdd) {
    if (!check_alpha_arg(stack_arg_skipping(stack, stack_base, skip_idx, 2), rt)) return false;
    out_dt = rt;
    return true;
  }
  if (kind == FastShapeKind::BinarySub || kind == FastShapeKind::ScalarSub) {
    if (rt == c10::ScalarType::Bool ||
        !check_alpha_arg(stack_arg_skipping(stack, stack_base, skip_idx, 2), rt)) {
      return false;
    }
    out_dt = rt;
    return true;
  }
  if (kind == FastShapeKind::BinaryMul || kind == FastShapeKind::ScalarMul ||
      kind == FastShapeKind::BinaryBitwise) {
    out_dt = rt;
    return true;
  }
  if (kind == FastShapeKind::BinaryDiv || kind == FastShapeKind::ScalarDiv) {
    return finalize_div_dtype(rt, nullptr, out_dt);
  }
  const c10::IValue& mode_iv = stack_arg_skipping(stack, stack_base, skip_idx, 2);
  return finalize_div_dtype(rt, &mode_iv, out_dt);
}

bool try_infer_unary_meta(
    FastShapeKind kind,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  const c10::IValue& self_iv = stack_arg_skipping(stack, stack_base, skip_idx, 0);
  if (!self_iv.isTensor()) return false;
  const at::Tensor& self = self_iv.toTensor();
  if (!is_fast_tensor_input(self) || !is_contiguous_memory_format(self)) return false;
  c10::ScalarType dt = self.scalar_type();
  c10::ScalarType out_dt = dt;
  if (kind == FastShapeKind::UnarySameFloatOrInt) {
    if (!is_fast_float_dtype(dt) && !is_fast_int_dtype(dt)) return false;
  } else if (kind == FastShapeKind::UnarySameFloat) {
    if (!is_fast_float_dtype(dt)) return false;
  } else if (kind == FastShapeKind::UnaryGelu) {
    const c10::IValue& approx_iv = stack_arg_skipping(stack, stack_base, skip_idx, 1);
    if (!is_fast_float_dtype(dt) || !approx_iv.isString()) return false;
    const std::string& approx = approx_iv.toStringRef();
    if (approx != "none" && approx != "tanh") return false;
  } else if (kind == FastShapeKind::UnaryBitwiseNot) {
    if (!is_fast_int_dtype(dt) && dt != c10::ScalarType::Bool) return false;
  } else {
    if (is_fast_float_dtype(dt)) {
      out_dt = dt;
    } else if (is_fast_int_dtype(dt) || dt == c10::ScalarType::Bool) {
      out_dt = at::typeMetaToScalarType(at::get_default_dtype());
    } else {
      return false;
    }
  }
  out_meta.sizes.assign(self.sizes().begin(), self.sizes().end());
  out_meta.strides = compute_contiguous_strides(out_meta.sizes);
  out_meta.dtype = out_dt;
  return true;
}

bool try_infer_binary_or_scalar_meta(
    FastShapeKind kind,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  const c10::IValue& self_iv = stack_arg_skipping(stack, stack_base, skip_idx, 0);
  const c10::IValue& other_iv = stack_arg_skipping(stack, stack_base, skip_idx, 1);
  if (!self_iv.isTensor()) return false;
  const at::Tensor& self = self_iv.toTensor();
  if (!is_fast_tensor_input(self) || !is_contiguous_memory_format(self) ||
      !is_fast_real_or_bool_dtype(self.scalar_type())) {
    return false;
  }

  if (kind == FastShapeKind::PowScalar) {
    if (!is_fast_float_dtype(self.scalar_type())) return false;
    if (!other_iv.isInt() && !other_iv.isDouble() && !other_iv.isBool()) return false;
    out_meta.sizes.assign(self.sizes().begin(), self.sizes().end());
    out_meta.strides = compute_contiguous_strides(out_meta.sizes);
    out_meta.dtype = self.scalar_type();
    return true;
  }

  const bool is_scalar =
      kind == FastShapeKind::ScalarAdd || kind == FastShapeKind::ScalarSub ||
      kind == FastShapeKind::ScalarMul || kind == FastShapeKind::ScalarDiv ||
      kind == FastShapeKind::ScalarDivMode || kind == FastShapeKind::ScalarCompare;
  c10::ScalarType rt = c10::ScalarType::Bool;
  if (is_scalar) {
    if (!other_iv.isInt() && !other_iv.isDouble() && !other_iv.isBool()) return false;
    if (kind != FastShapeKind::ScalarCompare) rt = at::result_type(self, other_iv.toScalar());
    out_meta.sizes.assign(self.sizes().begin(), self.sizes().end());
  } else {
    if (!other_iv.isTensor()) return false;
    const at::Tensor& other = other_iv.toTensor();
    if (!is_fast_tensor_input(other) || !is_contiguous_memory_format(other) ||
        !is_fast_real_or_bool_dtype(other.scalar_type())) {
      return false;
    }
    if (kind == FastShapeKind::BinaryBitwise &&
        ((!is_fast_int_dtype(self.scalar_type()) && self.scalar_type() != c10::ScalarType::Bool) ||
         (!is_fast_int_dtype(other.scalar_type()) && other.scalar_type() != c10::ScalarType::Bool))) {
      return false;
    }
    if (!try_broadcast_shapes(self.sizes(), other.sizes(), out_meta.sizes)) return false;
    if (kind != FastShapeKind::BinaryCompare) rt = at::result_type(self, other);
  }
  if (!finalize_binary_dtype(kind, rt, stack, stack_base, skip_idx, out_meta.dtype)) return false;
  out_meta.strides = compute_contiguous_strides(out_meta.sizes);
  return true;
}

bool try_infer_cat_meta(
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  const c10::IValue& arg0 = stack_arg_skipping(stack, stack_base, skip_idx, 0);
  const c10::IValue& dim_iv = stack_arg_skipping(stack, stack_base, skip_idx, 1);
  if (!arg0.isTensorList() || !dim_iv.isInt()) return false;
  auto tensors = arg0.toTensorList();
  if (tensors.empty()) return false;
  const at::Tensor& first = tensors[0];
  if (!is_fast_tensor_input(first) || !is_contiguous_memory_format(first) ||
      !is_fast_real_or_bool_dtype(first.scalar_type())) {
    return false;
  }
  const int64_t rank = first.dim();
  if (rank < 1 || (rank == 1 && first.numel() == 0)) return false;
  int64_t dim = dim_iv.toInt();
  if (dim < 0) dim += rank;
  if (dim < 0 || dim >= rank) return false;
  out_meta.sizes.assign(first.sizes().begin(), first.sizes().end());
  c10::ScalarType dt = first.scalar_type();
  for (size_t i = 1; i < tensors.size(); ++i) {
    const at::Tensor& t = tensors[i];
    if (!is_fast_tensor_input(t) || !is_contiguous_memory_format(t) ||
        !is_fast_real_or_bool_dtype(t.scalar_type()) ||
        t.dim() != rank || (rank == 1 && t.numel() == 0)) {
      return false;
    }
    for (int64_t d = 0; d < rank; ++d) {
      if (d == dim) {
        out_meta.sizes[static_cast<size_t>(d)] += t.size(d);
      } else if (t.size(d) != out_meta.sizes[static_cast<size_t>(d)]) {
        return false;
      }
    }
    dt = c10::promoteTypes(dt, t.scalar_type());
  }
  out_meta.strides = compute_contiguous_strides(out_meta.sizes);
  out_meta.dtype = dt;
  return true;
}

bool try_infer_where_or_index_select_meta(
    FastShapeKind kind,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  const c10::IValue& arg0 = stack_arg_skipping(stack, stack_base, skip_idx, 0);
  if (!arg0.isTensor()) return false;
  const at::Tensor& self = arg0.toTensor();
  if (!is_fast_tensor_input(self)) return false;

  if (kind == FastShapeKind::WhereSelf) {
    const c10::IValue& a_iv = stack_arg_skipping(stack, stack_base, skip_idx, 1);
    const c10::IValue& b_iv = stack_arg_skipping(stack, stack_base, skip_idx, 2);
    if (!a_iv.isTensor() || !b_iv.isTensor()) return false;
    const at::Tensor& a = a_iv.toTensor();
    const at::Tensor& b = b_iv.toTensor();
    if (!is_fast_tensor_input(a) || !is_fast_tensor_input(b) ||
        !is_contiguous_memory_format(self) || !is_contiguous_memory_format(a) ||
        !is_contiguous_memory_format(b) || self.scalar_type() != c10::ScalarType::Bool ||
        !is_fast_real_or_bool_dtype(a.scalar_type()) || !is_fast_real_or_bool_dtype(b.scalar_type())) {
      return false;
    }
    std::vector<int64_t> tmp;
    if (!try_broadcast_shapes(self.sizes(), a.sizes(), tmp) ||
        !try_broadcast_shapes(tmp, b.sizes(), out_meta.sizes)) {
      return false;
    }
    out_meta.strides = compute_contiguous_strides(out_meta.sizes);
    out_meta.dtype = at::result_type(a, b);
    return true;
  }

  const c10::IValue& dim_iv = stack_arg_skipping(stack, stack_base, skip_idx, 1);
  const c10::IValue& idx_iv = stack_arg_skipping(stack, stack_base, skip_idx, 2);
  if (!dim_iv.isInt() || !idx_iv.isTensor()) return false;
  const at::Tensor& idx = idx_iv.toTensor();
  if (!is_fast_tensor_input(idx) || self.suggest_memory_format() != c10::MemoryFormat::Contiguous ||
      !is_fast_real_or_bool_dtype(self.scalar_type()) || self.dim() < 1 || idx.dim() > 1 ||
      (idx.scalar_type() != c10::ScalarType::Int && idx.scalar_type() != c10::ScalarType::Long)) {
    return false;
  }
  int64_t dim = dim_iv.toInt();
  if (dim < 0) dim += self.dim();
  if (dim < 0 || dim >= self.dim()) return false;
  out_meta.sizes.assign(self.sizes().begin(), self.sizes().end());
  out_meta.sizes[static_cast<size_t>(dim)] = idx.numel();
  out_meta.strides = compute_contiguous_strides(out_meta.sizes);
  out_meta.dtype = self.scalar_type();
  return true;
}

bool try_infer_reduce_meta(
    FastShapeKind kind,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  const c10::IValue& arg0 = stack_arg_skipping(stack, stack_base, skip_idx, 0);
  if (!arg0.isTensor()) return false;
  const at::Tensor& self = arg0.toTensor();
  if (!is_fast_tensor_input(self) || !is_fast_real_or_bool_dtype(self.scalar_type())) return false;

  if (kind == FastShapeKind::AllReduceSame || kind == FastShapeKind::AllReduceBool) {
    if (kind == FastShapeKind::AllReduceSame && self.numel() == 0) return false;
    out_meta.sizes.clear();
    out_meta.strides.clear();
    if (kind == FastShapeKind::AllReduceSame) {
      out_meta.dtype = self.scalar_type();
    } else {
      out_meta.dtype = self.scalar_type() == c10::ScalarType::Byte
          ? c10::ScalarType::Byte
          : c10::ScalarType::Bool;
    }
    return true;
  }

  const c10::IValue& dim_iv = stack_arg_skipping(stack, stack_base, skip_idx, 1);
  const c10::IValue& keepdim_iv = stack_arg_skipping(stack, stack_base, skip_idx, 2);
  if (!keepdim_iv.isBool() || self.suggest_memory_format() != c10::MemoryFormat::Contiguous) {
    return false;
  }
  const bool keepdim = keepdim_iv.toBool();
  const int64_t rank = self.dim();
  c10::ScalarType out_dt = self.scalar_type();
  if (kind == FastShapeKind::MeanDim) {
    const c10::IValue& dtype_iv = stack_arg_skipping(stack, stack_base, skip_idx, 3);
    if (!dtype_iv.isNone()) {
      if (!dtype_iv.isInt()) return false;
      out_dt = dtype_iv.toScalarType();
    }
    if (!is_fast_float_dtype(out_dt)) return false;
  } else if (kind == FastShapeKind::Argmax) {
    if (self.numel() == 0) return false;
    out_dt = c10::ScalarType::Long;
  } else {
    out_dt = self.scalar_type() == c10::ScalarType::Byte ? c10::ScalarType::Byte : c10::ScalarType::Bool;
  }

  const bool reduce_all =
      (kind != FastShapeKind::BoolReduceDim && dim_iv.isNone()) ||
      (kind == FastShapeKind::MeanDim && dim_iv.isIntList() && dim_iv.toIntList().empty());
  if (reduce_all) {
    out_meta.sizes.assign(keepdim ? static_cast<size_t>(rank) : 0, 1);
  } else if (rank > 0 && ((kind == FastShapeKind::MeanDim && dim_iv.isIntList()) ||
                          (kind != FastShapeKind::MeanDim && dim_iv.isInt()))) {
    std::vector<bool> reduced(static_cast<size_t>(rank), false);
    auto mark_dim = [&](int64_t d) {
      if (d < 0) d += rank;
      if (d < 0 || d >= rank || reduced[static_cast<size_t>(d)]) return false;
      reduced[static_cast<size_t>(d)] = true;
      return true;
    };
    if (kind == FastShapeKind::MeanDim) {
      for (int64_t d : dim_iv.toIntList()) {
        if (!mark_dim(d)) return false;
      }
    } else if (!mark_dim(dim_iv.toInt())) {
      return false;
    }
    out_meta.sizes.clear();
    for (int64_t i = 0; i < rank; ++i) {
      if (!reduced[static_cast<size_t>(i)]) {
        out_meta.sizes.push_back(self.size(i));
      } else if (keepdim) {
        out_meta.sizes.push_back(1);
      }
    }
  } else {
    return false;
  }
  // TensorIterator reductions on non-contiguous inputs can preserve the input's
  // non-reduced dimension stride order; fall back to Meta for >= 2D outputs.
  if (!is_contiguous_memory_format(self) && out_meta.sizes.size() > 1) return false;
  out_meta.strides = compute_contiguous_strides(out_meta.sizes);
  out_meta.dtype = out_dt;
  return true;
}

bool try_infer_matmul_or_threshold_meta(
    FastShapeKind kind,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  const c10::IValue& arg0 = stack_arg_skipping(stack, stack_base, skip_idx, 0);
  const c10::IValue& arg1 = stack_arg_skipping(stack, stack_base, skip_idx, 1);
  if (!arg0.isTensor() || !arg1.isTensor()) return false;
  const at::Tensor& a = arg0.toTensor();
  const at::Tensor& b = arg1.toTensor();
  if (!is_fast_tensor_input(a) || !is_fast_tensor_input(b)) return false;

  if (kind == FastShapeKind::Mm || kind == FastShapeKind::Bmm) {
    c10::ScalarType dt = a.scalar_type();
    if (b.scalar_type() != dt || (!is_fast_float_dtype(dt) && !is_fast_int_dtype(dt))) return false;
    if (kind == FastShapeKind::Mm) {
      if (a.dim() != 2 || b.dim() != 2 || a.size(1) != b.size(0)) return false;
      out_meta.sizes = {a.size(0), b.size(1)};
    } else {
      if (a.dim() != 3 || b.dim() != 3 || a.size(0) != b.size(0) || a.size(2) != b.size(1)) return false;
      out_meta.sizes = {a.size(0), a.size(1), b.size(2)};
    }
    out_meta.strides = compute_contiguous_strides(out_meta.sizes);
    out_meta.dtype = dt;
    return true;
  }

  if (kind == FastShapeKind::Addmm) {
    const c10::IValue& arg2 = stack_arg_skipping(stack, stack_base, skip_idx, 2);
    if (!arg2.isTensor()) return false;
    const at::Tensor& mat2 = arg2.toTensor();
    if (!is_fast_tensor_input(mat2)) return false;
    if (b.dim() != 2 || mat2.dim() != 2 || b.size(1) != mat2.size(0)) return false;
    c10::ScalarType dt = b.scalar_type();
    if (a.scalar_type() != dt || mat2.scalar_type() != dt ||
        (!is_fast_float_dtype(dt) && !is_fast_int_dtype(dt))) {
      return false;
    }
    if (!check_alpha_arg(stack_arg_skipping(stack, stack_base, skip_idx, 3), dt) ||
        !check_alpha_arg(stack_arg_skipping(stack, stack_base, skip_idx, 4), dt)) {
      return false;
    }
    std::vector<int64_t> target = {b.size(0), mat2.size(1)};
    std::vector<int64_t> bcast;
    if (!try_broadcast_shapes(a.sizes(), target, bcast) || bcast != target) return false;
    out_meta.sizes = std::move(target);
    out_meta.strides = compute_contiguous_strides(out_meta.sizes);
    out_meta.dtype = dt;
    return true;
  }

  // ThresholdBackward: grad_output and self share broadcasted shape and dtype.
  if (!is_contiguous_memory_format(a) || !is_contiguous_memory_format(b)) return false;
  c10::ScalarType dt = a.scalar_type();
  if (b.scalar_type() != dt || (!is_fast_float_dtype(dt) && !is_fast_int_dtype(dt))) return false;
  if (!try_broadcast_shapes(a.sizes(), b.sizes(), out_meta.sizes)) return false;
  out_meta.strides = compute_contiguous_strides(out_meta.sizes);
  out_meta.dtype = dt;
  return true;
}

// Pure-C++ output shape, stride, and dtype inference for common ATen ops.
// Uses skip_idx == num_args for functional ops and skip_idx == out_arg_idx for
// *.out ops so the same logic serves both fast-path Meta avoidance and fusion.
bool try_infer_common_op_meta(
    FastShapeKind kind,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  switch (kind) {
    case FastShapeKind::UnarySameFloatOrInt:
    case FastShapeKind::UnarySameFloat:
    case FastShapeKind::UnaryGelu:
    case FastShapeKind::UnaryFloatPromote:
    case FastShapeKind::UnaryBitwiseNot:
      return try_infer_unary_meta(kind, stack, stack_base, skip_idx, out_meta);
    case FastShapeKind::BinaryAdd:
    case FastShapeKind::BinarySub:
    case FastShapeKind::BinaryMul:
    case FastShapeKind::BinaryDiv:
    case FastShapeKind::BinaryDivMode:
    case FastShapeKind::BinaryCompare:
    case FastShapeKind::BinaryBitwise:
    case FastShapeKind::ScalarAdd:
    case FastShapeKind::ScalarSub:
    case FastShapeKind::ScalarMul:
    case FastShapeKind::ScalarDiv:
    case FastShapeKind::ScalarDivMode:
    case FastShapeKind::ScalarCompare:
    case FastShapeKind::PowScalar:
      return try_infer_binary_or_scalar_meta(kind, stack, stack_base, skip_idx, out_meta);
    case FastShapeKind::Cat:
      return try_infer_cat_meta(stack, stack_base, skip_idx, out_meta);
    case FastShapeKind::WhereSelf:
    case FastShapeKind::IndexSelect:
      return try_infer_where_or_index_select_meta(kind, stack, stack_base, skip_idx, out_meta);
    case FastShapeKind::AllReduceSame:
    case FastShapeKind::AllReduceBool:
    case FastShapeKind::MeanDim:
    case FastShapeKind::BoolReduceDim:
    case FastShapeKind::Argmax:
      return try_infer_reduce_meta(kind, stack, stack_base, skip_idx, out_meta);
    case FastShapeKind::Mm:
    case FastShapeKind::Bmm:
    case FastShapeKind::Addmm:
    case FastShapeKind::ThresholdBackward:
      return try_infer_matmul_or_threshold_meta(kind, stack, stack_base, skip_idx, out_meta);
    case FastShapeKind::None:
      return false;
  }
  return false;
}

// Elementwise out-variants whose output shape is strictly guaranteed to equal
// the common shape of their non-empty, same-shape positional tensor inputs.
bool is_same_shape_pointwise_out(
    const OpDispatchInfo& info,
    const torch::jit::Stack& stack,
    size_t stack_base,
    const std::vector<c10::Argument>& schema_args,
    const at::Tensor& out_tensor) {
  if (!info.is_same_shape_pointwise_out_op ||
      out_tensor.numel() == 0 || out_tensor.dim() == 0 || !is_contiguous_memory_format(out_tensor)) {
    return false;
  }
  bool saw_input = false;
  for (size_t i = 0; i < schema_args.size(); ++i) {
    if (schema_args[i].kwarg_only()) continue;
    const c10::IValue& iv = stack[stack_base + i];
    if (!iv.isTensor()) continue;
    const at::Tensor& t = iv.toTensor();
    if (!t.defined()) continue;
    saw_input = true;
    if (t.sizes() != out_tensor.sizes()) {
      return false;
    }
  }
  return saw_input;
}

// Probes a matching functional operator on Meta tensors to infer exact output
// shape, strides, and dtype without mutating a Meta out tensor.
bool probe_functional_meta(
    const c10::OperatorHandle& func_op,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t num_args,
    size_t skip_idx,
    InferredTensorMeta& out_meta) {
  torch::jit::Stack meta_stack;
  meta_stack.reserve(num_args - 1);
  for (size_t i = 0; i < num_args; ++i) {
    if (i == skip_idx) continue;
    c10::IValue converted;
    if (!to_meta_ivalue(stack[stack_base + i], converted)) return false;
    meta_stack.push_back(std::move(converted));
  }
  try {
    c10::AutoGradMode no_grad(false);
    at::AutoDispatchBelowADInplaceOrView ad_guard;
    func_op.callBoxed(&meta_stack);
  } catch (const std::exception&) {
    return false;
  }
  if (meta_stack.size() != 1 || !meta_stack[0].isTensor()) return false;
  const at::Tensor& m = meta_stack[0].toTensor();
  if (!m.defined() || !m.is_meta() || m.layout() != c10::Layout::Strided || m.storage_offset() != 0) {
    return false;
  }
  out_meta.sizes.assign(m.sizes().begin(), m.sizes().end());
  out_meta.strides.assign(m.strides().begin(), m.strides().end());
  out_meta.dtype = m.scalar_type();
  return true;
}

int scalar_type_category(c10::ScalarType dt) {
  if (dt == c10::ScalarType::Bool) return 0;
  if (c10::isIntegralType(dt, /*includeBool=*/false)) return 1;
  if (c10::isFloatingType(dt)) return 2;
  if (c10::isComplexType(dt)) return 3;
  return 4;
}

// Returns true when stripping is_wrapped_number() on a CPU 0-D scalar tensor
// (which queue_scalar_tensor_from_cpu sends as an unwrapped scalar_tensor)
// could change worker type promotion relative to out_tensor.scalar_type().
bool has_wrapped_0d_dtype_ambiguity(
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t num_args,
    size_t skip_idx,
    int64_t out_dim,
    c10::ScalarType out_dtype) {
  int max_nd_category = -1;
  for (size_t i = 0; i < num_args; ++i) {
    if (i == skip_idx) continue;
    const c10::IValue& iv = stack[stack_base + i];
    if (!iv.isTensor()) continue;
    const at::Tensor& t = iv.toTensor();
    if (t.defined() && t.dim() > 0) {
      max_nd_category = std::max(max_nd_category, scalar_type_category(t.scalar_type()));
    }
  }
  for (size_t i = 0; i < num_args; ++i) {
    if (i == skip_idx) continue;
    const c10::IValue& iv = stack[stack_base + i];
    if (!iv.isTensor()) continue;
    const at::Tensor& t = iv.toTensor();
    if (t.defined() && t.device().is_cpu() && t.dim() == 0 &&
        t.unsafeGetTensorImpl()->is_wrapped_number() &&
        t.scalar_type() != out_dtype) {
      if (out_dim == 0 || max_nd_category < scalar_type_category(t.scalar_type())) {
        return true;
      }
    }
  }
  return false;
}

bool is_wrapped_cpu_scalar(const at::Tensor& t) {
  return t.defined() && t.device().is_cpu() && t.dim() == 0 &&
      t.unsafeGetTensorImpl()->is_wrapped_number();
}

bool meta_output_has_wrapped_0d_ambiguity(
    const c10::IValue& m_iv, const torch::jit::Stack& stack, size_t stack_base, size_t num_args) {
  auto check_t = [&](const at::Tensor& t) {
    return t.defined() &&
        has_wrapped_0d_dtype_ambiguity(stack, stack_base, num_args, num_args, t.dim(), t.scalar_type());
  };
  if (m_iv.isTensor()) return check_t(m_iv.toTensor());
  if (m_iv.isTensorList()) {
    for (const at::Tensor& t : m_iv.toTensorList()) if (check_t(t)) return true;
  } else if (m_iv.isTuple()) {
    for (const c10::IValue& e : m_iv.toTupleRef().elements()) {
      if (meta_output_has_wrapped_0d_ambiguity(e, stack, stack_base, num_args)) return true;
    }
  }
  return false;
}

enum RewriteFlags : uint8_t {
  kRwAlphaPos = 1 << 0,
  kRwExactOut = 1 << 1,
  kRwScalarFirst = 1 << 2,
  kRwDivPromote = 1 << 3,
  kRwDivMode = 1 << 4,
  kRwAlphaOne = 1 << 5,
};

struct WrappedScalarRule {
  const char *name, *ov_func, *ov_out;
  bool on_arg0;
  const char *target_name, *target_ov_func, *target_ov_out;
  uint8_t flags;
};

constexpr WrappedScalarRule kWrappedScalarRules[] = {
    {"aten::div", "Tensor", "out", false, "aten::div", "Scalar", "Scalar_out", kRwExactOut | kRwDivPromote},
    {"aten::div", "Tensor_mode", "out_mode", false, "aten::div", "Scalar_mode", "Scalar_mode_out", kRwExactOut | kRwDivMode},
    {"aten::mul", "Tensor", "out", false, "aten::mul", "Scalar", "Scalar_out", kRwExactOut},
    {"aten::mul", "Tensor", "out", true, "aten::mul", "Scalar", "Scalar_out", kRwExactOut},
    {"aten::add", "Tensor", "out", false, "aten::add", "Scalar", "Scalar_out", kRwAlphaPos | kRwExactOut},
    {"aten::add", "Tensor", "out", true, "aten::add", "Scalar", "Scalar_out", kRwAlphaPos | kRwExactOut | kRwAlphaOne},
    {"aten::sub", "Tensor", "out", false, "aten::sub", "Scalar", "Scalar_out", kRwAlphaPos | kRwExactOut},
    {"aten::sub", "Tensor", "out", true, "aten::rsub", "Scalar", "Scalar_out", kRwAlphaPos | kRwExactOut},
    {"aten::rsub", "Tensor", "Tensor_out", false, "aten::rsub", "Scalar", "Scalar_out", kRwAlphaPos | kRwExactOut},
    {"aten::pow", "Tensor_Tensor", "Tensor_Tensor_out", false, "aten::pow", "Tensor_Scalar", "Tensor_Scalar_out", 0},
    {"aten::pow", "Tensor_Tensor", "Tensor_Tensor_out", true, "aten::pow", "Scalar", "Scalar_out", kRwScalarFirst},
};

struct WrappedScalarRewrite {
  std::string op_name, out_op_name;
  bool out_requires_exact_dtype = false, scalar_first = false, alpha_is_positional = false;
  size_t tensor_arg_idx = 0;
  c10::ScalarType expected_dtype = c10::ScalarType::Undefined;
  EncodedArg scalar_arg;
};

// Rewrites binary ops carrying a wrapped CPU 0-D scalar tensor
// (is_wrapped_number() == true) to their native ATen *.Scalar / *.Scalar_out
// overload so the worker executes with native wrapped-scalar precision.
bool try_match_wrapped_scalar_rewrite(
    const c10::FunctionSchema& schema, const torch::jit::Stack& stack,
    size_t stack_base, size_t num_args, size_t out_arg_idx, WrappedScalarRewrite& out) {
  const auto& schema_args = schema.arguments();
  if (num_args < 2 || out_arg_idx < 2 ||
      schema_args[0].kwarg_only() || schema_args[1].kwarg_only() ||
      !stack[stack_base].isTensor() || !stack[stack_base + 1].isTensor()) return false;

  const at::Tensor& a0 = stack[stack_base].toTensor();
  const at::Tensor& a1 = stack[stack_base + 1].toTensor();
  const bool w0 = is_wrapped_cpu_scalar(a0);
  if (w0 == is_wrapped_cpu_scalar(a1)) return false;

  const at::Tensor& scalar_t = w0 ? a0 : a1;
  const at::Tensor& tensor_t = w0 ? a1 : a0;
  if (!tensor_t.defined() || !tensor_t.device().is_privateuseone()) return false;

  // Skip integral/bool rewrites when the client default floating dtype differs
  // from the worker's float32 default so explicit out= preserves client dtype.
  const c10::ScalarType default_dt = at::typeMetaToScalarType(at::get_default_dtype());
  if (default_dt != c10::ScalarType::Float && scalar_type_category(tensor_t.scalar_type()) < 2) {
    return false;
  }

  EncodedArg scalar_arg;
  if (!try_encode_scalar(scalar_t.item(), scalar_arg)) return false;

  auto find_op = [](const char* n, const char* o) -> std::optional<std::string> {
    auto h = c10::Dispatcher::singleton().findSchema({n, o});
    return h.has_value() ? std::optional<std::string>(format_op_name(h->schema())) : std::nullopt;
  };
  const std::string& name = schema.name();
  const std::string& ov = schema.overload_name();
  for (const WrappedScalarRule& r : kWrappedScalarRules) {
    if (r.on_arg0 != w0 || name != r.name) continue;
    const bool is_out = (ov == r.ov_out);
    if (!is_out && ov != r.ov_func) continue;
    if ((r.flags & (kRwAlphaPos | kRwDivMode)) != 0 && num_args < 3) return false;
    if ((r.flags & kRwAlphaOne) != 0) {
      const c10::IValue& a = stack[stack_base + 2];
      if (!((a.isInt() && a.toInt() == 1) || (a.isDouble() && a.toDouble() == 1.0))) return false;
    }

    auto func_name = find_op(r.target_name, r.target_ov_func);
    auto out_name = is_out ? find_op(r.target_name, r.target_ov_out) : std::optional<std::string>("");
    if (!func_name.has_value() || !out_name.has_value()) return false;

    const c10::ScalarType rt = at::result_type(tensor_t, scalar_t);
    const c10::ScalarType div_dt = (c10::isFloatingType(rt) || c10::isComplexType(rt)) ? rt : default_dt;
    c10::ScalarType expected_dt = (r.flags & kRwDivPromote) ? div_dt : rt;
    if ((r.flags & kRwDivMode) != 0) {
      const c10::IValue& mode_iv = stack[stack_base + 2];
      if (mode_iv.isNone()) expected_dt = div_dt;
      else if (!mode_iv.isString()) return false;
    }

    out = {std::move(*func_name), std::move(*out_name), (r.flags & kRwExactOut) != 0,
           (r.flags & kRwScalarFirst) != 0, (r.flags & kRwAlphaPos) != 0,
           w0 ? size_t{1} : size_t{0}, expected_dt, std::move(scalar_arg)};
    return true;
  }
  return false;
}

QueuedOp encode_schema_args_to_qop(
    const std::string& op_name, const c10::FunctionSchema& schema,
    const torch::jit::Stack& stack, size_t stack_base, size_t skip_idx,
    std::vector<uint64_t>& temp_handles) {
  QueuedOp qop;
  qop.op_name = op_name;
  const auto& args = schema.arguments();
  for (size_t i = 0; i < args.size(); ++i) {
    if (i == skip_idx) continue;
    EncodedArg enc = encode_ivalue(stack[stack_base + i], args[i].real_type(), temp_handles);
    if (args[i].kwarg_only()) qop.kwargs.emplace_back(args[i].name(), std::move(enc));
    else qop.args.push_back(std::move(enc));
  }
  return qop;
}

QueuedOp build_rewritten_scalar_qop(
    const WrappedScalarRewrite& rw, const std::string& target_op_name,
    const c10::FunctionSchema& schema, const torch::jit::Stack& stack,
    size_t stack_base, size_t num_args, size_t out_arg_idx,
    std::vector<uint64_t>& temp_handles) {
  QueuedOp qop;
  qop.op_name = target_op_name;
  const auto& args = schema.arguments();
  EncodedArg tensor_arg = encode_ivalue(
      stack[stack_base + rw.tensor_arg_idx], args[rw.tensor_arg_idx].real_type(), temp_handles);
  qop.args.push_back(rw.scalar_first ? rw.scalar_arg : tensor_arg);
  qop.args.push_back(rw.scalar_first ? std::move(tensor_arg) : rw.scalar_arg);
  for (size_t i = 2; i < num_args; ++i) {
    if (i == out_arg_idx) continue;
    EncodedArg enc = encode_ivalue(stack[stack_base + i], args[i].real_type(), temp_handles);
    if ((i == 2 && rw.alpha_is_positional) || !args[i].kwarg_only()) qop.args.push_back(std::move(enc));
    else qop.kwargs.emplace_back(args[i].name(), std::move(enc));
  }
  return qop;
}

bool is_lazy_out_fusion_eligible(
    const at::Tensor& out_tensor,
    const InferredTensorMeta& inferred) {
  if (!out_tensor.defined() || !out_tensor.device().is_privateuseone() ||
      !out_tensor.has_storage() || out_tensor.layout() != c10::Layout::Strided) {
    return false;
  }
  if (out_tensor.storage_offset() != 0 ||
      out_tensor.storage().use_count() != 1 ||
      out_tensor.nbytes() != out_tensor.storage().nbytes()) {
    return false;
  }
  if (out_tensor.scalar_type() != inferred.dtype ||
      out_tensor.sizes() != at::IntArrayRef(inferred.sizes) ||
      out_tensor.strides() != at::IntArrayRef(inferred.strides)) {
    return false;
  }
  auto* ctx = get_handle_ctx(out_tensor);
  std::lock_guard<std::mutex> lock(ctx->mu);
  return ctx->handle == 0;
}

// Probes Meta kernels for write-annotated arguments whose shape, strides, or
// storage offset can change (out= resizes and positional metadata mutators),
// syncing client TensorImpl metadata before materializing handles.
void probe_mutated_shapes(
    const c10::OperatorHandle& op,
    const OpDispatchInfo& info,
    const torch::jit::Stack& stack,
    size_t stack_base) {
  const auto& schema = op.schema();
  const auto& schema_args = schema.arguments();
  const size_t num_args = schema_args.size();

  std::vector<size_t> probe_indices;
  for (size_t i = 0; i < num_args; ++i) {
    const auto* alias = schema_args[i].alias_info();
    if (alias == nullptr || !alias->isWrite()) continue;
    const c10::IValue& iv = stack[stack_base + i];
    if (!iv.isTensor()) continue;
    const at::Tensor& t = iv.toTensor();
    if (!t.defined() || !t.device().is_privateuseone()) continue;
    if (schema_args[i].kwarg_only()) {
      if (!is_same_shape_pointwise_out(info, stack, stack_base, schema_args, t)) {
        probe_indices.push_back(i);
      }
    } else if (info.is_positional_metadata_mutator) {
      probe_indices.push_back(i);
    }
  }
  if (probe_indices.empty()) return;

  torch::jit::Stack probe_stack;
  probe_stack.reserve(num_args);
  for (size_t i = 0; i < num_args; ++i) {
    c10::IValue converted;
    if (!to_meta_ivalue(stack[stack_base + i], converted)) return;
    const auto* alias = schema_args[i].alias_info();
    if (schema_args[i].kwarg_only() && alias != nullptr && alias->isWrite() &&
        converted.isTensor() && converted.toTensor().defined()) {
      // Probe with a 0-element Meta out tensor so Meta always computes the exact
      // output shape without emitting Resize.cpp deprecation warnings.
      converted = c10::IValue(at::Tensor(at::detail::empty_meta({0}, converted.toTensor().scalar_type())));
    }
    probe_stack.push_back(std::move(converted));
  }
  std::vector<c10::IValue> probe_args_copy = probe_stack;
  try {
    c10::AutoGradMode no_grad(false);
    at::AutoDispatchBelowADInplaceOrView ad_guard;
    op.callBoxed(&probe_stack);
    for (size_t idx : probe_indices) {
      if (stack[stack_base + idx].isTensor() && probe_args_copy[idx].isTensor()) {
        if (schema_args[idx].kwarg_only()) {
          const at::Tensor& meta_out = probe_args_copy[idx].toTensor();
          resize_out_tensor_metadata_if_needed(
              stack[stack_base + idx].toTensor(), meta_out.sizes(), meta_out.strides());
        } else {
          sync_mutated_tensor_metadata(
              stack[stack_base + idx].toTensor(), probe_args_copy[idx].toTensor());
        }
      }
    }
  } catch (const std::exception&) {
  }
}

bool is_lazy_handle(const at::Tensor& t) {
  auto* ctx = get_handle_ctx(t);
  std::lock_guard<std::mutex> lock(ctx->mu);
  return ctx->handle == 0;
}

// Fast-paths aten.arange.start_out for integral start/end/step, resizing out
// metadata in pure C++ and fusing lazy empty_strided + arange.start_out into
// a single aten.arange.start_step op when eligible.
bool try_dispatch_arange_start_out(
    const c10::OperatorHandle& op,
    const OpDispatchInfo& info,
    torch::jit::Stack* stack,
    size_t stack_base,
    uint64_t epoch) {
  const auto& schema_args = op.schema().arguments();
  if (schema_args.size() != 4 || info.out_arg_idx != 3) return false;
  const c10::IValue& start_iv = (*stack)[stack_base + 0];
  const c10::IValue& end_iv = (*stack)[stack_base + 1];
  const c10::IValue& step_iv = (*stack)[stack_base + 2];
  const at::Tensor& out_tensor = (*stack)[stack_base + info.out_arg_idx].toTensor();
  if (!start_iv.isInt() || !end_iv.isInt() || !step_iv.isInt()) return false;
  const int64_t start = start_iv.toInt();
  const int64_t end = end_iv.toInt();
  const int64_t step = step_iv.toInt();
  const c10::ScalarType out_dt = out_tensor.scalar_type();
  if (step == 0 || (!is_fast_float_dtype(out_dt) && !is_fast_int_dtype(out_dt))) return false;

  const __int128 diff = static_cast<__int128>(end) - static_cast<__int128>(start);
  if ((step > 0 && diff < 0) || (step < 0 && diff > 0)) return false;
  const __int128 abs_diff = diff < 0 ? -diff : diff;
  const __int128 abs_step = step < 0 ? -static_cast<__int128>(step) : static_cast<__int128>(step);
  const __int128 len128 = abs_diff == 0 ? 0 : ((abs_diff - 1) / abs_step) + 1;
  if (len128 > std::numeric_limits<int64_t>::max()) return false;
  const int64_t len = static_cast<int64_t>(len128);

  const std::vector<int64_t> target_sizes = {len};
  const std::vector<int64_t> target_strides = {1};
  resize_out_tensor_metadata_if_needed(out_tensor, target_sizes, target_strides);
  InferredTensorMeta inferred{target_sizes, target_strides, out_dt};

  bool fused = false;
  if (is_lazy_out_fusion_eligible(out_tensor, inferred)) {
    QueuedOp fused_op{
        "aten.arange.start_step",
        {EncodedArg::of_int(start), EncodedArg::of_int(end), EncodedArg::of_int(step)},
        {{"dtype", EncodedArg::of_str(EncodedArg::Kind::Dtype, scalar_type_to_name(out_dt))},
         {"device", EncodedArg::of_str(EncodedArg::Kind::Device, "")}},
        {},
        {},
    };
    fused = try_fuse_lazy_target_op(out_tensor, fused_op, epoch);
  }
  if (!fused) {
    uint64_t out_h = materialize_if_lazy(out_tensor);
    uint64_t discard_h = alloc_client_handle();
    enqueue_op_and_maybe_flush(QueuedOp{
        info.op_name,
        {EncodedArg::of_int(start), EncodedArg::of_int(end), EncodedArg::of_int(step)},
        {{schema_args[info.out_arg_idx].name(), EncodedArg::of_handle(out_h)}},
        {},
        {discard_h},
    });
    enqueue_free_handle(epoch, discard_h);
  }
  at::Tensor ret = out_tensor;
  torch::jit::drop(*stack, 4);
  stack->push_back(std::move(ret));
  auto& st = state();
  st.stats.out_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
  st.stats.cpp_shape_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// Enqueues an unfused wrapped-scalar *.out rewrite, using a temporary functional
// result + resize_/copy_ when PyTorch's *.Scalar_out enforces exact out dtype
// and out_tensor has a different compatible dtype.
bool try_enqueue_unfused_wrapped_scalar_out(
    const WrappedScalarRewrite& rw,
    const c10::FunctionSchema& schema,
    const torch::jit::Stack& stack,
    size_t stack_base,
    size_t num_args,
    size_t out_arg_idx,
    const at::Tensor& out_tensor,
    at::IntArrayRef orig_out_sizes,
    std::vector<uint64_t>& temp_handles) {
  auto enqueue_discard = [&](QueuedOp qop) {
    uint64_t h = alloc_client_handle();
    qop.output_handles.push_back(h);
    temp_handles.push_back(h);
    enqueue_op_and_maybe_flush(std::move(qop));
  };
  const bool out_dtype_ok = !rw.out_requires_exact_dtype ||
      out_tensor.scalar_type() == rw.expected_dtype;
  if (out_dtype_ok && !rw.out_op_name.empty()) {
    QueuedOp qop = build_rewritten_scalar_qop(
        rw, rw.out_op_name, schema, stack, stack_base, num_args, out_arg_idx, temp_handles);
    uint64_t out_h = materialize_if_lazy(out_tensor);
    qop.kwargs.emplace_back(schema.arguments()[out_arg_idx].name(), EncodedArg::of_handle(out_h));
    enqueue_discard(std::move(qop));
    return true;
  }
  if (!rw.out_requires_exact_dtype || rw.expected_dtype == c10::ScalarType::Undefined ||
      !c10::canCast(rw.expected_dtype, out_tensor.scalar_type())) {
    return false;
  }

  QueuedOp qop = build_rewritten_scalar_qop(
      rw, rw.op_name, schema, stack, stack_base, num_args, out_arg_idx, temp_handles);
  uint64_t tmp_h = alloc_client_handle();
  qop.output_handles.push_back(tmp_h);
  temp_handles.push_back(tmp_h);
  enqueue_op_and_maybe_flush(std::move(qop));

  uint64_t out_h = materialize_if_lazy(out_tensor);
  if (out_tensor.sizes() != orig_out_sizes) {
    enqueue_discard({"aten.resize_.default", {EncodedArg::of_handle(out_h), encode_int_seq(out_tensor.sizes())}, {}, {}, {}});
  }
  enqueue_discard({"aten.copy_.default", {EncodedArg::of_handle(out_h), EncodedArg::of_handle(tmp_h)}, {}, {}, {}});
  return true;
}

// Handles single kwarg-only *.out ops: infers output metadata in pure C++ when
// possible, resizes out_tensor metadata if needed, and peephole-fuses lazy
// empty_strided + *.out into a single functional op when sound. Returns true if
// this call has already dispatched and updated stack.
bool try_dispatch_single_kwarg_out(
    const c10::OperatorHandle& op,
    const OpDispatchInfo& info,
    torch::jit::Stack* stack,
    size_t stack_base,
    uint64_t epoch) {
  if (info.is_arange_start_out &&
      try_dispatch_arange_start_out(op, info, stack, stack_base, epoch)) {
    return true;
  }

  auto& st = state();
  const auto& schema = op.schema();
  const auto& schema_args = schema.arguments();
  const size_t num_args = schema_args.size();
  const at::Tensor& out_tensor = (*stack)[stack_base + info.out_arg_idx].toTensor();
  std::vector<int64_t> orig_out_sizes(out_tensor.sizes().begin(), out_tensor.sizes().end());

  InferredTensorMeta inferred;
  bool has_inferred = false;
  bool used_cpp_shape_fast_path = false;

  if (info.functional_op.has_value() &&
      try_infer_common_op_meta(info.fast_shape_kind, *stack, stack_base, info.out_arg_idx, inferred)) {
    has_inferred = true;
    used_cpp_shape_fast_path = true;
    resize_out_tensor_metadata_if_needed(out_tensor, inferred.sizes, inferred.strides);
  } else if (is_lazy_handle(out_tensor) ||
             !is_same_shape_pointwise_out(info, *stack, stack_base, schema_args, out_tensor)) {
    if (info.functional_op.has_value() &&
        probe_functional_meta(*info.functional_op, *stack, stack_base, num_args, info.out_arg_idx, inferred)) {
      has_inferred = true;
      resize_out_tensor_metadata_if_needed(out_tensor, inferred.sizes, inferred.strides);
    } else {
      probe_mutated_shapes(op, info, *stack, stack_base);
    }
  }

  WrappedScalarRewrite scalar_rw;
  const bool has_scalar_rewrite = try_match_wrapped_scalar_rewrite(
      schema, *stack, stack_base, num_args, info.out_arg_idx, scalar_rw);
  const bool can_fuse = info.functional_op.has_value() && has_inferred &&
      (has_scalar_rewrite ||
       !has_wrapped_0d_dtype_ambiguity(
           *stack, stack_base, num_args, info.out_arg_idx, out_tensor.dim(), out_tensor.scalar_type())) &&
      is_lazy_out_fusion_eligible(out_tensor, inferred);

  auto finish = [&](std::vector<uint64_t>& handles) {
    for (uint64_t h : handles) enqueue_free_handle(epoch, h);
    at::Tensor ret = out_tensor;
    torch::jit::drop(*stack, num_args);
    stack->push_back(std::move(ret));
    st.stats.out_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
    if (used_cpp_shape_fast_path) {
      st.stats.cpp_shape_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
  };

  std::vector<uint64_t> temp_handles;
  if (!can_fuse) {
    if (has_scalar_rewrite &&
        try_enqueue_unfused_wrapped_scalar_out(
            scalar_rw, schema, *stack, stack_base, num_args, info.out_arg_idx,
            out_tensor, orig_out_sizes, temp_handles)) {
      return finish(temp_handles);
    }
    if (used_cpp_shape_fast_path) {
      st.stats.cpp_shape_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return false;
  }

  QueuedOp qop = has_scalar_rewrite
      ? build_rewritten_scalar_qop(
            scalar_rw, scalar_rw.op_name, schema, *stack, stack_base, num_args, info.out_arg_idx, temp_handles)
      : encode_schema_args_to_qop(
            info.functional_op_name, schema, *stack, stack_base, info.out_arg_idx, temp_handles);

  // Re-verify out_ctx->handle == 0 under ctx->mu after encoding all inputs;
  // if out_tensor also appeared as an input, encoding it materialized handle.
  auto* out_ctx = get_handle_ctx(out_tensor);
  bool fused = false;
  bool should_flush = false;
  uint64_t existing_h = 0;
  {
    std::lock_guard<std::mutex> lock(out_ctx->mu);
    if (out_ctx->handle == 0) {
      uint64_t out_h = alloc_client_handle();
      out_ctx->handle = out_h;
      out_ctx->session_epoch = epoch;
      out_ctx->lazy_sizes.clear();
      out_ctx->lazy_strides.clear();
      qop.output_handles.push_back(out_h);
      should_flush = enqueue_op_only(std::move(qop), epoch);
      fused = true;
    } else {
      TORCH_CHECK(out_ctx->session_epoch == epoch, "vxpu tensor belongs to a closed or different session");
      existing_h = out_ctx->handle;
    }
  }

  if (fused) {
    if (should_flush) flush_pending_ops();
    st.stats.fused_out_calls.fetch_add(1, std::memory_order_relaxed);
  } else {
    qop.op_name = has_scalar_rewrite ? scalar_rw.out_op_name : info.op_name;
    qop.kwargs.emplace_back(schema_args[info.out_arg_idx].name(), EncodedArg::of_handle(existing_h));
    uint64_t discard_h = alloc_client_handle();
    qop.output_handles.push_back(discard_h);
    temp_handles.push_back(discard_h);
    enqueue_op_and_maybe_flush(std::move(qop));
  }
  return finish(temp_handles);
}

void vxpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  auto& st = state();
  st.stats.fallback_calls.fetch_add(1, std::memory_order_relaxed);
  const c10::FunctionSchema& schema = op.schema();
  const auto& schema_args = schema.arguments();
  const size_t num_args = schema_args.size();
  TORCH_CHECK(stack->size() >= num_args, "stack underflow in vxpu_fallback");
  const size_t stack_base = stack->size() - num_args;

  const OpDispatchInfo& info = get_op_dispatch_info(op);
  uint64_t epoch = st.session_epoch.load(std::memory_order_acquire);
  TORCH_CHECK(epoch != 0, "torch_vxpu has no active session while executing ", info.op_name);

  if (info.is_single_kwarg_out && (*stack)[stack_base + info.out_arg_idx].isTensor()) {
    const at::Tensor& out_tensor = (*stack)[stack_base + info.out_arg_idx].toTensor();
    if (out_tensor.defined() && out_tensor.device().is_privateuseone()) {
      if (try_dispatch_single_kwarg_out(op, info, stack, stack_base, epoch)) return;
    } else {
      probe_mutated_shapes(op, info, *stack, stack_base);
    }
  } else {
    probe_mutated_shapes(op, info, *stack, stack_base);
  }

  WrappedScalarRewrite scalar_rw;
  const bool has_scalar_rewrite = !info.is_single_kwarg_out &&
      try_match_wrapped_scalar_rewrite(schema, *stack, stack_base, num_args, num_args, scalar_rw);

  std::vector<uint64_t> temp_handles;
  QueuedOp qop = has_scalar_rewrite
      ? build_rewritten_scalar_qop(
            scalar_rw, scalar_rw.op_name, schema, *stack, stack_base, num_args, num_args, temp_handles)
      : encode_schema_args_to_qop(info.op_name, schema, *stack, stack_base, num_args, temp_handles);

  // Fast path 1b: mutating / unfused out-variant ops returning aliased write inputs.
  std::vector<c10::IValue> aliased_returns;
  size_t num_discards = 0;
  if (match_mutating_returns(schema, *stack, stack_base, aliased_returns, num_discards)) {
    for (size_t i = 0; i < num_discards; ++i) {
      uint64_t discard_h = alloc_client_handle();
      qop.output_handles.push_back(discard_h);
      temp_handles.push_back(discard_h);
    }
    enqueue_op_and_maybe_flush(std::move(qop));
    for (uint64_t h : temp_handles) enqueue_free_handle(epoch, h);
    torch::jit::drop(*stack, num_args);
    for (auto& ret : aliased_returns) stack->push_back(std::move(ret));
    st.stats.out_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  // Fast path 2a: pure-C++ shape/dtype inference for common functional ops
  // (avoids Python Meta registrations in torch/_meta_registrations.py).
  if (info.fast_shape_kind != FastShapeKind::None) {
    InferredTensorMeta inferred;
    if (try_infer_common_op_meta(info.fast_shape_kind, *stack, stack_base, num_args, inferred) &&
        (has_scalar_rewrite ||
         !has_wrapped_0d_dtype_ambiguity(
             *stack, stack_base, num_args, num_args, static_cast<int64_t>(inferred.sizes.size()), inferred.dtype))) {
      uint64_t out_h = alloc_client_handle();
      at::Tensor out_t = make_vxpu_tensor(out_h, inferred.sizes, inferred.strides, 0, inferred.dtype);
      qop.output_handles.push_back(out_h);
      enqueue_op_and_maybe_flush(std::move(qop));
      for (uint64_t h : temp_handles) enqueue_free_handle(epoch, h);
      torch::jit::drop(*stack, num_args);
      stack->push_back(std::move(out_t));
      st.stats.cpp_shape_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }

  // Fast path 2b: infer output metadata using Meta tensors in C++.
  torch::jit::Stack meta_stack;
  meta_stack.reserve(num_args);
  bool can_run_meta = true;
  for (size_t i = 0; i < num_args; ++i) {
    c10::IValue converted;
    if (!to_meta_ivalue((*stack)[stack_base + i], converted)) {
      can_run_meta = false;
      break;
    }
    meta_stack.push_back(std::move(converted));
  }
  if (can_run_meta) {
    bool meta_ok = true;
    try {
      c10::AutoGradMode no_grad(false);
      at::AutoDispatchBelowADInplaceOrView ad_guard;
      op.callBoxed(&meta_stack);
    } catch (const std::exception&) {
      meta_ok = false;
    }
    if (meta_ok && meta_stack.size() == schema.returns().size()) {
      std::vector<c10::IValue> wrapped_returns;
      std::vector<uint64_t> out_handles;
      bool wrap_ok = true;
      for (const c10::IValue& m_iv : meta_stack) {
        if (!has_scalar_rewrite &&
            meta_output_has_wrapped_0d_ambiguity(m_iv, *stack, stack_base, num_args)) {
          wrap_ok = false;
          break;
        }
        c10::IValue w;
        if (!wrap_meta_output(m_iv, w, out_handles)) {
          wrap_ok = false;
          break;
        }
        wrapped_returns.push_back(std::move(w));
      }
      if (wrap_ok) {
        qop.output_handles = std::move(out_handles);
        enqueue_op_and_maybe_flush(std::move(qop));
        for (uint64_t h : temp_handles) enqueue_free_handle(epoch, h);
        torch::jit::drop(*stack, num_args);
        for (auto& ret : wrapped_returns) stack->push_back(std::move(ret));
        st.stats.meta_fast_path_calls.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
  }

  // Slow path: flush queued ops and execute synchronously via RunOp RPC.
  flush_pending_ops();
  st.stats.sync_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  c10::IValue sync_ret;
  {
    py::gil_scoped_acquire gil;
    py::object sync_op_cb;
    {
      std::lock_guard<std::mutex> lock(st.cb_mu);
      sync_op_cb = st.run_op_sync_cb;
    }
    TORCH_CHECK(!sync_op_cb.is_none(), "torch_vxpu run_op_sync callback is not set");
    py::list py_args, py_kwargs;
    for (const auto& a : qop.args) py_args.append(encoded_arg_to_py(a));
    for (const auto& [k, v] : qop.kwargs) py_kwargs.append(py::make_tuple(py::str(k), encoded_arg_to_py(v)));
    sync_ret = decode_py_sync_result(sync_op_cb(py::str(qop.op_name), py_args, py_kwargs));
  }
  for (uint64_t h : temp_handles) enqueue_free_handle(epoch, h);
  torch::jit::drop(*stack, num_args);
  if (schema.returns().size() == 1) {
    stack->push_back(std::move(sync_ret));
  } else if (schema.returns().size() > 1) {
    TORCH_CHECK(sync_ret.isTuple() && sync_ret.toTupleRef().elements().size() == schema.returns().size(),
                "sync RunOp return arity mismatch for ", info.op_name);
    for (const auto& elem : sync_ret.toTupleRef().elements()) stack->push_back(elem);
  }
}

// ---------------------------------------------------------------------------
// Static registrations and Python bindings
// ---------------------------------------------------------------------------

C10_REGISTER_GUARD_IMPL(PrivateUse1, VxpuGuardImpl);

struct VxpuBackendInit {
  VxpuBackendInit() {
    if (!c10::is_privateuse1_backend_registered()) c10::register_privateuse1_backend("vxpu");
    c10::SetAllocator(c10::DeviceType::PrivateUse1, &vxpu_allocator());
    if (!at::isPrivateUse1HooksRegistered()) at::RegisterPrivateUse1HooksInterface(new VxpuHooksInterface());
  }
};
static VxpuBackendInit g_vxpu_backend_init;

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", &vxpu_empty_memory_format);
  m.impl("empty_strided", &vxpu_empty_strided);
  m.impl("_copy_from", &vxpu_copy_from);
  m.impl("_copy_from_and_resize", &vxpu_copy_from_and_resize);
  m.impl("resize_", &vxpu_resize_);
  m.impl("as_strided", &vxpu_as_strided);
  m.impl("as_strided_", &vxpu_as_strided_);
  m.impl("view", &vxpu_view);
  m.impl("_reshape_alias", &vxpu_reshape_alias);
  m.impl("_unsafe_view", &vxpu_unsafe_view);
  m.impl("fill_.Scalar", &vxpu_fill_scalar);
  m.impl("zero_", &vxpu_zero_);
  m.impl("_local_scalar_dense", &vxpu_local_scalar_dense);
  // Route convolution ops directly to vxpu_fallback before CompositeExplicitAutograd
  // delegates them to the unimplemented *_overrideable stubs.
  m.impl("convolution", torch::CppFunction::makeFromBoxedFunction<&vxpu_fallback>());
  m.impl("convolution_backward", torch::CppFunction::makeFromBoxedFunction<&vxpu_fallback>());
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&vxpu_fallback>());
}

#define VXPU_AUTOCAST_LOWER_PRECISION(...) \
  KERNEL_PRIVATEUSEONE(__VA_ARGS__, lower_precision_fp)
#define VXPU_AUTOCAST_FP32(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32)
#define VXPU_AUTOCAST_FP32_SET_OPT_DTYPE(...) \
  KERNEL_PRIVATEUSEONE(__VA_ARGS__, fp32_set_opt_dtype)
#define VXPU_AUTOCAST_PROMOTE(...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, promote)

TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
  using at::IntArrayRef;
  using at::Scalar;
  using at::ScalarType;
  using at::Tensor;
  AT_FORALL_LOWER_PRECISION_FP(VXPU_AUTOCAST_LOWER_PRECISION)
  AT_FORALL_FP32(VXPU_AUTOCAST_FP32)
  AT_FORALL_FP32_SET_OPT_DTYPE(VXPU_AUTOCAST_FP32_SET_OPT_DTYPE)
  AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE(
      KERNEL_DIFFERENT_REDISPATCH_SIGNATURE_PRIVATEUSEONE)
  AT_FORALL_PROMOTE(VXPU_AUTOCAST_PROMOTE)
}

#undef VXPU_AUTOCAST_LOWER_PRECISION
#undef VXPU_AUTOCAST_FP32
#undef VXPU_AUTOCAST_FP32_SET_OPT_DTYPE
#undef VXPU_AUTOCAST_PROMOTE

void set_callbacks(
    py::object put_tensor,
    py::object get_tensor,
    py::object flush_ops,
    py::object run_op_sync,
    py::object free_tensors,
    py::object sync_fn,
    uint64_t next_handle,
    py::object flush_stream_frames,
    size_t max_stream_interned_ops,
    py::object get_tensor_async,
    py::object record_event,
    py::object query_event,
    py::object sync_event) {
  auto& st = state();
  const bool use_stream_wire = !flush_stream_frames.is_none();
  const bool has_async_get = !get_tensor_async.is_none();
  {
    OptionalGilRelease release_gil;
    std::lock_guard<std::mutex> flush_lock(st.stream_flush_mu);
    st.stream_interned_ops.clear();
    st.stream_max_interned_ops = max_stream_interned_ops;
    st.use_stream_wire = use_stream_wire;
    st.has_async_get.store(has_async_get, std::memory_order_release);
    { std::lock_guard<std::mutex> lock(st.queue_mu); st.pending_ops.clear(); }
    { std::lock_guard<std::mutex> lock(st.frees_mu); st.pending_frees.clear(); }
    {
      py::gil_scoped_acquire gil;
      std::lock_guard<std::mutex> lock(st.cb_mu);
      st.put_tensor_cb = std::move(put_tensor);
      st.get_tensor_cb = std::move(get_tensor);
      st.get_tensor_async_cb = std::move(get_tensor_async);
      st.flush_ops_cb = std::move(flush_ops);
      st.flush_stream_frames_cb = std::move(flush_stream_frames);
      st.run_op_sync_cb = std::move(run_op_sync);
      st.free_tensors_cb = std::move(free_tensors);
      st.sync_cb = std::move(sync_fn);
      st.record_event_cb = std::move(record_event);
      st.query_event_cb = std::move(query_event);
      st.sync_event_cb = std::move(sync_event);
    }
    st.next_client_handle.store(std::max(next_handle, kClientHandleStart), std::memory_order_relaxed);
    uint64_t new_epoch = st.next_session_epoch.fetch_add(1, std::memory_order_relaxed);
    if (new_epoch == 0) {
      new_epoch = st.next_session_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    st.session_epoch.store(new_epoch, std::memory_order_release);
  }
}

py::list clear_callbacks() {
  auto& st = state();
  uint64_t prev_epoch = st.session_epoch.exchange(0, std::memory_order_acq_rel);
  st.has_async_get.store(false, std::memory_order_release);
  std::vector<QueuedOp> ops;
  std::vector<std::pair<uint64_t, uint64_t>> frees;
  {
    OptionalGilRelease release_gil;
    std::lock_guard<std::mutex> flush_lock(st.stream_flush_mu);
    st.stream_interned_ops.clear();
    st.stream_max_interned_ops = kDefaultMaxStreamInternedOps;
    st.use_stream_wire = false;
    { std::lock_guard<std::mutex> lock(st.queue_mu); ops.swap(st.pending_ops); }
    { std::lock_guard<std::mutex> lock(st.frees_mu); frees.swap(st.pending_frees); }
    {
      py::gil_scoped_acquire gil;
      std::lock_guard<std::mutex> lock(st.cb_mu);
      st.put_tensor_cb = py::none();
      st.get_tensor_cb = py::none();
      st.get_tensor_async_cb = py::none();
      st.flush_ops_cb = py::none();
      st.flush_stream_frames_cb = py::none();
      st.run_op_sync_cb = py::none();
      st.free_tensors_cb = py::none();
      st.sync_cb = py::none();
      st.record_event_cb = py::none();
      st.query_event_cb = py::none();
      st.sync_event_cb = py::none();
    }
  }
  py::list abandoned;
  for (const auto& op : ops) {
    for (uint64_t h : op.free_handles) {
      if (h != 0) abandoned.append(py::int_(h));
    }
  }
  for (const auto& [epoch, h] : frees) {
    if (epoch == prev_epoch && h != 0) abandoned.append(py::int_(h));
  }
  return abandoned;
}

EncodedArg py_to_encoded_arg(const py::object& obj) {
  py::tuple tup = py::cast<py::tuple>(obj);
  const int tag = py::cast<int>(tup[0]);
  switch (static_cast<EncodedArg::Kind>(tag)) {
    case EncodedArg::Kind::None: return EncodedArg::none();
    case EncodedArg::Kind::Bool: return EncodedArg::of_bool(py::cast<bool>(tup[1]));
    case EncodedArg::Kind::Int: return EncodedArg::of_int(py::cast<int64_t>(tup[1]));
    case EncodedArg::Kind::Double: return EncodedArg::of_double(py::cast<double>(tup[1]));
    case EncodedArg::Kind::String:
    case EncodedArg::Kind::Dtype:
    case EncodedArg::Kind::Device:
    case EncodedArg::Kind::MemoryFormat:
    case EncodedArg::Kind::Layout:
      return EncodedArg::of_str(static_cast<EncodedArg::Kind>(tag), py::cast<std::string>(tup[1]));
    case EncodedArg::Kind::TensorHandle:
      return EncodedArg::of_handle(py::cast<uint64_t>(tup[1]));
    case EncodedArg::Kind::Seq: {
      const bool is_tuple = py::cast<bool>(tup[1]);
      py::sequence raw_items = py::cast<py::sequence>(tup[2]);
      std::vector<EncodedArg> items;
      items.reserve(raw_items.size());
      for (const auto& item : raw_items) {
        items.push_back(py_to_encoded_arg(py::reinterpret_borrow<py::object>(item)));
      }
      return EncodedArg::of_seq(is_tuple, std::move(items));
    }
  }
  TORCH_CHECK(false, "unknown EncodedArg tag: ", tag);
}

py::list encode_stream_frames_for_test(
    const py::list& py_ops,
    const std::vector<uint32_t>& op_ids,
    const std::vector<uint64_t>& batch_frees,
    const std::vector<std::pair<uint32_t, std::string>>& interns) {
  std::vector<QueuedOp> ops;
  ops.reserve(py_ops.size());
  for (const auto& item : py_ops) {
    py::tuple t = py::cast<py::tuple>(item);
    QueuedOp op;
    op.op_name = py::cast<std::string>(t[0]);
    for (const auto& a : py::cast<py::sequence>(t[1])) {
      op.args.push_back(py_to_encoded_arg(py::reinterpret_borrow<py::object>(a)));
    }
    for (const auto& kv : py::cast<py::sequence>(t[2])) {
      py::tuple pair = py::cast<py::tuple>(kv);
      op.kwargs.emplace_back(
          py::cast<std::string>(pair[0]),
          py_to_encoded_arg(py::reinterpret_borrow<py::object>(pair[1])));
    }
    op.free_handles = py::cast<std::vector<uint64_t>>(t[3]);
    op.output_handles = py::cast<std::vector<uint64_t>>(t[4]);
    ops.push_back(std::move(op));
  }
  py::list out;
  for (const auto& [op_id, op_name] : interns) {
    out.append(py::bytes(encode_stream_intern_op_frame(op_id, op_name)));
  }
  out.append(py::bytes(encode_stream_run_ops_batch_frame(ops, op_ids, batch_frees)));
  return out;
}

py::dict py_stats() {
  auto& st = state();
  py::dict d;
  d["queued_ops"] = st.stats.queued_ops.load(std::memory_order_relaxed);
  d["flushes"] = st.stats.flushes.load(std::memory_order_relaxed);
  d["fallback_calls"] = st.stats.fallback_calls.load(std::memory_order_relaxed);
  d["out_fast_path_calls"] = st.stats.out_fast_path_calls.load(std::memory_order_relaxed);
  d["fused_out_calls"] = st.stats.fused_out_calls.load(std::memory_order_relaxed);
  d["cpp_shape_fast_path_calls"] = st.stats.cpp_shape_fast_path_calls.load(std::memory_order_relaxed);
  d["meta_fast_path_calls"] = st.stats.meta_fast_path_calls.load(std::memory_order_relaxed);
  d["sync_fallback_calls"] = st.stats.sync_fallback_calls.load(std::memory_order_relaxed);
  d["put_calls"] = st.stats.put_calls.load(std::memory_order_relaxed);
  d["get_calls"] = st.stats.get_calls.load(std::memory_order_relaxed);
  d["live_contexts"] = st.live_contexts.load(std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(st.queue_mu);
  d["pending_ops"] = st.pending_ops.size();
  return d;
}

}  // namespace
}  // namespace vxpu_ext

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Minimal C++ PrivateUse1 backend extension for vxpu";
  // Construct RuntimeState while holding the GIL so subsequent no-GIL calls
  // (such as torch.Event or torch.empty before connect()) never run py::none()
  // initializers without the GIL.
  (void)vxpu_ext::state();
  m.def(
      "set_callbacks",
      &vxpu_ext::set_callbacks,
      py::arg("put_tensor"),
      py::arg("get_tensor"),
      py::arg("flush_ops"),
      py::arg("run_op_sync"),
      py::arg("free_tensors"),
      py::arg("sync_fn"),
      py::arg("next_handle"),
      py::arg("flush_stream_frames") = py::none(),
      py::arg("max_stream_interned_ops") = vxpu_ext::kDefaultMaxStreamInternedOps,
      py::arg("get_tensor_async") = py::none(),
      py::arg("record_event") = py::none(),
      py::arg("query_event") = py::none(),
      py::arg("sync_event") = py::none());
  m.def("clear_callbacks", &vxpu_ext::clear_callbacks);
  m.def("flush", &vxpu_ext::flush_pending_ops);
  m.def("empty_cache", []() { vxpu_ext::vxpu_allocator().emptyCache(); });
  m.def("sync", &vxpu_ext::sync_remote);
  m.def("get_handle", &vxpu_ext::materialize_if_lazy);
  m.def("wrap_handle", [](uint64_t h, std::vector<int64_t> sz, std::vector<int64_t> st, int dt) {
    return vxpu_ext::make_vxpu_tensor(h, sz, st, 0, vxpu_ext::checked_scalar_type(dt));
  });
  m.def("stats", &vxpu_ext::py_stats);
  m.def("reset_stats", []() { vxpu_ext::state().stats.reset(); });
  m.def("set_batch_limit", [](size_t limit) {
    TORCH_CHECK(limit > 0, "batch_limit must be positive");
    vxpu_ext::state().batch_limit.store(limit, std::memory_order_relaxed);
  });
  m.def("set_stream_max_interned_ops", [](size_t limit) {
    vxpu_ext::OptionalGilRelease release_gil;
    std::lock_guard<std::mutex> flush_lock(vxpu_ext::state().stream_flush_mu);
    vxpu_ext::state().stream_max_interned_ops = limit;
  });
  m.def("stream_interned_op_count", []() {
    vxpu_ext::OptionalGilRelease release_gil;
    std::lock_guard<std::mutex> flush_lock(vxpu_ext::state().stream_flush_mu);
    return vxpu_ext::state().stream_interned_ops.size();
  });
  m.def("encode_stream_frames_for_test", &vxpu_ext::encode_stream_frames_for_test);
  m.def("next_client_handle", []() {
    return vxpu_ext::state().next_client_handle.load(std::memory_order_relaxed);
  });
}
