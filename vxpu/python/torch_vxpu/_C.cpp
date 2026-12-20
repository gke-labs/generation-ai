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
// handle-backed c10::Allocator, a minimal DeviceGuardImplInterface and
// PrivateUse1HooksInterface, minimal ATen kernels (empty, empty_strided,
// _copy_from, resize_, as_strided, _local_scalar_dense), and a boxed catch-all
// fallback that batches ops in C++ and flushes them via Python RPC callbacks.

#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/Allocator.h>
#include <c10/core/DeviceType.h>
#include <c10/core/GeneratorImpl.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/ScalarType.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <atomic>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vxpu_ext {
namespace {

constexpr uint64_t kClientHandleStart = uint64_t{1} << 63;
constexpr size_t kDefaultOpBatchLimit = 256;

struct HandleContext {
  std::mutex mu;
  uint64_t handle = 0;
  uint64_t session_epoch = 0;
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
  std::atomic<uint64_t> meta_fast_path_calls{0};
  std::atomic<uint64_t> sync_fallback_calls{0};
  std::atomic<uint64_t> put_calls{0};
  std::atomic<uint64_t> get_calls{0};

  void reset() {
    queued_ops.store(0, std::memory_order_relaxed);
    flushes.store(0, std::memory_order_relaxed);
    fallback_calls.store(0, std::memory_order_relaxed);
    out_fast_path_calls.store(0, std::memory_order_relaxed);
    meta_fast_path_calls.store(0, std::memory_order_relaxed);
    sync_fallback_calls.store(0, std::memory_order_relaxed);
    put_calls.store(0, std::memory_order_relaxed);
    get_calls.store(0, std::memory_order_relaxed);
  }
};

struct RuntimeState {
  std::mutex queue_mu;
  std::mutex frees_mu;
  // Lock order: always acquire Python GIL before cb_mu.
  std::mutex cb_mu;
  std::atomic<uint64_t> session_epoch{0};
  // Monotonically increasing across sessions; never reset on disconnect.
  std::atomic<uint64_t> next_session_epoch{1};
  std::atomic<uint64_t> next_client_handle{kClientHandleStart};
  std::atomic<size_t> batch_limit{kDefaultOpBatchLimit};
  std::atomic<uint64_t> live_contexts{0};

  std::vector<QueuedOp> pending_ops;
  std::vector<std::pair<uint64_t, uint64_t>> pending_frees;
  RuntimeStats stats;

  py::object put_tensor_cb = py::none();
  py::object get_tensor_cb = py::none();
  py::object flush_ops_cb = py::none();
  py::object run_op_sync_cb = py::none();
  py::object free_tensors_cb = py::none();
  py::object sync_cb = py::none();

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

void vxpu_handle_deleter(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  auto* ctx = static_cast<HandleContext*>(ptr);
  enqueue_free_handle(ctx->session_epoch, ctx->handle);
  delete ctx;
  state().live_contexts.fetch_sub(1, std::memory_order_relaxed);
}

struct VxpuAllocator final : public c10::Allocator {
  c10::DataPtr allocate(size_t /*nbytes*/) override {
    auto& st = state();
    auto* ctx = new HandleContext();
    ctx->session_epoch = st.session_epoch.load(std::memory_order_acquire);
    st.live_contexts.fetch_add(1, std::memory_order_relaxed);
    return c10::DataPtr(ctx, ctx, &vxpu_handle_deleter, c10::Device(c10::DeviceType::PrivateUse1, 0));
  }
  c10::DeleterFnPtr raw_deleter() const override { return &vxpu_handle_deleter; }
  void copy_data(void*, const void*, std::size_t) const override {
    TORCH_CHECK(false, "VxpuAllocator::copy_data is not supported");
  }
};

VxpuAllocator& vxpu_allocator() {
  static auto* alloc = new VxpuAllocator();
  return *alloc;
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

void flush_pending_ops() {
  auto& st = state();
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
      if (st.session_epoch.load(std::memory_order_acquire) == epoch) {
        std::lock_guard<std::mutex> lock(st.queue_mu);
        st.pending_ops.insert(
            st.pending_ops.begin(),
            std::make_move_iterator(ops.begin()),
            std::make_move_iterator(ops.end()));
      }
      restore_pending_frees(epoch, frees);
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
      if (st.session_epoch.load(std::memory_order_acquire) == epoch) {
        std::lock_guard<std::mutex> lock(st.queue_mu);
        st.pending_ops.insert(
            st.pending_ops.begin(),
            std::make_move_iterator(ops.begin()),
            std::make_move_iterator(ops.end()));
      }
      restore_pending_frees(epoch, frees);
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

at::Tensor download_vxpu_tensor(uint64_t handle) {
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
  return get_cb(py::int_(handle)).cast<at::Tensor>();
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
    dst.copy_(download_vxpu_tensor(materialize_if_lazy(self)), non_blocking);
    return dst;
  }
  if (self.device().is_privateuseone() && dst.device().is_privateuseone()) {
    uint64_t src_h = materialize_if_lazy(self);
    uint64_t dst_h = materialize_if_lazy(dst);
    uint64_t discard_h = alloc_client_handle();
    uint64_t epoch = state().session_epoch.load(std::memory_order_acquire);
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

at::Scalar vxpu_local_scalar_dense(const at::Tensor& self) {
  return download_vxpu_tensor(materialize_if_lazy(self)).item();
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
  if (s.isBoolean()) {
    val_arg = EncodedArg::of_bool(s.toBool());
  } else if (s.isIntegral(false)) {
    val_arg = EncodedArg::of_int(s.toLong());
  } else if (s.isFloatingPoint()) {
    val_arg = EncodedArg::of_double(s.toDouble());
  } else {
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

// Elementwise out-variants whose output shape is strictly guaranteed to equal
// the common shape of their non-empty, same-shape positional tensor inputs.
bool is_same_shape_pointwise_out(
    const std::string& op_name,
    const torch::jit::Stack& stack,
    size_t stack_base,
    const std::vector<c10::Argument>& schema_args,
    const at::Tensor& out_tensor) {
  static const auto* kPointwiseOutOps = new std::unordered_set<std::string>{
      "aten.add.out", "aten.sub.out", "aten.mul.out", "aten.div.out",
      "aten.neg.out", "aten.abs.out", "aten.exp.out", "aten.log.out",
      "aten.sqrt.out", "aten.rsqrt.out", "aten.relu.out", "aten.silu.out",
      "aten.gelu.out", "aten.sigmoid.out", "aten.tanh.out", "aten.clamp.out",
      "aten.eq.Tensor_out", "aten.lt.Tensor_out", "aten.gt.Tensor_out",
      "aten.threshold_backward.grad_input",
  };
  if (out_tensor.numel() == 0 || out_tensor.dim() == 0 || !out_tensor.is_contiguous()) {
    return false;
  }
  if (kPointwiseOutOps->count(op_name) == 0) {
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

bool is_positional_metadata_mutator(const std::string& schema_name) {
  return schema_name == "aten::set_" || schema_name == "aten::as_strided_" ||
      schema_name == "aten::resize_as_";
}

// Probes Meta kernels for write-annotated arguments whose shape, strides, or
// storage offset can change (out= resizes and positional metadata mutators),
// syncing client TensorImpl metadata before materializing handles.
void probe_mutated_shapes(
    const c10::OperatorHandle& op,
    const std::string& op_name,
    const torch::jit::Stack& stack,
    size_t stack_base) {
  const auto& schema = op.schema();
  const auto& schema_args = schema.arguments();
  const size_t num_args = schema_args.size();
  const bool pos_mutator = is_positional_metadata_mutator(schema.name());

  std::vector<size_t> probe_indices;
  for (size_t i = 0; i < num_args; ++i) {
    const auto* alias = schema_args[i].alias_info();
    if (alias == nullptr || !alias->isWrite()) continue;
    const c10::IValue& iv = stack[stack_base + i];
    if (!iv.isTensor()) continue;
    const at::Tensor& t = iv.toTensor();
    if (!t.defined() || !t.device().is_privateuseone()) continue;
    if (schema_args[i].kwarg_only()) {
      if (!is_same_shape_pointwise_out(op_name, stack, stack_base, schema_args, t)) {
        probe_indices.push_back(i);
      }
    } else if (pos_mutator) {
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
        sync_mutated_tensor_metadata(
            stack[stack_base + idx].toTensor(), probe_args_copy[idx].toTensor());
      }
    }
  } catch (const std::exception&) {
  }
}

void vxpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  auto& st = state();
  st.stats.fallback_calls.fetch_add(1, std::memory_order_relaxed);
  const c10::FunctionSchema& schema = op.schema();
  const size_t num_args = schema.arguments().size();
  TORCH_CHECK(stack->size() >= num_args, "stack underflow in vxpu_fallback");
  const size_t stack_base = stack->size() - num_args;

  std::string op_name = format_op_name(schema);
  uint64_t epoch = st.session_epoch.load(std::memory_order_acquire);
  TORCH_CHECK(epoch != 0, "torch_vxpu has no active session while executing ", op_name);

  probe_mutated_shapes(op, op_name, *stack, stack_base);

  QueuedOp qop;
  qop.op_name = op_name;
  std::vector<uint64_t> temp_handles;
  const auto& schema_args = schema.arguments();
  for (size_t i = 0; i < num_args; ++i) {
    EncodedArg encoded = encode_ivalue((*stack)[stack_base + i], schema_args[i].real_type(), temp_handles);
    if (schema_args[i].kwarg_only()) {
      qop.kwargs.emplace_back(schema_args[i].name(), std::move(encoded));
    } else {
      qop.args.push_back(std::move(encoded));
    }
  }

  // Fast path 1: mutating / out-variant ops returning aliased write inputs.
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

  // Fast path 2: infer output metadata using Meta tensors in C++.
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
    sync_ret = decode_py_sync_result(sync_op_cb(py::str(op_name), py_args, py_kwargs));
  }
  for (uint64_t h : temp_handles) enqueue_free_handle(epoch, h);
  torch::jit::drop(*stack, num_args);
  if (schema.returns().size() == 1) {
    stack->push_back(std::move(sync_ret));
  } else if (schema.returns().size() > 1) {
    TORCH_CHECK(sync_ret.isTuple() && sync_ret.toTupleRef().elements().size() == schema.returns().size(),
                "sync RunOp return arity mismatch for ", op_name);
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
  m.impl("_local_scalar_dense", &vxpu_local_scalar_dense);
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&vxpu_fallback>());
}

void set_callbacks(
    py::object put_tensor,
    py::object get_tensor,
    py::object flush_ops,
    py::object run_op_sync,
    py::object free_tensors,
    py::object sync_fn,
    uint64_t next_handle) {
  auto& st = state();
  { std::lock_guard<std::mutex> lock(st.queue_mu); st.pending_ops.clear(); }
  { std::lock_guard<std::mutex> lock(st.frees_mu); st.pending_frees.clear(); }
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    st.put_tensor_cb = std::move(put_tensor);
    st.get_tensor_cb = std::move(get_tensor);
    st.flush_ops_cb = std::move(flush_ops);
    st.run_op_sync_cb = std::move(run_op_sync);
    st.free_tensors_cb = std::move(free_tensors);
    st.sync_cb = std::move(sync_fn);
  }
  st.next_client_handle.store(std::max(next_handle, kClientHandleStart), std::memory_order_relaxed);
  uint64_t new_epoch = st.next_session_epoch.fetch_add(1, std::memory_order_relaxed);
  if (new_epoch == 0) {
    new_epoch = st.next_session_epoch.fetch_add(1, std::memory_order_relaxed);
  }
  st.session_epoch.store(new_epoch, std::memory_order_release);
}

py::list clear_callbacks() {
  auto& st = state();
  uint64_t prev_epoch = st.session_epoch.exchange(0, std::memory_order_acq_rel);
  std::vector<QueuedOp> ops;
  std::vector<std::pair<uint64_t, uint64_t>> frees;
  { std::lock_guard<std::mutex> lock(st.queue_mu); ops.swap(st.pending_ops); }
  { std::lock_guard<std::mutex> lock(st.frees_mu); frees.swap(st.pending_frees); }
  {
    std::lock_guard<std::mutex> lock(st.cb_mu);
    st.put_tensor_cb = py::none();
    st.get_tensor_cb = py::none();
    st.flush_ops_cb = py::none();
    st.run_op_sync_cb = py::none();
    st.free_tensors_cb = py::none();
    st.sync_cb = py::none();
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

py::dict py_stats() {
  auto& st = state();
  py::dict d;
  d["queued_ops"] = st.stats.queued_ops.load(std::memory_order_relaxed);
  d["flushes"] = st.stats.flushes.load(std::memory_order_relaxed);
  d["fallback_calls"] = st.stats.fallback_calls.load(std::memory_order_relaxed);
  d["out_fast_path_calls"] = st.stats.out_fast_path_calls.load(std::memory_order_relaxed);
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
  m.def("set_callbacks", &vxpu_ext::set_callbacks);
  m.def("clear_callbacks", &vxpu_ext::clear_callbacks);
  m.def("flush", &vxpu_ext::flush_pending_ops);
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
  m.def("next_client_handle", []() {
    return vxpu_ext::state().next_client_handle.load(std::memory_order_relaxed);
  });
}
