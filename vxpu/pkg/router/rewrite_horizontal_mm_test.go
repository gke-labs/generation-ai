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

package router

import (
	"math"
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type hmmGraphBuilder struct {
	dynMeta, boundMeta, opMeta []*pb.SlotMeta
	boundH                     []uint64
	ops                        []*pb.FunctionOp
}

func (b *hmmGraphBuilder) dynInput(dtype string, shape ...int64) uint32 {
	slot := uint32(len(b.dynMeta))
	b.dynMeta = append(b.dynMeta, testSlotMeta(dtype, shape...))
	return slot
}

func (b *hmmGraphBuilder) boundInput(handle uint64, dtype string, shape ...int64) uint32 {
	slot := uint32(len(b.dynMeta) + len(b.boundMeta))
	b.boundH, b.boundMeta = append(b.boundH, handle), append(b.boundMeta, testSlotMeta(dtype, shape...))
	return slot
}

func (b *hmmGraphBuilder) emit(op string, args []*pb.OpArg, kwargs []*pb.NamedOpArg, out *pb.SlotMeta, prov uint32) uint32 {
	slot := uint32(len(b.dynMeta) + len(b.boundMeta) + len(b.opMeta))
	b.ops = append(b.ops, &pb.FunctionOp{Op: op, Args: args, Kwargs: kwargs, ProvenanceId: prov})
	b.opMeta = append(b.opMeta, out)
	return slot
}

func (b *hmmGraphBuilder) relu(x uint32, dtype string, shape ...int64) uint32 {
	return b.emit("aten.relu.default", []*pb.OpArg{slotArg(x)}, nil, testSlotMeta(dtype, shape...), 0)
}

func (b *hmmGraphBuilder) mm(x, w uint32, dtype string, m, n int64, prov uint32) uint32 {
	return b.emit("aten.mm.default", []*pb.OpArg{slotArg(x), slotArg(w)}, nil, testSlotMeta(dtype, m, n), prov)
}

func (b *hmmGraphBuilder) addmm(bias, x, w uint32, kwargs []*pb.NamedOpArg, dtype string, m, n int64, prov uint32) uint32 {
	return b.emit("aten.addmm.default", []*pb.OpArg{slotArg(bias), slotArg(x), slotArg(w)}, kwargs, testSlotMeta(dtype, m, n), prov)
}

func (b *hmmGraphBuilder) mmRelu(x, w uint32, dtype string, m, n int64) uint32 {
	return b.relu(b.mm(x, w, dtype, m, n, 0), dtype, m, n)
}

func (b *hmmGraphBuilder) build(outputs ...uint32) *pb.DefineFunctionRequest {
	meta := slices.Concat(b.dynMeta, b.boundMeta, b.opMeta)
	return &pb.DefineFunctionRequest{
		SessionId: "sess-hmm", Name: "hmm_test", NumInputs: uint32(len(b.dynMeta)),
		BoundInputHandles: slices.Clone(b.boundH), Ops: b.ops, OutputSlots: outputs, SlotMeta: meta,
		Provenance: &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}, {}}},
	}
}

type testTensor struct {
	shape []int64
	data  []float64
}

func makeTestTensor(seed float64, shape ...int64) testTensor {
	n := int64(1)
	for _, d := range shape {
		n *= d
	}
	data := make([]float64, n)
	for i := range data {
		data[i] = math.Sin(seed+float64(i)*0.37) * 1.5
	}
	return testTensor{shape: slices.Clone(shape), data: data}
}

func evalFloatArg(a *pb.OpArg) float64 {
	if _, ok := a.GetKind().(*pb.OpArg_IntVal); ok {
		return float64(a.GetIntVal())
	}
	return a.GetFloatVal()
}

func evalKwFloat(op *pb.FunctionOp, name string) float64 {
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == name {
			return evalFloatArg(kw.GetValue())
		}
	}
	return 1
}

func evalRMSNorm(x, w testTensor, eps float64) testTensor {
	cols, out := w.shape[0], make([]float64, len(x.data))
	for r := range int64(len(x.data)) / cols {
		base, sq := r*cols, 0.0
		for c := range cols {
			sq += x.data[base+c] * x.data[base+c]
		}
		inv := 1.0 / math.Sqrt(sq/float64(cols)+eps)
		for c := range cols {
			out[base+c] = x.data[base+c] * inv * w.data[c]
		}
	}
	return testTensor{shape: slices.Clone(x.shape), data: out}
}

func evalTestGraph(t *testing.T, req *pb.DefineFunctionRequest, inputs []testTensor) []testTensor {
	t.Helper()
	slots := make([]testTensor, len(inputs))
	for i, in := range inputs {
		slots[i] = testTensor{shape: slices.Clone(in.shape), data: slices.Clone(in.data)}
	}
	for opIdx, op := range req.GetOps() {
		args := op.GetArgs()
		switch op.GetOp() {
		case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default",
			"aten.alias.default", "aten.detach.default", "aten.contiguous.default",
			"aten.unsqueeze.default", "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default",
			"aten.flatten.using_ints":
			src := slots[args[0].GetValueSlot()]
			slots = append(slots, testTensor{shape: slices.Clone(req.GetSlotMeta()[len(slots)].GetShape()), data: slices.Clone(src.data)})
		case "aten.t.default", "aten.transpose.int":
			src := slots[args[0].GetValueSlot()]
			if len(src.shape) == 3 {
				b, r, c := src.shape[0], src.shape[1], src.shape[2]
				out := make([]float64, len(src.data))
				for bi := range b {
					for i := range r {
						for j := range c {
							out[bi*c*r+j*r+i] = src.data[bi*r*c+i*c+j]
						}
					}
				}
				slots = append(slots, testTensor{shape: []int64{b, c, r}, data: out})
			} else {
				r, c := src.shape[0], src.shape[1]
				out := make([]float64, len(src.data))
				for i := range r {
					for j := range c {
						out[j*r+i] = src.data[i*c+j]
					}
				}
				slots = append(slots, testTensor{shape: []int64{c, r}, data: out})
			}
		case "aten.cat.default":
			items, dim := args[0].GetSequenceVal().GetItems(), args[1].GetIntVal()
			parts := make([]testTensor, len(items))
			for i, it := range items {
				parts[i] = slots[it.GetValueSlot()]
			}
			if dim < 0 {
				dim += int64(len(parts[0].shape))
			}
			if dim == 0 {
				var data []float64
				var totalR int64
				for _, p := range parts {
					totalR += p.shape[0]
					data = append(data, p.data...)
				}
				shape := append([]int64{totalR}, parts[0].shape[1:]...)
				slots = append(slots, testTensor{shape: shape, data: data})
			} else {
				m, totalC := parts[0].shape[0], int64(0)
				for _, p := range parts {
					totalC += p.shape[1]
				}
				data := make([]float64, m*totalC)
				for r := range m {
					col := int64(0)
					for _, p := range parts {
						copy(data[r*totalC+col:r*totalC+col+p.shape[1]], p.data[r*p.shape[1]:(r+1)*p.shape[1]])
						col += p.shape[1]
					}
				}
				slots = append(slots, testTensor{shape: []int64{m, totalC}, data: data})
			}
		case "aten.mm.default":
			a, b := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()]
			m, k, n := a.shape[0], a.shape[1], b.shape[1]
			out := make([]float64, m*n)
			for i := range m {
				for j := range n {
					sum := 0.0
					for p := range k {
						sum += a.data[i*k+p] * b.data[p*n+j]
					}
					out[i*n+j] = sum
				}
			}
			slots = append(slots, testTensor{shape: []int64{m, n}, data: out})
		case "aten.addmm.default":
			bias, a, b := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()], slots[args[2].GetValueSlot()]
			alpha, beta := evalKwFloat(op, "alpha"), evalKwFloat(op, "beta")
			m, k, n := a.shape[0], a.shape[1], b.shape[1]
			out := make([]float64, m*n)
			for i := range m {
				for j := range n {
					sum := beta * bias.data[j]
					for p := range k {
						sum += alpha * a.data[i*k+p] * b.data[p*n+j]
					}
					out[i*n+j] = sum
				}
			}
			slots = append(slots, testTensor{shape: []int64{m, n}, data: out})
		case "aten.split_with_sizes.default":
			src, sizes, dim := slots[args[0].GetValueSlot()], args[1].GetSequenceVal().GetItems(), args[2].GetIntVal()
			if dim < 0 {
				dim += int64(len(src.shape))
			}
			if dim != 1 || int(op.GetUnpackOutputs()) != len(sizes) {
				t.Fatalf("op[%d] unexpected split_with_sizes", opIdx)
			}
			m, totalC, col := src.shape[0], src.shape[1], int64(0)
			for _, szArg := range sizes {
				sz := szArg.GetIntVal()
				out := make([]float64, m*sz)
				for r := range m {
					copy(out[r*sz:(r+1)*sz], src.data[r*totalC+col:r*totalC+col+sz])
				}
				col += sz
				slots = append(slots, testTensor{shape: []int64{m, sz}, data: out})
			}
		case "aten.slice.Tensor":
			src := slots[args[0].GetValueSlot()]
			start, end := args[2].GetIntVal(), args[3].GetIntVal()
			m, c, sz := src.shape[0], src.shape[1], end-start
			out := make([]float64, m*sz)
			for r := range m {
				copy(out[r*sz:(r+1)*sz], src.data[r*c+start:r*c+end])
			}
			slots = append(slots, testTensor{shape: []int64{m, sz}, data: out})
		case "aten.copy_.default":
			dst, src := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()]
			copy(dst.data, src.data)
			slots = append(slots, dst)
		case "aten.silu.default", "aten.relu.default", "aten.gelu.default":
			src := slots[args[0].GetValueSlot()]
			out := make([]float64, len(src.data))
			for i, v := range src.data {
				switch op.GetOp() {
				case "aten.silu.default":
					out[i] = v / (1.0 + math.Exp(-v))
				case "aten.gelu.default":
					out[i] = 0.5 * v * (1.0 + math.Erf(v/math.Sqrt2))
				default:
					out[i] = max(0.0, v)
				}
			}
			slots = append(slots, testTensor{shape: slices.Clone(src.shape), data: out})
		case "aten.add.Tensor", "aten.mul.Tensor":
			a, b := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()]
			alpha, out := evalKwFloat(op, "alpha"), make([]float64, len(a.data))
			colBroadcast := len(a.shape) == 2 && len(b.shape) == 2 && a.shape[0] == b.shape[0] && b.shape[1] == 1 && a.shape[1] > 1
			for i := range out {
				bi := i % len(b.data)
				if colBroadcast {
					bi = i / int(a.shape[1])
				}
				if op.GetOp() == "aten.add.Tensor" {
					out[i] = a.data[i] + alpha*b.data[bi]
				} else {
					out[i] = a.data[i] * b.data[bi]
				}
			}
			slots = append(slots, testTensor{shape: slices.Clone(a.shape), data: out})
		case "aten.index.Tensor", "aten.index_select.default":
			src := slots[args[0].GetValueSlot()]
			var idx testTensor
			if op.GetOp() == "aten.index.Tensor" {
				idx = slots[args[1].GetSequenceVal().GetItems()[0].GetValueSlot()]
			} else {
				idx = slots[args[2].GetValueSlot()]
			}
			stride := int64(len(src.data)) / src.shape[0]
			out := make([]float64, int64(len(idx.data))*stride)
			for i, v := range idx.data {
				e := int64(v)
				copy(out[int64(i)*stride:(int64(i)+1)*stride], src.data[e*stride:(e+1)*stride])
			}
			shape := append([]int64{int64(len(idx.data))}, src.shape[1:]...)
			slots = append(slots, testTensor{shape: shape, data: out})
		case "aten.repeat_interleave.self_int":
			src, rep := slots[args[0].GetValueSlot()], args[1].GetIntVal()
			m, k := src.shape[0], src.shape[1]
			out := make([]float64, m*rep*k)
			for i := range m {
				for r := range rep {
					copy(out[(i*rep+r)*k:(i*rep+r+1)*k], src.data[i*k:(i+1)*k])
				}
			}
			slots = append(slots, testTensor{shape: []int64{m * rep, k}, data: out})
		case "aten.expand.default":
			src := slots[args[0].GetValueSlot()]
			dstShape := slices.Clone(req.GetSlotMeta()[len(slots)].GetShape())
			n := int64(1)
			for _, d := range dstShape {
				n *= d
			}
			out := make([]float64, n)
			if len(src.shape) == 3 && len(dstShape) == 3 && src.shape[1] == 1 {
				m, rep, k := dstShape[0], dstShape[1], dstShape[2]
				for i := range m {
					for r := range rep {
						copy(out[(i*rep+r)*k:(i*rep+r+1)*k], src.data[i*k:(i+1)*k])
					}
				}
			} else {
				for i := range out {
					out[i] = src.data[i%len(src.data)]
				}
			}
			slots = append(slots, testTensor{shape: dstShape, data: out})
		case "aten.bmm.default":
			a, b := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()]
			bs, m, k, n := a.shape[0], a.shape[1], a.shape[2], b.shape[2]
			out := make([]float64, bs*m*n)
			for bi := range bs {
				for i := range m {
					for j := range n {
						sum := 0.0
						for p := range k {
							sum += a.data[bi*m*k+i*k+p] * b.data[bi*k*n+p*n+j]
						}
						out[bi*m*n+i*n+j] = sum
					}
				}
			}
			slots = append(slots, testTensor{shape: []int64{bs, m, n}, data: out})
		case "aten.chunk.default":
			src, chunks := slots[args[0].GetValueSlot()], int(args[1].GetIntVal())
			rows, cols := src.shape[0], src.shape[1]
			sz := cols / int64(chunks)
			for c := range chunks {
				out := make([]float64, rows*sz)
				for r := range rows {
					copy(out[r*sz:(r+1)*sz], src.data[r*cols+int64(c)*sz:r*cols+int64(c+1)*sz])
				}
				slots = append(slots, testTensor{shape: []int64{rows, sz}, data: out})
			}
		case "aten.sum.dim_IntList":
			src := slots[args[0].GetValueSlot()]
			m, tk, h := src.shape[0], src.shape[1], src.shape[2]
			out := make([]float64, m*h)
			for i := range m {
				for r := range tk {
					for j := range h {
						out[i*h+j] += src.data[(i*tk+r)*h+j]
					}
				}
			}
			slots = append(slots, testTensor{shape: []int64{m, h}, data: out})
		case bf16IndexedMatvecWorkerOp:
			x, w, idx := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()], slots[args[2].GetValueSlot()]
			m, tk, n, k := idx.shape[0], idx.shape[1], w.shape[1], w.shape[2]
			out := make([]float64, m*tk*n)
			for i := range m {
				for r := range tk {
					e := int64(idx.data[i*tk+r])
					xOff := i * k
					if len(x.shape) == 3 {
						xOff = (i*tk + r) * k
					}
					for j := range n {
						sum := 0.0
						for p := range k {
							sum += w.data[(e*n+j)*k+p] * x.data[xOff+p]
						}
						out[(i*tk+r)*n+j] = sum
					}
				}
			}
			slots = append(slots, testTensor{shape: []int64{m, tk, n}, data: out})
		case "aten.rms_norm.default":
			inSlot, _, wSlot, eps, ok := parseRMSNorm(op)
			if !ok {
				t.Fatalf("op[%d] invalid aten.rms_norm.default", opIdx)
			}
			slots = append(slots, evalRMSNorm(slots[inSlot], slots[wSlot], eps))
		case fusedAddRMSNormWorkerOp:
			x, res, w := slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()], slots[args[2].GetValueSlot()]
			ht := testTensor{shape: slices.Clone(x.shape), data: make([]float64, len(x.data))}
			for i := range ht.data {
				ht.data[i] = x.data[i] + res.data[i]
			}
			slots = append(slots, evalRMSNorm(ht, w, evalFloatArg(args[3])), ht)
		default:
			t.Fatalf("op[%d] unsupported test op %q", opIdx, op.GetOp())
		}
	}
	outs := make([]testTensor, len(req.GetOutputSlots()))
	for i, s := range req.GetOutputSlots() {
		outs[i] = slots[s]
	}
	return outs
}

func assertGraphEquiv(t *testing.T, orig, rewritten *pb.DefineFunctionRequest, inputs []testTensor) {
	t.Helper()
	assertGraphEquivTol(t, orig, rewritten, inputs, 1e-11)
}

func assertGraphEquivTol(t *testing.T, orig, rewritten *pb.DefineFunctionRequest, inputs []testTensor, tol float64) {
	t.Helper()
	want, got := evalTestGraph(t, orig, inputs), evalTestGraph(t, rewritten, inputs)
	if len(got) != len(want) {
		t.Fatalf("output count = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if !slices.Equal(got[i].shape, want[i].shape) {
			t.Fatalf("output[%d] shape = %v, want %v", i, got[i].shape, want[i].shape)
		}
		for j := range want[i].data {
			if diff := math.Abs(got[i].data[j] - want[i].data[j]); math.IsNaN(diff) || diff > tol {
				t.Fatalf("output[%d][%d] = %g, want %g (diff %g > %g)", i, j, got[i].data[j], want[i].data[j], diff, tol)
			}
		}
	}
}

func opNamesOf(req *pb.DefineFunctionRequest) []string {
	names := make([]string, len(req.GetOps()))
	for i, op := range req.GetOps() {
		names[i] = op.GetOp()
	}
	return names
}

func TestRewriteHorizontalMM_QKVAndDeviceGating(t *testing.T) {
	b := &hmmGraphBuilder{}
	x := b.dynInput("bfloat16", 2, 4, 6)
	wq := b.boundInput(101, "bfloat16", 8, 6)
	wk := b.boundInput(102, "bfloat16", 4, 6)
	wv := b.boundInput(103, "bfloat16", 5, 6)

	xq := b.emit("aten.view.default", []*pb.OpArg{slotArg(x), intSeqArg(8, 6)}, nil, testSlotMeta("bfloat16", 8, 6), 0)
	wqt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wq)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
	q2d := b.mm(xq, wqt, "bfloat16", 8, 8, 1)
	q3d := b.emit("aten.view.default", []*pb.OpArg{slotArg(q2d), intSeqArg(2, 4, 8)}, nil, testSlotMeta("bfloat16", 2, 4, 8), 0)

	xk := b.emit("aten.reshape.default", []*pb.OpArg{slotArg(x), intSeqArg(8, 6)}, nil, testSlotMeta("bfloat16", 8, 6), 0)
	wkt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wk)}, nil, testSlotMeta("bfloat16", 6, 4), 0)
	k2d := b.mm(xk, wkt, "bfloat16", 8, 4, 2)
	// Boundary-crossing view across (M=8, N=4) and direct OutputSlots escape both work for M > 1 via contiguous.
	kCross := b.emit("aten.view.default", []*pb.OpArg{slotArg(k2d), intSeqArg(4, 8)}, nil, testSlotMeta("bfloat16", 4, 8), 0)

	xv := b.emit("aten._unsafe_view.default", []*pb.OpArg{slotArg(x), intSeqArg(8, 6)}, nil, testSlotMeta("bfloat16", 8, 6), 0)
	wvt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wv)}, nil, testSlotMeta("bfloat16", 6, 5), 0)
	v2d := b.mm(xv, wvt, "bfloat16", 8, 5, 0)

	req := b.build(q3d, kCross, v2d)
	orig := proto.CloneOf(req)

	for _, dev := range []string{"cuda:0", "cuda", "tpu", "xla:0"} {
		got, summary := rewriteDefineFunctionForDevice(req, dev)
		if !proto.Equal(req, orig) {
			t.Fatalf("device %q mutated caller request", dev)
		}
		if len(summary) != 1 || summary[0].GetRule() != horizontalMMRuleName || summary[0].GetAppliedCount() != 1 {
			t.Fatalf("device %q summary = %v, want [{%s 1}]", dev, summary, horizontalMMRuleName)
		}
		wantOps := []string{
			"aten.view.default", "aten.cat.default", "aten.t.default", "aten.mm.default", "aten.split_with_sizes.default",
			"aten.contiguous.default", "aten.contiguous.default", "aten.contiguous.default",
			"aten.view.default", "aten.view.default",
		}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("device %q ops = %v, want %v", dev, gotOps, wantOps)
		}
		if got.GetOps()[1].GetArgs()[1].GetIntVal() != 0 || got.GetOps()[1].GetProvenanceId() != 1 {
			t.Fatalf("cat op = %v, want dim=0 prov=1", got.GetOps()[1])
		}
		if got.GetOps()[4].GetUnpackOutputs() != 3 || got.GetOps()[4].GetArgs()[2].GetIntVal() != 1 {
			t.Fatalf("split op = %v, want unpack=3 dim=1", got.GetOps()[4])
		}
		assertGraphEquiv(t, orig, got, []testTensor{
			makeTestTensor(1, 2, 4, 6), makeTestTensor(2, 8, 6), makeTestTensor(3, 4, 6), makeTestTensor(4, 5, 6),
		})
	}
	for _, dev := range []string{"cpu", ""} {
		if got, n := rewriteDefineFunction(req, dev); n != 0 || got != req {
			t.Fatalf("device %q rewrites = %d, want 0", dev, n)
		}
	}
}

func TestRewriteHorizontalMM_Variants(t *testing.T) {
	t.Run("m1_decode_omits_contiguous_and_allows_kv_cache_copy", func(t *testing.T) {
		b := &hmmGraphBuilder{}
		x, vCache := b.dynInput("bfloat16", 1, 6), b.dynInput("bfloat16", 1, 5)
		wq, wv := b.boundInput(101, "bfloat16", 8, 6), b.boundInput(102, "bfloat16", 5, 6)
		wqt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wq)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
		wvt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wv)}, nil, testSlotMeta("bfloat16", 6, 5), 0)
		q := b.emit("aten.silu.default", []*pb.OpArg{slotArg(b.mm(x, wqt, "bfloat16", 1, 8, 1))}, nil, testSlotMeta("bfloat16", 1, 8), 0)
		v := b.emit("aten.copy_.default", []*pb.OpArg{slotArg(vCache), slotArg(b.mm(x, wvt, "bfloat16", 1, 5, 2))}, nil, testSlotMeta("bfloat16", 1, 5), 0)

		req := b.build(q, v)
		got, n := rewriteDefineFunction(req, "cuda:0")
		wantOps := []string{"aten.cat.default", "aten.t.default", "aten.mm.default", "aten.split_with_sizes.default", "aten.silu.default", "aten.copy_.default"}
		if n != 1 || !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("n=%d ops=%v, want %v", n, opNamesOf(got), wantOps)
		}
		assertGraphEquiv(t, req, got, []testTensor{
			makeTestTensor(1, 1, 6), makeTestTensor(2, 1, 5), makeTestTensor(3, 8, 6), makeTestTensor(4, 5, 6),
		})
	})

	t.Run("gate_up_swiglu_with_alias_and_transpose_int", func(t *testing.T) {
		b := &hmmGraphBuilder{}
		x := b.dynInput("float32", 4, 5)
		wg, wu := b.boundInput(201, "float32", 7, 5), b.boundInput(202, "float32", 7, 5)
		xa := b.emit("aten.alias.default", []*pb.OpArg{slotArg(x)}, nil, testSlotMeta("float32", 4, 5), 0)
		wgt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wg)}, nil, testSlotMeta("float32", 5, 7), 0)
		act := b.emit("aten.silu.default", []*pb.OpArg{slotArg(b.mm(xa, wgt, "float32", 4, 7, 1))}, nil, testSlotMeta("float32", 4, 7), 0)
		wut := b.emit("aten.transpose.int", []*pb.OpArg{slotArg(wu), intArg(0), intArg(1)}, nil, testSlotMeta("float32", 5, 7), 0)
		up := b.mm(x, wut, "float32", 4, 7, 2)
		out := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(act), slotArg(up)}, nil, testSlotMeta("float32", 4, 7), 0)

		req := b.build(out)
		got, n := rewriteDefineFunction(req, "cuda:0")
		wantOps := []string{
			"aten.cat.default", "aten.t.default", "aten.mm.default", "aten.split_with_sizes.default",
			"aten.contiguous.default", "aten.contiguous.default", "aten.silu.default", "aten.mul.Tensor",
		}
		if n != 1 || !slices.Equal(opNamesOf(got), wantOps) || got.GetOps()[2].GetArgs()[0].GetValueSlot() != 0 {
			t.Fatalf("n=%d ops=%v, want %v reading slot 0", n, opNamesOf(got), wantOps)
		}
		assertGraphEquiv(t, req, got, []testTensor{makeTestTensor(5, 4, 5), makeTestTensor(6, 7, 5), makeTestTensor(7, 7, 5)})
	})

	t.Run("non_transposed_and_mixed_bound_weights_use_cat_dim1", func(t *testing.T) {
		for _, mixed := range []bool{false, true} {
			b := &hmmGraphBuilder{}
			x := b.dynInput("float32", 3, 4)
			var w0, w1 uint32
			if mixed {
				raw0 := b.boundInput(301, "float32", 5, 4)
				w1 = b.boundInput(302, "float32", 4, 6)
				w0 = b.emit("aten.t.default", []*pb.OpArg{slotArg(raw0)}, nil, testSlotMeta("float32", 4, 5), 0)
			} else {
				w0, w1 = b.boundInput(301, "float32", 4, 5), b.boundInput(302, "float32", 4, 6)
			}
			req := b.build(b.mm(x, w0, "float32", 3, 5, 1), b.mm(x, w1, "float32", 3, 6, 2))
			got, n := rewriteDefineFunction(req, "tpu:0")
			wantOps := []string{"aten.cat.default", "aten.mm.default", "aten.split_with_sizes.default", "aten.contiguous.default", "aten.contiguous.default"}
			catIdx := 0
			if mixed {
				wantOps, catIdx = append([]string{"aten.t.default"}, wantOps...), 1
			}
			if n != 1 || !slices.Equal(opNamesOf(got), wantOps) || got.GetOps()[catIdx].GetArgs()[1].GetIntVal() != 1 {
				t.Fatalf("mixed=%v n=%d ops=%v, want %v with cat dim=1", mixed, n, opNamesOf(got), wantOps)
			}
			in := []testTensor{makeTestTensor(8, 3, 4), makeTestTensor(9, 4, 5), makeTestTensor(10, 4, 6)}
			if mixed {
				in[1] = makeTestTensor(9, 5, 4)
			}
			assertGraphEquiv(t, req, got, in)
		}
	})

	t.Run("anchor_conflict_and_dynamic_sibling_skip", func(t *testing.T) {
		b := &hmmGraphBuilder{}
		x, wDyn := b.dynInput("float32", 3, 4), b.dynInput("float32", 4, 5)
		wBig := b.boundInput(401, "float32", 4, 9)
		yDyn := b.mm(x, wDyn, "float32", 3, 5, 0)
		w0 := b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(wBig), intArg(1), intArg(0), intArg(3)}, nil, testSlotMeta("float32", 4, 3), 0)
		r0 := b.mmRelu(x, w0, "float32", 3, 3)
		w1 := b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(wBig), intArg(1), intArg(3), intArg(6)}, nil, testSlotMeta("float32", 4, 3), 0)
		w2 := b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(wBig), intArg(1), intArg(6), intArg(9)}, nil, testSlotMeta("float32", 4, 3), 0)
		req := b.build(yDyn, r0, b.mm(x, w1, "float32", 3, 3, 2), b.mm(x, w2, "float32", 3, 3, 2))
		got, n := rewriteDefineFunction(req, "cuda:0")
		if n != 1 {
			t.Fatalf("rewrites = %d, want 1", n)
		}
		assertGraphEquiv(t, req, got, []testTensor{makeTestTensor(11, 3, 4), makeTestTensor(12, 4, 5), makeTestTensor(13, 4, 9)})
	})

	t.Run("unrelated_earlier_barrier_allows_hoisted_bound_transpose", func(t *testing.T) {
		b := &hmmGraphBuilder{}
		x, kv := b.dynInput("bfloat16", 1, 6), b.dynInput("bfloat16", 1, 6)
		w0, w1 := b.boundInput(601, "bfloat16", 8, 6), b.boundInput(602, "bfloat16", 8, 6)
		w0t := b.emit("aten.t.default", []*pb.OpArg{slotArg(w0)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
		w1t := b.emit("aten.t.default", []*pb.OpArg{slotArg(w1)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
		_ = b.emit("aten.add_.Tensor", []*pb.OpArg{slotArg(kv), slotArg(x)}, nil, testSlotMeta("bfloat16", 1, 6), 0)
		got, n := rewriteDefineFunction(b.build(b.mmRelu(x, w0t, "bfloat16", 1, 8), b.mmRelu(x, w1t, "bfloat16", 1, 8)), "cuda:0")
		wantOps := []string{"aten.add_.Tensor", "aten.cat.default", "aten.t.default", "aten.mm.default", "aten.split_with_sizes.default", "aten.relu.default", "aten.relu.default"}
		if n != 1 || !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("n=%d ops=%v, want %v", n, opNamesOf(got), wantOps)
		}
	})
}

func makeBoundPair(dtype string, m, k, n int64) (*hmmGraphBuilder, uint32, uint32, uint32) {
	b := &hmmGraphBuilder{}
	return b, b.dynInput(dtype, m, k), b.boundInput(1, dtype, k, n), b.boundInput(2, dtype, k, n)
}

func TestRewriteHorizontalMM_SoundRejections(t *testing.T) {
	cases := []struct {
		name  string
		build func() *pb.DefineFunctionRequest
	}{
		{"dynamic weights only", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x, w0, w1 := b.dynInput("bfloat16", 4, 6), b.dynInput("bfloat16", 6, 8), b.dynInput("bfloat16", 6, 8)
			return b.build(b.mm(x, w0, "bfloat16", 4, 8, 0), b.mm(x, w1, "bfloat16", 4, 8, 0))
		}},
		{"zero-row matmul m == 0", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 0, 6, 8)
			return b.build(b.mmRelu(x, w0, "bfloat16", 0, 8), b.mmRelu(x, w1, "bfloat16", 0, 8))
		}},
		{"non-foldable weight op", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			s := b.boundInput(3, "bfloat16", 6, 8)
			w0s := b.emit("aten.mul.Tensor", []*pb.OpArg{slotArg(w0), slotArg(s)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
			return b.build(b.mm(x, w0s, "bfloat16", 4, 8, 0), b.mm(x, w1, "bfloat16", 4, 8, 0))
		}},
		{"mismatched dtypes", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x := b.dynInput("bfloat16", 4, 6)
			w0, w1 := b.boundInput(1, "bfloat16", 6, 8), b.boundInput(2, "float32", 6, 8)
			x32 := b.emit("aten.to.dtype", []*pb.OpArg{slotArg(x), dtypeArg("float32")}, nil, testSlotMeta("float32", 4, 6), 0)
			return b.build(b.mm(x, w0, "bfloat16", 4, 8, 0), b.mm(x32, w1, "float32", 4, 8, 0))
		}},
		{"non-float integer dtype", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("int64", 4, 6, 8)
			return b.build(b.mm(x, w0, "int64", 4, 8, 0), b.mm(x, w1, "int64", 4, 8, 0))
		}},
		{"mismatched reshaped 2D dimensions from same base", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x := b.dynInput("bfloat16", 4, 2, 4)
			w0, w1 := b.boundInput(1, "bfloat16", 4, 6), b.boundInput(2, "bfloat16", 8, 6)
			x0 := b.emit("aten.view.default", []*pb.OpArg{slotArg(x), intSeqArg(8, 4)}, nil, testSlotMeta("bfloat16", 8, 4), 0)
			x1 := b.emit("aten.view.default", []*pb.OpArg{slotArg(x), intSeqArg(4, 8)}, nil, testSlotMeta("bfloat16", 4, 8), 0)
			return b.build(b.mm(x0, w0, "bfloat16", 8, 6, 0), b.mm(x1, w1, "bfloat16", 4, 6, 0))
		}},
		{"activation _reshape_alias with transposed stride is not peeled", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 4, 6)
			xt := b.emit("aten._reshape_alias.default", []*pb.OpArg{slotArg(x), intSeqArg(4, 4), intSeqArg(1, 4)}, nil, testSlotMeta("bfloat16", 4, 4), 0)
			return b.build(b.mm(x, w0, "bfloat16", 4, 6, 0), b.mm(xt, w1, "bfloat16", 4, 6, 0))
		}},
		{"distinct slices of same activation are not shared", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x := b.dynInput("bfloat16", 8, 4)
			w0, w1 := b.boundInput(1, "bfloat16", 4, 6), b.boundInput(2, "bfloat16", 4, 6)
			x0 := b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(x), intArg(0), intArg(0), intArg(4)}, nil, testSlotMeta("bfloat16", 4, 4), 0)
			x1 := b.emit("aten.slice.Tensor", []*pb.OpArg{slotArg(x), intArg(0), intArg(4), intArg(8)}, nil, testSlotMeta("bfloat16", 4, 4), 0)
			return b.build(b.mm(x0, w0, "bfloat16", 4, 6, 0), b.mm(x1, w1, "bfloat16", 4, 6, 0))
		}},
		{"barrier between sibling mm ops", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x, kv := b.dynInput("bfloat16", 4, 6), b.dynInput("bfloat16", 4, 6)
			w0, w1 := b.boundInput(1, "bfloat16", 6, 8), b.boundInput(2, "bfloat16", 6, 8)
			y0 := b.mm(x, w0, "bfloat16", 4, 8, 0)
			_ = b.emit("aten.add_.Tensor", []*pb.OpArg{slotArg(kv), slotArg(x)}, nil, testSlotMeta("bfloat16", 4, 6), 0)
			return b.build(y0, b.mm(x, w1, "bfloat16", 4, 8, 0))
		}},
		{"dependent mm chain mm2 consumes mm1", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 4, 4)
			y0 := b.mm(x, w0, "bfloat16", 4, 4, 0)
			return b.build(y0, b.mm(y0, w1, "bfloat16", 4, 4, 0))
		}},
		{"mutated bound weight via self kwarg and to.dtype", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			y0, y1 := b.mm(x, w0, "bfloat16", 4, 8, 0), b.mm(x, w1, "bfloat16", 4, 8, 0)
			// Advisory slot_meta claims float32, yet isMayAliasOp still links aten.to.dtype to w0.
			w0Cast := b.emit("aten.to.dtype", nil, []*pb.NamedOpArg{kwArg("self", slotArg(w0)), kwArg("dtype", dtypeArg("bfloat16"))}, testSlotMeta("float32", 6, 8), 0)
			_ = b.emit("aten.zero_.default", []*pb.OpArg{slotArg(w0Cast)}, nil, testSlotMeta("float32", 6, 8), 0)
			return b.build(y0, y1)
		}},
		{"mutated bound weight via duplicate handle and out kwarg", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x := b.dynInput("bfloat16", 4, 6)
			w0, w1, w0Dup := b.boundInput(42, "bfloat16", 6, 8), b.boundInput(43, "bfloat16", 6, 8), b.boundInput(42, "bfloat16", 6, 8)
			y0, y1 := b.mm(x, w0, "bfloat16", 4, 8, 0), b.mm(x, w1, "bfloat16", 4, 8, 0)
			_ = b.emit("aten.add.Tensor", []*pb.OpArg{slotArg(w1), slotArg(w1)}, []*pb.NamedOpArg{kwArg("out", slotArg(w0Dup))}, testSlotMeta("bfloat16", 6, 8), 0)
			return b.build(y0, y1)
		}},
		{"m1 escaping aliased mm output in OutputSlots", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 1, 6, 8)
			y0 := b.mm(x, w0, "bfloat16", 1, 8, 0)
			v0 := b.emit("aten.view.default", []*pb.OpArg{slotArg(y0), intSeqArg(1, 1, 8)}, nil, testSlotMeta("bfloat16", 1, 1, 8), 0)
			return b.build(v0, b.mmRelu(x, w1, "bfloat16", 1, 8))
		}},
		{"m1 as_strided on mm output", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 1, 6, 8)
			y0 := b.mm(x, w0, "bfloat16", 1, 8, 0)
			s0 := b.emit("aten.as_strided.default", []*pb.OpArg{slotArg(y0), intSeqArg(1, 8), intSeqArg(8, 1)}, nil, testSlotMeta("bfloat16", 1, 8), 0)
			return b.build(b.relu(s0, "bfloat16", 1, 8), b.mmRelu(x, w1, "bfloat16", 1, 8))
		}},
		{"m1 in-place mutation of mm output", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 1, 6, 8)
			y0 := b.mm(x, w0, "bfloat16", 1, 8, 0)
			v0 := b.emit("aten.view.default", []*pb.OpArg{slotArg(y0), intSeqArg(1, 1, 8)}, nil, testSlotMeta("bfloat16", 1, 1, 8), 0)
			m0 := b.emit("aten.copy_.default", []*pb.OpArg{slotArg(v0), slotArg(v0)}, nil, testSlotMeta("bfloat16", 1, 1, 8), 0)
			return b.build(b.relu(m0, "bfloat16", 1, 1, 8), b.mmRelu(x, w1, "bfloat16", 1, 8))
		}},
		{"function containing a WhileLoopOp", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			y0, y1 := b.mm(x, w0, "bfloat16", 4, 8, 0), b.mm(x, w1, "bfloat16", 4, 8, 0)
			loopOut := uint32(len(b.dynMeta) + len(b.boundMeta) + len(b.opMeta))
			b.ops = append(b.ops, &pb.FunctionOp{
				WhileLoop: &pb.WhileLoopOp{
					CarriedSlots: []uint32{y0},
					Cond:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}, SlotMeta: []*pb.SlotMeta{testSlotMeta("bool")}},
					Body:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}, SlotMeta: []*pb.SlotMeta{testSlotMeta("bfloat16", 4, 8)}},
				},
			})
			b.opMeta = append(b.opMeta, testSlotMeta("bfloat16", 4, 8))
			return b.build(loopOut, y1)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			orig := proto.CloneOf(req)
			got, n := rewriteDefineFunction(req, "cuda:0")
			if n != 0 || got != req || !proto.Equal(got, orig) {
				t.Fatalf("expected no rewrite, got n=%d ops=%v", n, opNamesOf(got))
			}
		})
	}
}

func TestRewriteHorizontalMM_AddMM(t *testing.T) {
	t.Run("qkv_m_gt_1_cuda_and_tpu", func(t *testing.T) {
		b := &hmmGraphBuilder{}
		x := b.dynInput("bfloat16", 2, 4, 6)
		wq, wk, wv := b.boundInput(101, "bfloat16", 8, 6), b.boundInput(102, "bfloat16", 4, 6), b.boundInput(103, "bfloat16", 5, 6)
		bq, bk, bv := b.boundInput(201, "bfloat16", 8), b.boundInput(202, "bfloat16", 4), b.boundInput(203, "bfloat16", 5)

		xq := b.emit("aten.view.default", []*pb.OpArg{slotArg(x), intSeqArg(8, 6)}, nil, testSlotMeta("bfloat16", 8, 6), 0)
		wqt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wq)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
		q := b.addmm(bq, xq, wqt, nil, "bfloat16", 8, 8, 1)

		xk := b.emit("aten.reshape.default", []*pb.OpArg{slotArg(x), intSeqArg(8, 6)}, nil, testSlotMeta("bfloat16", 8, 6), 0)
		wkt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wk)}, nil, testSlotMeta("bfloat16", 6, 4), 0)
		k := b.addmm(bk, xk, wkt, []*pb.NamedOpArg{kwArg("beta", intArg(1)), kwArg("alpha", fltArg(1.0))}, "bfloat16", 8, 4, 2)

		wvt := b.emit("aten.t.default", []*pb.OpArg{slotArg(wv)}, nil, testSlotMeta("bfloat16", 6, 5), 0)
		v := b.addmm(bv, xq, wvt, nil, "bfloat16", 8, 5, 0)

		req := b.build(q, k, v)
		orig := proto.CloneOf(req)
		wantOps := []string{
			"aten.view.default", "aten.cat.default", "aten.t.default", "aten.cat.default", "aten.addmm.default",
			"aten.split_with_sizes.default", "aten.contiguous.default", "aten.contiguous.default", "aten.contiguous.default",
		}
		inputs := []testTensor{
			makeTestTensor(1, 2, 4, 6), makeTestTensor(2, 8, 6), makeTestTensor(3, 4, 6), makeTestTensor(4, 5, 6),
			makeTestTensor(5, 8), makeTestTensor(6, 4), makeTestTensor(7, 5),
		}
		for _, dev := range []string{"cuda:0", "tpu:0"} {
			got, summary := rewriteDefineFunctionForDevice(req, dev)
			if len(summary) != 1 || summary[0].GetRule() != horizontalMMRuleName || summary[0].GetAppliedCount() != 1 ||
				!slices.Equal(opNamesOf(got), wantOps) {
				t.Fatalf("device %q summary=%v ops=%v, want %v", dev, summary, opNamesOf(got), wantOps)
			}
			assertGraphEquiv(t, orig, got, inputs)
		}
		if got, n := rewriteDefineFunction(req, "cpu"); n != 0 || got != req {
			t.Fatalf("cpu rewrites = %d, want 0", n)
		}
	})

	t.Run("m1_decode_omits_contiguous_and_non_transposed_cat_dim1", func(t *testing.T) {
		b := &hmmGraphBuilder{}
		x, vCache := b.dynInput("bfloat16", 1, 6), b.dynInput("bfloat16", 1, 5)
		wq, wv := b.boundInput(101, "bfloat16", 6, 8), b.boundInput(102, "bfloat16", 6, 5)
		bq, bv := b.boundInput(201, "bfloat16", 8), b.boundInput(202, "bfloat16", 5)
		q := b.relu(b.addmm(bq, x, wq, nil, "bfloat16", 1, 8, 1), "bfloat16", 1, 8)
		v := b.emit("aten.copy_.default", []*pb.OpArg{slotArg(vCache), slotArg(b.addmm(bv, x, wv, nil, "bfloat16", 1, 5, 2))}, nil, testSlotMeta("bfloat16", 1, 5), 0)

		req := b.build(q, v)
		got, n := rewriteDefineFunction(req, "cuda:0")
		wantOps := []string{"aten.cat.default", "aten.cat.default", "aten.addmm.default", "aten.split_with_sizes.default", "aten.relu.default", "aten.copy_.default"}
		if n != 1 || !slices.Equal(opNamesOf(got), wantOps) ||
			got.GetOps()[0].GetArgs()[1].GetIntVal() != 1 || got.GetOps()[1].GetArgs()[1].GetIntVal() != 0 {
			t.Fatalf("n=%d ops=%v, want %v", n, opNamesOf(got), wantOps)
		}
		assertGraphEquiv(t, req, got, []testTensor{
			makeTestTensor(1, 1, 6), makeTestTensor(2, 1, 5),
			makeTestTensor(3, 6, 8), makeTestTensor(4, 6, 5), makeTestTensor(5, 8), makeTestTensor(6, 5),
		})
	})

	rejects := []struct {
		name  string
		build func() *pb.DefineFunctionRequest
	}{
		{"non-unit beta", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			b0, b1 := b.boundInput(3, "bfloat16", 8), b.boundInput(4, "bfloat16", 8)
			return b.build(b.addmm(b0, x, w0, []*pb.NamedOpArg{kwArg("beta", intArg(2))}, "bfloat16", 4, 8, 0), b.addmm(b1, x, w1, nil, "bfloat16", 4, 8, 0))
		}},
		{"non-unit alpha", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			b0, b1 := b.boundInput(3, "bfloat16", 8), b.boundInput(4, "bfloat16", 8)
			return b.build(b.addmm(b0, x, w0, []*pb.NamedOpArg{kwArg("alpha", fltArg(0.5))}, "bfloat16", 4, 8, 0), b.addmm(b1, x, w1, nil, "bfloat16", 4, 8, 0))
		}},
		{"non-1D 2D bias", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			b0, b1 := b.boundInput(3, "bfloat16", 1, 8), b.boundInput(4, "bfloat16", 1, 8)
			return b.build(b.addmm(b0, x, w0, nil, "bfloat16", 4, 8, 0), b.addmm(b1, x, w1, nil, "bfloat16", 4, 8, 0))
		}},
		{"broadcast scalar-1D bias width != N", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			b0, b1 := b.boundInput(3, "bfloat16", 1), b.boundInput(4, "bfloat16", 8)
			return b.build(b.addmm(b0, x, w0, nil, "bfloat16", 4, 8, 0), b.addmm(b1, x, w1, nil, "bfloat16", 4, 8, 0))
		}},
		{"non-bound dynamic bias", func() *pb.DefineFunctionRequest {
			b := &hmmGraphBuilder{}
			x, b0 := b.dynInput("bfloat16", 4, 6), b.dynInput("bfloat16", 8)
			w0, w1, b1 := b.boundInput(1, "bfloat16", 6, 8), b.boundInput(2, "bfloat16", 6, 8), b.boundInput(4, "bfloat16", 8)
			return b.build(b.addmm(b0, x, w0, nil, "bfloat16", 4, 8, 0), b.addmm(b1, x, w1, nil, "bfloat16", 4, 8, 0))
		}},
		{"mutated bound bias", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			b0, b1 := b.boundInput(3, "bfloat16", 8), b.boundInput(4, "bfloat16", 8)
			y0, y1 := b.addmm(b0, x, w0, nil, "bfloat16", 4, 8, 0), b.addmm(b1, x, w1, nil, "bfloat16", 4, 8, 0)
			_ = b.emit("aten.zero_.default", []*pb.OpArg{slotArg(b0)}, nil, testSlotMeta("bfloat16", 8), 0)
			return b.build(y0, y1)
		}},
		{"mixed addmm and mm do not fuse", func() *pb.DefineFunctionRequest {
			b, x, w0, w1 := makeBoundPair("bfloat16", 4, 6, 8)
			b0 := b.boundInput(3, "bfloat16", 8)
			return b.build(b.addmm(b0, x, w0, nil, "bfloat16", 4, 8, 0), b.mm(x, w1, "bfloat16", 4, 8, 0))
		}},
	}
	for _, tc := range rejects {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			orig := proto.CloneOf(req)
			got, n := rewriteDefineFunction(req, "cuda:0")
			if n != 0 || got != req || !proto.Equal(got, orig) {
				t.Fatalf("expected no rewrite, got n=%d ops=%v", n, opNamesOf(got))
			}
		})
	}
}

func makeWhileLoopHMMReq(m int64, escapeM1 bool) *pb.DefineFunctionRequest {
	boolMeta, xMeta, vMeta := testSlotMeta("bool"), testSlotMeta("bfloat16", m, 6), testSlotMeta("bfloat16", m, 5)
	wqMeta, wvMeta := testSlotMeta("bfloat16", 8, 6), testSlotMeta("bfloat16", 5, 6)
	body := &hmmGraphBuilder{}
	bx := body.dynInput("bfloat16", m, 6)
	bv := body.dynInput("bfloat16", m, 5)
	bwq := body.dynInput("bfloat16", 8, 6)
	_ = body.dynInput("bool") // interleaved dynamic invariant slot
	bwv := body.dynInput("bfloat16", 5, 6)
	wqt := body.emit("aten.t.default", []*pb.OpArg{slotArg(bwq)}, nil, testSlotMeta("bfloat16", 6, 8), 0)
	wvt := body.emit("aten.t.default", []*pb.OpArg{slotArg(bwv)}, nil, testSlotMeta("bfloat16", 6, 5), 0)
	qMM := body.mm(bx, wqt, "bfloat16", m, 8, 1)
	vMM := body.mm(bx, wvt, "bfloat16", m, 5, 2)
	vNext := vMM
	if !escapeM1 {
		qMM = body.emit("aten.silu.default", []*pb.OpArg{slotArg(qMM)}, nil, testSlotMeta("bfloat16", m, 8), 0)
		vNext = body.emit("aten.copy_.default", []*pb.OpArg{slotArg(bv), slotArg(vMM)}, nil, vMeta, 0)
	}
	bodyReq := body.build(bx, vNext)
	if escapeM1 {
		bodyReq.OutputSlots = []uint32{bx, qMM}
	}
	condSub := &pb.FunctionSubgraph{
		NumInputs:   5,
		OutputSlots: []uint32{3},
		SlotMeta:    []*pb.SlotMeta{xMeta, vMeta, wqMeta, boolMeta, wvMeta},
	}
	bodySub := &pb.FunctionSubgraph{
		NumInputs: 5, Ops: bodyReq.GetOps(), OutputSlots: bodyReq.GetOutputSlots(), SlotMeta: bodyReq.GetSlotMeta(),
	}
	// Outer slots: 0=x, 1=vCache, 2=flag (dynamic); 3=wq(101), 4=wv(102) (bound); 5..6=loop outputs.
	return &pb.DefineFunctionRequest{
		SessionId: "sess-hmm-wl", Name: "while_hmm", NumInputs: 3, BoundInputHandles: []uint64{101, 102},
		Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
			Cond: condSub, Body: bodySub, CarriedSlots: []uint32{0, 1}, InvariantSlots: []uint32{3, 2, 4},
		}}},
		OutputSlots: []uint32{5, 6},
		SlotMeta:    []*pb.SlotMeta{xMeta, vMeta, boolMeta, wqMeta, wvMeta, xMeta, vMeta},
		Provenance:  &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}, {}}},
	}
}

func TestRewriteHorizontalMM_WhileLoopSubgraphs(t *testing.T) {
	t.Run("fuses_invariant_bound_weights_on_cuda_and_tpu", func(t *testing.T) {
		for _, m := range []int64{1, 4} {
			req := makeWhileLoopHMMReq(m, false)
			orig := proto.CloneOf(req)
			wantOuterOps := []string{"aten.cat.default", "aten.t.default", ""}
			wantBodyOps := []string{"aten.mm.default", "aten.split_with_sizes.default", "aten.silu.default", "aten.copy_.default"}
			if m > 1 {
				wantBodyOps = []string{"aten.mm.default", "aten.split_with_sizes.default", "aten.contiguous.default", "aten.contiguous.default", "aten.silu.default", "aten.copy_.default"}
			}
			for _, dev := range []string{"cuda:0", "tpu:0"} {
				got, summary := rewriteDefineFunctionForDevice(req, dev)
				if !proto.Equal(req, orig) {
					t.Fatalf("m=%d dev=%s mutated caller request", m, dev)
				}
				if ruleCount(summary, horizontalMMRuleName) != 1 || ruleCount(summary, whileLoopLICMRuleName) != 2 || (dev == "cuda:0" && len(summary) != 2) {
					t.Fatalf("m=%d dev=%s summary=%v, want %s=1 %s=2", m, dev, summary, horizontalMMRuleName, whileLoopLICMRuleName)
				}
				if gotOuter := opNamesOf(got); !slices.Equal(gotOuter, wantOuterOps) || got.GetOps()[0].GetProvenanceId() != 1 {
					t.Fatalf("m=%d dev=%s outer ops=%v (prov=%d), want %v (prov=1)", m, dev, gotOuter, got.GetOps()[0].GetProvenanceId(), wantOuterOps)
				}
				wl := got.GetOps()[2].GetWhileLoop()
				if wl == nil || !slices.Equal(wl.GetInvariantSlots(), []uint32{2, 6}) {
					t.Fatalf("m=%d dev=%s invariant_slots=%v, want [2 6]", m, dev, wl.GetInvariantSlots())
				}
				gotBody := wl.GetBody()
				gotOps := opNamesOf(&pb.DefineFunctionRequest{Ops: gotBody.GetOps()})
				if !slices.Equal(gotOps, wantBodyOps) {
					t.Fatalf("m=%d dev=%s body ops=%v, want %v", m, dev, gotOps, wantBodyOps)
				}
				if _, ok := newSSAGraph(got); !ok {
					t.Fatalf("m=%d dev=%s rewritten outer graph failed SSA validation", m, dev)
				}
				// Evaluate hoisted outer ops and pass result into gotBody to verify numerical equivalence.
				origBody := orig.GetOps()[0].GetWhileLoop().GetBody()
				asReq := func(s *pb.FunctionSubgraph) *pb.DefineFunctionRequest {
					return &pb.DefineFunctionRequest{NumInputs: s.GetNumInputs(), Ops: s.GetOps(), OutputSlots: s.GetOutputSlots(), SlotMeta: s.GetSlotMeta()}
				}
				xIn, vIn, wqIn, flagIn, wvIn := makeTestTensor(1, m, 6), makeTestTensor(2, m, 5), makeTestTensor(3, 8, 6), makeTestTensor(4), makeTestTensor(5, 5, 6)
				hoisted := evalTestGraph(t, &pb.DefineFunctionRequest{
					NumInputs: got.GetNumInputs(), BoundInputHandles: got.GetBoundInputHandles(),
					Ops: got.GetOps()[:2], OutputSlots: []uint32{6}, SlotMeta: got.GetSlotMeta()[:7],
				}, []testTensor{xIn, vIn, flagIn, wqIn, wvIn})
				origOut := evalTestGraph(t, asReq(origBody), []testTensor{xIn, vIn, wqIn, flagIn, wvIn})
				gotOut := evalTestGraph(t, asReq(gotBody), []testTensor{xIn, vIn, flagIn, hoisted[0]})
				for i := range origOut {
					if !slices.Equal(origOut[i].shape, gotOut[i].shape) || !slices.Equal(origOut[i].data, gotOut[i].data) {
						t.Fatalf("m=%d dev=%s output[%d] mismatch: got %v, want %v", m, dev, i, gotOut[i], origOut[i])
					}
				}
			}
			_, cpuSummary := rewriteDefineFunctionForDevice(req, "cpu")
			if ruleCount(cpuSummary, horizontalMMRuleName) != 0 || ruleCount(cpuSummary, whileLoopLICMRuleName) != 2 {
				t.Fatalf("m=%d cpu summary=%v, want %s=0 %s=2", m, cpuSummary, horizontalMMRuleName, whileLoopLICMRuleName)
			}
		}
	})

	t.Run("nested_while_loop_propagates_bound_weights", func(t *testing.T) {
		innerReq := makeWhileLoopHMMReq(1, false)
		innerWL := innerReq.GetOps()[0].GetWhileLoop()
		// Wrap innerWL inside an outer WhileLoopOp forwarding bound slots 3 and 4 as invariants.
		outerMeta := innerReq.GetSlotMeta()
		midBody := &pb.FunctionSubgraph{
			NumInputs: 5,
			Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
				Cond: innerWL.GetCond(), Body: innerWL.GetBody(),
				CarriedSlots: []uint32{0, 1}, InvariantSlots: []uint32{2, 3, 4},
			}}},
			OutputSlots: []uint32{5, 6},
			SlotMeta:    []*pb.SlotMeta{outerMeta[0], outerMeta[1], outerMeta[3], outerMeta[2], outerMeta[4], outerMeta[0], outerMeta[1]},
		}
		nested := proto.CloneOf(innerReq)
		nested.Ops[0].WhileLoop.Body = midBody
		for _, dev := range []string{"cuda:0", "tpu:0"} {
			got, summary := rewriteDefineFunctionForDevice(nested, dev)
			if gotOuter := opNamesOf(got); !slices.Equal(gotOuter, []string{"aten.cat.default", "aten.t.default", ""}) {
				t.Fatalf("dev=%s nested outer ops=%v, want hoisted cat+t before outer WhileLoopOp", dev, gotOuter)
			}
			outerWL := got.GetOps()[2].GetWhileLoop()
			if outerWL == nil || len(outerWL.GetBody().GetOps()) != 1 {
				t.Fatalf("dev=%s outer body ops=%v, want single nested WhileLoopOp", dev, outerWL.GetBody().GetOps())
			}
			innerBody := outerWL.GetBody().GetOps()[0].GetWhileLoop().GetBody()
			innerOps := opNamesOf(&pb.DefineFunctionRequest{Ops: innerBody.GetOps()})
			if ruleCount(summary, horizontalMMRuleName) != 1 || slices.Index(innerOps, "aten.split_with_sizes.default") < 0 ||
				slices.Index(innerOps, "aten.cat.default") >= 0 || slices.Index(innerOps, "aten.t.default") >= 0 {
				t.Fatalf("dev=%s nested summary=%v inner ops=%v", dev, summary, innerOps)
			}
		}
	})

	t.Run("sound_rejections_inside_while_loop", func(t *testing.T) {
		rejectCases := []struct {
			name  string
			build func() *pb.DefineFunctionRequest
		}{
			{"carried_weights_initialized_from_bound_inputs", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				wl := req.Ops[0].WhileLoop
				wl.CarriedSlots, wl.InvariantSlots = []uint32{0, 1, 3, 4}, []uint32{2}
				// Reorder body/cond input slots so carried weights occupy slots 2 and 3.
				wqMeta, wvMeta, boolMeta := req.SlotMeta[3], req.SlotMeta[4], req.SlotMeta[2]
				wl.Cond.SlotMeta = []*pb.SlotMeta{req.SlotMeta[0], req.SlotMeta[1], wqMeta, wvMeta, boolMeta}
				wl.Cond.OutputSlots = []uint32{4}
				wl.Body.SlotMeta[3], wl.Body.SlotMeta[4] = wvMeta, boolMeta
				wl.Body.Ops[1].Args[0] = slotArg(3)
				wl.Body.OutputSlots = []uint32{0, wl.Body.OutputSlots[1], 2, 3}
				req.SlotMeta = append(req.SlotMeta, wqMeta, wvMeta)
				return req
			}},
			{"bound_handle_in_both_carried_and_invariant", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				wl := req.Ops[0].WhileLoop
				wl.CarriedSlots = append(wl.CarriedSlots, 3)
				wl.Cond.NumInputs, wl.Body.NumInputs = 6, 6
				wl.Cond.SlotMeta = slices.Insert(wl.Cond.SlotMeta, 2, req.SlotMeta[3])
				wl.Cond.OutputSlots = []uint32{4}
				wl.Body.SlotMeta = slices.Insert(wl.Body.SlotMeta, 2, req.SlotMeta[3])
				for _, op := range wl.Body.Ops {
					visitOpValueSlots(op, func(s *uint32) bool {
						if *s >= 2 {
							*s++
						}
						return true
					})
				}
				wl.Body.OutputSlots = []uint32{0, wl.Body.OutputSlots[1] + 1, 2}
				req.SlotMeta = append(req.SlotMeta, req.SlotMeta[3])
				return req
			}},
			{"outer_mutation_of_bound_weight", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				req.Ops = append([]*pb.FunctionOp{{Op: "aten.zero_.default", Args: []*pb.OpArg{slotArg(3)}}}, req.Ops...)
				req.SlotMeta = slices.Insert(req.SlotMeta, 5, req.SlotMeta[3])
				req.OutputSlots = []uint32{6, 7}
				return req
			}},
			{"body_mutation_of_duplicate_invariant_slot", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				wl := req.Ops[0].WhileLoop
				wl.InvariantSlots = append(wl.InvariantSlots, 3)
				wl.Cond.NumInputs, wl.Body.NumInputs = 6, 6
				wl.Cond.SlotMeta = append(wl.Cond.SlotMeta, req.SlotMeta[3])
				wl.Body.SlotMeta = slices.Insert(wl.Body.SlotMeta, 5, req.SlotMeta[3])
				for _, op := range wl.Body.Ops {
					visitOpValueSlots(op, func(s *uint32) bool {
						if *s >= 5 {
							*s++
						}
						return true
					})
				}
				wl.Body.Ops = append(wl.Body.Ops, &pb.FunctionOp{Op: "aten.zero_.default", Args: []*pb.OpArg{slotArg(5)}})
				wl.Body.SlotMeta = append(wl.Body.SlotMeta, req.SlotMeta[3])
				wl.Body.OutputSlots[1]++
				return req
			}},
			{"cond_mutation_of_invariant_bound_weight", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				cond := req.Ops[0].WhileLoop.Cond
				cond.Ops = []*pb.FunctionOp{{Op: "aten.zero_.default", Args: []*pb.OpArg{slotArg(2)}}}
				cond.SlotMeta = append(cond.SlotMeta, req.SlotMeta[3])
				return req
			}},
			{"m1_escaping_mm_output_in_body_output_slots", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(1, true)
				req.SlotMeta[6] = testSlotMeta("bfloat16", 1, 8)
				return req
			}},
		}
		for _, tc := range rejectCases {
			t.Run(tc.name, func(t *testing.T) {
				req := tc.build()
				if _, ok := newSSAGraph(req); !ok {
					t.Fatalf("test fixture %q is not a valid SSA graph", tc.name)
				}
				for _, dev := range []string{"cuda:0", "tpu:0"} {
					_, summary := rewriteDefineFunctionForDevice(req, dev)
					if ruleCount(summary, horizontalMMRuleName) != 0 {
						t.Fatalf("dev=%s expected no %s rewrite, got summary=%v", dev, horizontalMMRuleName, summary)
					}
				}
			})
		}

		oversizedCases := []struct {
			name  string
			build func() *pb.DefineFunctionRequest
		}{
			{"outer_without_slot_meta_oversized_unpack", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				req.SlotMeta = nil
				splitOp := &pb.FunctionOp{Op: "aten.split.Tensor", Args: []*pb.OpArg{slotArg(3), intArg(1)}, UnpackOutputs: 1 << 30}
				req.Ops = append([]*pb.FunctionOp{splitOp}, req.Ops...)
				req.OutputSlots = []uint32{5 + (1 << 30), 6 + (1 << 30)}
				return req
			}},
			{"cond_oversized_unpack_fails_closed", func() *pb.DefineFunctionRequest {
				req := makeWhileLoopHMMReq(4, false)
				cond := req.Ops[0].WhileLoop.Cond
				cond.SlotMeta = nil
				cond.Ops = []*pb.FunctionOp{{Op: "aten.split.Tensor", Args: []*pb.OpArg{slotArg(2), intArg(1)}, UnpackOutputs: 1 << 30}}
				return req
			}},
		}
		for _, tc := range oversizedCases {
			t.Run(tc.name, func(t *testing.T) {
				req := tc.build()
				orig := proto.CloneOf(req)
				if got, n := rewriteDefineFunction(req, "cuda:0"); n != 0 || got != req || !proto.Equal(got, orig) {
					t.Fatalf("expected fail-closed no rewrite, got n=%d", n)
				}
			})
		}
	})
}
