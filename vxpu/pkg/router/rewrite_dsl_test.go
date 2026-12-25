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
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

var dslDtypes = map[string]string{
	"bf16": "bfloat16", "bfloat16": "bfloat16", "f16": "float16", "fp16": "float16", "float16": "float16",
	"f32": "float32", "fp32": "float32", "float32": "float32", "f64": "float64", "fp64": "float64", "float64": "float64",
	"i8": "int8", "int8": "int8", "u8": "uint8", "uint8": "uint8",
	"i32": "int32", "int32": "int32", "i64": "int64", "int64": "int64", "bool": "bool",
	"fp8": "float8_e4m3fn", "float8_e4m3fn": "float8_e4m3fn", "e8m0": "float8_e8m0fnu", "float8_e8m0fnu": "float8_e8m0fnu",
}

type dslParser struct {
	req        pb.DefineFunctionRequest
	slots      map[string]uint32
	nextHandle uint64
	err        error
}

func (p *dslParser) failf(format string, args ...any) {
	if p.err == nil {
		p.err = fmt.Errorf(format, args...)
	}
}

func splitTopLevel(s string) []string {
	var parts []string
	depth, inQ, start := 0, false, 0
	for i := range len(s) {
		switch c := s[i]; {
		case c == '"':
			inQ = !inQ
		case !inQ && (c == '(' || c == '['):
			depth++
		case !inQ && (c == ')' || c == ']'):
			depth--
		case !inQ && depth == 0 && c == ',':
			if part := strings.TrimSpace(s[start:i]); part != "" {
				parts = append(parts, part)
			}
			start = i + 1
		}
	}
	if tail := strings.TrimSpace(s[start:]); tail != "" {
		parts = append(parts, tail)
	}
	return parts
}

func (p *dslParser) bind(decl string) {
	name, typeStr, ok := strings.Cut(decl, ":")
	if !ok {
		p.failf("DSL expected '%%name: dtype[shape]', got %q", decl)
		return
	}
	dtStr, shapePart, hasShape := strings.Cut(strings.TrimSpace(typeStr), "[")
	dt := strings.TrimSpace(dtStr)
	if canon, ok := dslDtypes[dt]; ok {
		dt = canon
	}
	var shape []int64
	if hasShape {
		inner, ok := strings.CutSuffix(strings.TrimSpace(shapePart), "]")
		if !ok {
			p.failf("DSL unclosed shape in %q", typeStr)
			return
		}
		for _, d := range splitTopLevel(inner) {
			v, err := strconv.ParseInt(d, 10, 64)
			if err != nil || v < 0 {
				p.failf("DSL bad dim %q in %q", d, typeStr)
				return
			}
			shape = append(shape, v)
		}
	}
	slot := uint32(len(p.req.SlotMeta))
	p.req.SlotMeta = append(p.req.SlotMeta, &pb.SlotMeta{Dtype: dt, Shape: shape})
	if name = strings.TrimSpace(name); name == "_" {
		return
	}
	if _, dup := p.slots[name]; dup || !strings.HasPrefix(name, "%") {
		p.failf("DSL invalid or duplicate slot %q", name)
		return
	}
	p.slots[name] = slot
}

func (p *dslParser) parseArg(tok string) *pb.OpArg {
	tok = strings.TrimSpace(tok)
	switch {
	case strings.HasPrefix(tok, "%"):
		if s, ok := p.slots[tok]; ok {
			return opSlotArg(s)
		}
		p.failf("DSL unknown slot %q", tok)
	case (strings.HasPrefix(tok, "[") && strings.HasSuffix(tok, "]")) ||
		(strings.HasPrefix(tok, "(") && strings.HasSuffix(tok, ")")):
		parts := splitTopLevel(tok[1 : len(tok)-1])
		items := make([]*pb.OpArg, len(parts))
		for i, item := range parts {
			items[i] = p.parseArg(item)
		}
		return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items, IsTuple: tok[0] == '('}}}
	case len(tok) >= 2 && strings.HasPrefix(tok, `"`) && strings.HasSuffix(tok, `"`):
		return &pb.OpArg{Kind: &pb.OpArg_StringVal{StringVal: tok[1 : len(tok)-1]}}
	case tok == "true" || tok == "True" || tok == "false" || tok == "False":
		return boolArg(tok == "true" || tok == "True")
	case tok == "none" || tok == "None":
		return noneArg()
	default:
		if dt, ok := dslDtypes[tok]; ok {
			return dtypeArg(dt)
		}
		if iv, err := strconv.ParseInt(tok, 10, 64); err == nil {
			return intArg(iv)
		}
		if fv, err := strconv.ParseFloat(tok, 64); err == nil {
			return fltArg(fv)
		}
		p.failf("DSL unsupported arg %q", tok)
	}
	return nil
}

func (p *dslParser) parseInput(line string) {
	if len(p.req.Ops) > 0 {
		p.failf("DSL input after op: %q", line)
		return
	}
	if rest, ok := strings.CutPrefix(line, "bound "); ok {
		p.req.BoundInputHandles = append(p.req.BoundInputHandles, p.nextHandle)
		p.nextHandle++
		p.bind(rest)
		return
	}
	if len(p.req.BoundInputHandles) > 0 {
		p.failf("DSL dynamic input %q must precede bound inputs", line)
		return
	}
	p.req.NumInputs++
	p.bind(line)
}

func (p *dslParser) parseOp(lhs, rhs string) {
	opName, rest, ok := strings.Cut(strings.TrimSpace(rhs), "(")
	argStr, closed := strings.CutSuffix(rest, ")")
	if !ok || !closed {
		p.failf("DSL malformed op call %q", rhs)
		return
	}
	op := &pb.FunctionOp{Op: strings.TrimSpace(opName)}
	for _, tok := range splitTopLevel(argStr) {
		if k, v, ok := strings.Cut(tok, "="); ok && !strings.ContainsAny(k, `%[( "`) {
			op.Kwargs = append(op.Kwargs, kwArg(strings.TrimSpace(k), p.parseArg(v)))
		} else {
			op.Args = append(op.Args, p.parseArg(tok))
		}
	}
	outDecls := splitTopLevel(strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(lhs), "("), ")"))
	if len(outDecls) > 1 {
		op.UnpackOutputs = uint32(len(outDecls))
	}
	p.req.Ops = append(p.req.Ops, op)
	for _, d := range outDecls {
		p.bind(d)
	}
}

func parseATenGraphErr(src string) (*pb.DefineFunctionRequest, error) {
	p := &dslParser{req: pb.DefineFunctionRequest{SessionId: "sess-dsl", Name: "dsl_test"}, slots: map[string]uint32{}, nextHandle: 1}
	for raw := range strings.Lines(src) {
		line, _, _ := strings.Cut(raw, "#")
		line, _, _ = strings.Cut(line, "//")
		if line = strings.TrimSpace(line); line == "" {
			continue
		}
		if rest, ok := strings.CutPrefix(line, "return "); ok {
			for _, tok := range splitTopLevel(rest) {
				if slot, ok := argSlot(p.parseArg(tok)); ok {
					p.req.OutputSlots = append(p.req.OutputSlots, slot)
				} else {
					p.failf("DSL return %q must be a slot", tok)
				}
			}
		} else if lhs, rhs, ok := strings.Cut(line, "="); ok {
			p.parseOp(lhs, rhs)
		} else {
			p.parseInput(line)
		}
		if p.err != nil {
			return nil, p.err
		}
	}
	return &p.req, nil
}

// parseATenGraph parses a compact ATen-text program into a DefineFunctionRequest.
func parseATenGraph(t *testing.T, src string) *pb.DefineFunctionRequest {
	t.Helper()
	req, err := parseATenGraphErr(src)
	if err != nil {
		t.Fatal(err)
	}
	return req
}

type rewriteFuzzOptions struct {
	// Seeds is the number of randomized input trials to evaluate. Zero selects 8.
	Seeds int
	// Tol is the maximum allowed elementwise difference. Zero selects 1e-10.
	Tol float64
}

func assertNamedRuleEquiv(t *testing.T, ruleName, src string, wantApplied uint32, opts ...rewriteFuzzOptions) *pb.DefineFunctionRequest {
	t.Helper()
	for _, r := range defaultRewriteRules {
		if r.name == ruleName {
			return assertRewriteRuleEquiv(t, r, src, wantApplied, opts...)
		}
	}
	t.Fatalf("unknown rewrite rule %q", ruleName)
	return nil
}

// assertRewriteRuleEquiv parses src, applies only rule, asserts applied_count,
// and checks numerical equivalence across randomized tensor inputs.
func assertRewriteRuleEquiv(t *testing.T, rule ssaRewriteRule, src string, wantApplied uint32, opts ...rewriteFuzzOptions) *pb.DefineFunctionRequest {
	t.Helper()
	if rule.match == nil && rule.matchBounded != nil {
		mb := rule.matchBounded
		rule.match = func(g *ssaGraph, n *ssaNode) *ssaRewrite { return mb(g, n, 0, false) }
	}
	seeds, tol := 8, 1e-10
	if len(opts) > 0 && opts[0].Seeds > 0 {
		seeds = opts[0].Seeds
	}
	if len(opts) > 0 && opts[0].Tol > 0 {
		tol = opts[0].Tol
	}
	req := parseATenGraph(t, src)
	orig := proto.CloneOf(req)
	got, summary := rewriteDefineFunctionWithRuleSummary(req, []ssaRewriteRule{rule})
	if !proto.Equal(req, orig) {
		t.Fatalf("rule %q mutated caller request", rule.name)
	}
	if wantApplied == 0 && (len(summary) != 0 || got != req) {
		t.Fatalf("rule %q summary=%v, want 0 rewrites", rule.name, summary)
	}
	if wantApplied > 0 && (len(summary) != 1 || summary[0].GetRule() != rule.name || summary[0].GetAppliedCount() != wantApplied) {
		t.Fatalf("rule %q summary=%v, want [{%s %d}]", rule.name, summary, rule.name, wantApplied)
	}
	totalInputs := int(req.GetNumInputs()) + len(req.GetBoundInputHandles())
	for seed := range seeds {
		rng := rand.New(rand.NewPCG(uint64(seed+1), 0x9e3779b97f4a7c15))
		inputs := make([]testTensor, totalInputs)
		for i := range inputs {
			meta, n := req.GetSlotMeta()[i], int64(1)
			for _, d := range meta.GetShape() {
				if d > 0 && n > math.MaxInt64/d {
					t.Fatalf("input[%d] shape %v overflows element count", i, meta.GetShape())
				}
				n *= d
			}
			data := make([]float64, n)
			for j := range data {
				switch meta.GetDtype() {
				case "bool":
					data[j] = float64(rng.IntN(2))
				case "int32", "int64":
					data[j] = float64(rng.IntN(4))
				default:
					data[j] = rng.Float64()*3.0 - 1.5
				}
			}
			inputs[i] = testTensor{shape: slices.Clone(meta.GetShape()), data: data}
		}
		assertGraphEquivTol(t, orig, got, inputs, tol)
	}
	return got
}

func TestRewriteDSL_HorizontalMMAndAddMM(t *testing.T) {
	gotMM := assertNamedRuleEquiv(t, horizontalMMRuleName, `
		%x: bf16[2, 4, 6]
		bound %wq: bf16[8, 6]
		bound %wk: bf16[4, 6]
		%xq: bf16[8, 6] = aten.view.default(%x, [8, 6])
		%wqt: bf16[6, 8] = aten.t.default(%wq)
		%q: bf16[8, 8] = aten.mm.default(%xq, %wqt)
		%q3: bf16[2, 4, 8] = aten.view.default(%q, [2, 4, 8])
		%xk: bf16[8, 6] = aten.reshape.default(%x, [8, 6])
		%wkt: bf16[6, 4] = aten.transpose.int(%wk, 0, 1)
		%k: bf16[8, 4] = aten.mm.default(%xk, %wkt)
		return %q3, %k
	`, 1)
	if !slices.Contains(opNamesOf(gotMM), "aten.split_with_sizes.default") {
		t.Fatalf("unexpected horizontal_mm ops: %v", opNamesOf(gotMM))
	}
	gotAddMM := assertNamedRuleEquiv(t, horizontalMMRuleName, `
		%x: bf16[4, 6]
		bound %wq: bf16[8, 6]
		bound %wk: bf16[4, 6]
		bound %bq: bf16[8]
		bound %bk: bf16[4]
		%wqt: bf16[6, 8] = aten.t.default(%wq)
		%q: bf16[4, 8] = aten.addmm.default(%bq, %x, %wqt, beta=1, alpha=1.0)
		%wkt: bf16[6, 4] = aten.t.default(%wk)
		%k: bf16[4, 4] = aten.addmm.default(%bk, %x, %wkt)
		return %q, %k
	`, 1)
	if !slices.Contains(opNamesOf(gotAddMM), "aten.addmm.default") || !slices.Contains(opNamesOf(gotAddMM), "aten.split_with_sizes.default") {
		t.Fatalf("unexpected addmm fusion ops: %v", opNamesOf(gotAddMM))
	}
	// Dynamic weights do not fuse. This graph also exercises multi-output unpacking.
	assertNamedRuleEquiv(t, horizontalMMRuleName, `
		%x: bf16[4, 6]
		%ws: bf16[6, 13]
		%w0: bf16[6, 8], %w1: bf16[6, 5] = aten.split_with_sizes.default(%ws, [8, 5], 1)
		%y0: bf16[4, 8] = aten.mm.default(%x, %w0)
		%y1: bf16[4, 5] = aten.mm.default(%x, %w1)
		return %y0, %y1
	`, 0)
}

func TestRewriteDSL_SingleRuleIsolationAndErrors(t *testing.T) {
	combined := `
		%x: bf16[4, 6]
		%res: bf16[4, 6]
		%nw: bf16[6]
		bound %w0: bf16[8, 6]
		bound %w1: bf16[5, 6]
		%h: bf16[4, 6] = aten.add.Tensor(%x, %res)
		%n: bf16[4, 6] = aten.rms_norm.default(%h, [6], weight=%nw, eps=1e-6)
		%w0t: bf16[6, 8] = aten.t.default(%w0)
		%w1t: bf16[6, 5] = aten.t.default(%w1)
		%y0: bf16[4, 8] = aten.mm.default(%n, %w0t)
		%y1: bf16[4, 5] = aten.mm.default(%n, %w1t)
		return %y0, %y1, %h
	`
	if got := assertNamedRuleEquiv(t, horizontalMMRuleName, combined, 1); slices.Contains(opNamesOf(got), fusedAddRMSNormWorkerOp) {
		t.Fatalf("horizontal_mm leaked into rms_norm: %v", opNamesOf(got))
	}
	if got := assertNamedRuleEquiv(t, fusedAddRMSNormRuleName, combined, 1); slices.Contains(opNamesOf(got), "aten.split_with_sizes.default") {
		t.Fatalf("fused_add_rmsnorm leaked into horizontal_mm: %v", opNamesOf(got))
	}
	for _, bad := range []string{
		`%x: bf16[-2, 4]
		return %x`,
		`%x: bf16[2, 4]
		%y: bf16[2, 4] = aten.relu.default(%x, ")
		return %y`,
	} {
		if _, err := parseATenGraphErr(bad); err == nil {
			t.Fatalf("expected parse error for %q", bad)
		}
	}
}
