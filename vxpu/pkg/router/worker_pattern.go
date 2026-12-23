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

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// patKind selects the matching combinator for an ssaPattern node.
type patKind uint8

const (
	patKindSlot patKind = iota
	patKindOp
	patKindPeel
	patKindCast
	patKindAny
	patKindSeq
	patKindArg
)

// patArgKind selects the scalar, dtype, or None rule for patKindArg.
type patArgKind uint8

const (
	patArgInt patArgKind = iota
	patArgBool
	patArgNum
	patArgDtype
	patArgNone
)

// patMissing controls whether patKindArg accepts omitted or NoneVal arguments.
type patMissing uint8

const (
	patRequired patMissing = iota
	patAllowOmitted
	patAllowNone
)

type patKwarg struct {
	// name is the optional keyword argument name matched on the FunctionOp.
	name string
	// pat matches the keyword argument value when present.
	pat ssaPattern
}

// ssaPattern is an inspectable data tree describing an SSA subgraph pattern.
type ssaPattern struct {
	// kind selects the matching combinator for this pattern node.
	kind patKind
	// capture names the bound slot, node, or argument in patEnv. Reusing a name asserts equality.
	capture string
	// opName is the expected FunctionOp.Op for patKindOp.
	opName string
	// unpack is the expected FunctionOp.UnpackOutputs for patKindOp.
	unpack uint32
	// params lists parameter names for positional and keyword binding in patKindOp.
	params []string
	// args holds child patterns for patKindOp operands or patKindSeq elements.
	args []ssaPattern
	// kwargs holds optional keyword-only argument patterns for patKindOp when params is empty.
	kwargs []patKwarg
	// commutative allows a 2-argument patKindOp to match its operands in either order.
	commutative bool
	// peel specifies transparent ops stripped by patKindPeel.
	peel ssaPeelMode
	// inner is the wrapped child pattern for patKindPeel and patKindCast.
	inner *ssaPattern
	// alts holds candidate branches tried in order by patKindAny.
	alts []ssaPattern
	// argKind selects the scalar, dtype, or None rule for patKindArg.
	argKind patArgKind
	// missing controls whether patKindArg accepts omitted or NoneVal arguments.
	missing patMissing
	// argEq constrains a matched patKindArg value to an int64, bool, or float64 when non-nil.
	argEq any
}

func patSlot(name string) ssaPattern { return ssaPattern{kind: patKindSlot, capture: name} }
func patOp(opName string, args ...ssaPattern) ssaPattern {
	return ssaPattern{kind: patKindOp, opName: opName, args: args}
}
func patOpNamed(opName string, params []string, args ...ssaPattern) ssaPattern {
	return ssaPattern{kind: patKindOp, opName: opName, params: params, args: args}
}
func patPeel(mode ssaPeelMode, inner ssaPattern) ssaPattern {
	return ssaPattern{kind: patKindPeel, peel: mode, inner: &inner}
}
func patAlias(inner ssaPattern) ssaPattern    { return patPeel(peelAliases, inner) }
func patPureCast(inner ssaPattern) ssaPattern { return ssaPattern{kind: patKindCast, inner: &inner} }
func patAny(alts ...ssaPattern) ssaPattern    { return ssaPattern{kind: patKindAny, alts: alts} }
func patSeq(elems ...ssaPattern) ssaPattern   { return ssaPattern{kind: patKindSeq, args: elems} }
func patInt(name string) ssaPattern {
	return ssaPattern{kind: patKindArg, capture: name, argKind: patArgInt}
}
func patBool(name string) ssaPattern {
	return ssaPattern{kind: patKindArg, capture: name, argKind: patArgBool}
}
func patBoolEq(v bool) ssaPattern { return ssaPattern{kind: patKindArg, argKind: patArgBool, argEq: v} }
func patNum(name string) ssaPattern {
	return ssaPattern{kind: patKindArg, capture: name, argKind: patArgNum}
}
func patNumEq(v float64) ssaPattern {
	return ssaPattern{kind: patKindArg, argKind: patArgNum, argEq: v}
}
func patDtype(name string) ssaPattern {
	return ssaPattern{kind: patKindArg, capture: name, argKind: patArgDtype}
}
func patNone() ssaPattern { return ssaPattern{kind: patKindArg, argKind: patArgNone} }

func (p ssaPattern) as(name string) ssaPattern      { p.capture = name; return p }
func (p ssaPattern) withUnpack(n uint32) ssaPattern { p.unpack = n; return p }
func (p ssaPattern) commute() ssaPattern            { p.commutative = true; return p }
func (p ssaPattern) orOmitted() ssaPattern          { p.missing = patAllowOmitted; return p }
func (p ssaPattern) orNone() ssaPattern             { p.missing = patAllowNone; return p }
func (p ssaPattern) withOptionalKwarg(name string, pat ssaPattern) ssaPattern {
	p.kwargs = append(slices.Clone(p.kwargs), patKwarg{name: name, pat: pat})
	return p
}

type patBind[T any] struct {
	// name is the capture or unification variable name.
	name string
	// val is the bound value.
	val T
}

// patEnv holds named captures, unified shape/dtype variables, and matched SSA
// nodes collected during pattern matching. Because all binding slices are
// append-only, saving and restoring *e rolls back failed branches in O(1).
type patEnv struct {
	// slots maps capture names to SSA slot IDs.
	slots []patBind[uint32]
	// nodes maps capture names to matched SSA nodes.
	nodes []patBind[*ssaNode]
	// args maps capture names to matched OpArg values, using nil for an accepted omitted or None argument.
	args []patBind[*pb.OpArg]
	// dtypes maps dtype unification variables to tensor dtype names.
	dtypes []patBind[string]
	// dims maps dimension unification variables to non-negative tensor sizes.
	dims []patBind[int64]
	// shapes maps prefix unification variables to leading tensor dimension slices.
	shapes []patBind[[]int64]
	// matched holds all matched and peeled pure SSA nodes in match order.
	matched []*ssaNode
}

func patLookup[T any](list []patBind[T], name string) (T, bool) {
	for i := len(list) - 1; i >= 0; i-- {
		if list[i].name == name {
			return list[i].val, true
		}
	}
	var zero T
	return zero, false
}

func patBindEq[T comparable](list *[]patBind[T], name string, val T) bool {
	if name == "" {
		return true
	}
	if prev, ok := patLookup(*list, name); ok {
		return prev == val
	}
	*list = append(*list, patBind[T]{name: name, val: val})
	return true
}

func (e *patEnv) slot(name string) uint32              { v, _ := patLookup(e.slots, name); return v }
func (e *patEnv) node(name string) *ssaNode            { v, _ := patLookup(e.nodes, name); return v }
func (e *patEnv) arg(name string) *pb.OpArg            { v, _ := patLookup(e.args, name); return v }
func (e *patEnv) dim(name string) int64                { v, _ := patLookup(e.dims, name); return v }
func (e *patEnv) dtype(name string) string             { v, _ := patLookup(e.dtypes, name); return v }
func (e *patEnv) shape(name string) []int64            { v, _ := patLookup(e.shapes, name); return v }
func (e *patEnv) intVal(name string) (int64, bool)     { return argInt(e.arg(name)) }
func (e *patEnv) boolVal(name string) (bool, bool)     { return argBool(e.arg(name)) }
func (e *patEnv) floatVal(name string) (float64, bool) { return argNum(e.arg(name)) }
func (e *patEnv) bindDim(name string, val int64) bool {
	return val >= 0 && patBindEq(&e.dims, name, val)
}

func (e *patEnv) intOr(name string, def int64) int64 {
	if v, ok := e.intVal(name); ok {
		return v
	}
	return def
}

func (e *patEnv) dtypeArg(name string) (string, bool) {
	if a := e.arg(name); a != nil {
		return canonicalDtype(a.GetDtypeVal()), true
	}
	return "", false
}

func (e *patEnv) bindNode(name string, n *ssaNode) bool {
	return name == "" || (patBindEq(&e.nodes, name, n) && (len(n.outputs) != 1 || patBindEq(&e.slots, name, n.outputs[0])))
}

func (e *patEnv) bindArg(name string, arg *pb.OpArg) bool {
	if name == "" {
		return true
	}
	if prev, ok := patLookup(e.args, name); ok {
		return proto.Equal(prev, arg)
	}
	e.args = append(e.args, patBind[*pb.OpArg]{name: name, val: arg})
	return true
}

func (e *patEnv) unifyDtype(g *ssaGraph, name string, allowed map[string]bool, slots ...uint32) bool {
	for _, s := range slots {
		dt := g.meta(s).GetDtype()
		if dt == "" || (allowed != nil && !allowed[dt]) || !patBindEq(&e.dtypes, name, dt) {
			return false
		}
	}
	return true
}

func (e *patEnv) unifyShape(g *ssaGraph, dims []string, slots ...uint32) bool {
	return e.unifyShapeSpec(g, "", true, dims, slots...)
}

func (e *patEnv) unifyShapeSuffix(g *ssaGraph, leadName string, suffix []string, slots ...uint32) bool {
	return e.unifyShapeSpec(g, leadName, false, suffix, slots...)
}

func (e *patEnv) unifyShapeSpec(g *ssaGraph, leadName string, exact bool, suffix []string, slots ...uint32) bool {
	for _, s := range slots {
		m := g.meta(s)
		if m == nil {
			return false
		}
		sh := m.GetShape()
		if (exact && len(sh) != len(suffix)) || len(sh) < len(suffix) ||
			slices.ContainsFunc(sh, func(d int64) bool { return d < 0 }) {
			return false
		}
		prefix := sh[:len(sh)-len(suffix)]
		if leadName != "" {
			if prev, ok := patLookup(e.shapes, leadName); ok {
				if !slices.Equal(prev, prefix) {
					return false
				}
			} else {
				e.shapes = append(e.shapes, patBind[[]int64]{name: leadName, val: prefix})
			}
		}
		for i, name := range suffix {
			if name != "_" && !patBindEq(&e.dims, name, sh[len(prefix)+i]) {
				return false
			}
		}
	}
	return true
}

// matchPattern matches pat rooted at root with continuation-passing backtracking
// and invokes check when a structural match succeeds.
func matchPattern(g *ssaGraph, root *ssaNode, pat *ssaPattern, check func(*patEnv) bool) (*patEnv, bool) {
	var env patEnv
	if !env.matchNode(g, root, root, pat, check) {
		return nil, false
	}
	return &env, true
}

func (e *patEnv) matchNode(g *ssaGraph, node, at *ssaNode, pat *ssaPattern, check func(*patEnv) bool) bool {
	if check == nil {
		check = func(*patEnv) bool { return true }
	}
	snap := *e
	if g.noBarrierBetween(node, at) && e.execNode(g, node, at, pat, check) {
		return true
	}
	*e = snap
	return false
}

func (e *patEnv) execNode(g *ssaGraph, n, at *ssaNode, p *ssaPattern, cont func(*patEnv) bool) bool {
	switch p.kind {
	case patKindOp:
		return e.execOpNode(g, n, at, p, cont)
	case patKindCast:
		src, ok := parsePureCast(n.op)
		if n.op.GetUnpackOutputs() != 0 || !ok || !sameValidShape(g.meta(src), g.meta(n.outputs[0]), false) || !e.bindNode(p.capture, n) {
			return false
		}
		e.matched = append(e.matched, n)
		return e.execArg(g, opSlotArg(src), at, p.inner, cont)
	case patKindAny:
		if !e.bindNode(p.capture, n) {
			return false
		}
		for i := range p.alts {
			snap := *e
			if e.execNode(g, n, at, &p.alts[i], cont) {
				return true
			}
			*e = snap
		}
	}
	return false
}

func bindPatternOp(op *pb.FunctionOp, p *ssaPattern) (args []*pb.OpArg, kwPats []ssaPattern, kwVals []*pb.OpArg, ok bool) {
	if len(p.params) > 0 {
		if len(p.kwargs) > 0 {
			return nil, nil, nil, false
		}
		bound, okB := bindOp(op, p.opName, p.unpack, p.params...)
		return bound, nil, nil, okB && len(bound) == len(p.args)
	}
	if op.GetOp() != p.opName || op.GetUnpackOutputs() != p.unpack || len(op.GetArgs()) != len(p.args) ||
		slices.ContainsFunc(op.GetArgs(), func(a *pb.OpArg) bool { return a == nil || a.GetKind() == nil }) {
		return nil, nil, nil, false
	}
	if len(op.GetKwargs()) == 0 {
		return op.GetArgs(), nil, nil, true
	}
	seen := make([]bool, len(p.kwargs))
	for _, kw := range op.GetKwargs() {
		idx := slices.IndexFunc(p.kwargs, func(k patKwarg) bool { return k.name == kw.GetName() })
		if idx < 0 || seen[idx] || kw.GetValue() == nil || kw.GetValue().GetKind() == nil {
			return nil, nil, nil, false
		}
		seen[idx] = true
		kwPats = append(kwPats, p.kwargs[idx].pat)
		kwVals = append(kwVals, kw.GetValue())
	}
	return op.GetArgs(), kwPats, kwVals, true
}

func (e *patEnv) execOpNode(g *ssaGraph, n, at *ssaNode, p *ssaPattern, cont func(*patEnv) bool) bool {
	bound, kwPats, kwVals, ok := bindPatternOp(n.op, p)
	if !ok || !e.bindNode(p.capture, n) {
		return false
	}
	e.matched = append(e.matched, n)
	afterArgs := cont
	if len(kwVals) > 0 {
		afterArgs = func(e *patEnv) bool { return e.execArgs(g, kwPats, kwVals, at, cont) }
	}
	if p.commutative && len(p.args) == 2 {
		snap := *e
		if e.execArgs(g, p.args, bound, at, afterArgs) {
			return true
		}
		*e = snap
		return e.execArgs(g, p.args, []*pb.OpArg{bound[1], bound[0]}, at, afterArgs)
	}
	return e.execArgs(g, p.args, bound, at, afterArgs)
}

func (e *patEnv) execArgs(g *ssaGraph, pats []ssaPattern, args []*pb.OpArg, at *ssaNode, cont func(*patEnv) bool) bool {
	if len(pats) == 0 {
		return cont(e)
	}
	return e.execArg(g, args[0], at, &pats[0], func(e *patEnv) bool {
		return e.execArgs(g, pats[1:], args[1:], at, cont)
	})
}

func (e *patEnv) execArg(g *ssaGraph, arg *pb.OpArg, at *ssaNode, p *ssaPattern, cont func(*patEnv) bool) bool {
	switch p.kind {
	case patKindSlot:
		s, ok := argSlot(arg)
		return ok && patBindEq(&e.slots, p.capture, s) && cont(e)
	case patKindOp, patKindCast:
		s, ok := argSlot(arg)
		if !ok {
			return false
		}
		prod := g.producer(s)
		return g.noBarrierBetween(prod, at) && e.execNode(g, prod, at, p, cont)
	case patKindPeel:
		s, ok := argSlot(arg)
		if !ok {
			return false
		}
		base, peeled := g.stripTransparent(s, at, p.peel)
		if !patBindEq(&e.slots, p.capture, base) {
			return false
		}
		e.matched = append(e.matched, peeled...)
		return e.execArg(g, opSlotArg(base), at, p.inner, cont)
	case patKindAny:
		before := len(e.matched)
		afterAlt := cont
		if p.capture != "" {
			afterAlt = func(e *patEnv) bool { return e.bindArgCapture(p.capture, arg, before) && cont(e) }
		}
		for i := range p.alts {
			snap := *e
			if e.execArg(g, arg, at, &p.alts[i], afterAlt) {
				return true
			}
			*e = snap
		}
	case patKindSeq:
		_, ok := arg.GetKind().(*pb.OpArg_SequenceVal)
		items := arg.GetSequenceVal().GetItems()
		return ok && len(items) == len(p.args) && e.execArgs(g, p.args, items, at, cont)
	case patKindArg:
		return e.execScalarArg(arg, p) && cont(e)
	}
	return false
}

func (e *patEnv) bindArgCapture(name string, arg *pb.OpArg, matchedBefore int) bool {
	if s, ok := argSlot(arg); ok {
		if !patBindEq(&e.slots, name, s) {
			return false
		}
		if len(e.matched) > matchedBefore && slices.Contains(e.matched[matchedBefore].outputs, s) {
			return patBindEq(&e.nodes, name, e.matched[matchedBefore])
		}
		return true
	}
	if isNoneArg(arg) {
		return e.bindArg(name, nil)
	}
	return e.bindArg(name, arg)
}

func (e *patEnv) execScalarArg(arg *pb.OpArg, p *ssaPattern) bool {
	if p.argKind == patArgNone || (p.missing == patAllowOmitted && arg == nil) || (p.missing == patAllowNone && isNoneArg(arg)) {
		return (p.argKind != patArgNone || isNoneArg(arg)) && e.bindArg(p.capture, nil)
	}
	var val any
	var ok bool
	switch p.argKind {
	case patArgInt:
		val, ok = argInt(arg)
	case patArgBool:
		val, ok = argBool(arg)
	case patArgNum:
		val, ok = argNum(arg)
	case patArgDtype:
		_, ok = arg.GetKind().(*pb.OpArg_DtypeVal)
	}
	return ok && (p.argEq == nil || p.argEq == val) && e.bindArg(p.capture, arg)
}

func argNum(arg *pb.OpArg) (float64, bool) {
	switch k := arg.GetKind().(type) {
	case *pb.OpArg_FloatVal:
		if !math.IsNaN(k.FloatVal) && !math.IsInf(k.FloatVal, 0) {
			return k.FloatVal, true
		}
	case *pb.OpArg_IntVal:
		if k.IntVal >= -(1<<53) && k.IntVal <= 1<<53 {
			return float64(k.IntVal), true
		}
	}
	return 0, false
}
