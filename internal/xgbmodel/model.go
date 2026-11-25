// Package xgbmodel parses XGBoost models stored in JSON or UBJSON format into a
// format-independent raw representation.
package xgbmodel

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/Fabianexe/xgoboost/internal/ubjson"
)

// Tree is a single XGBoost regression tree in XGBoost's own node numbering.
type Tree struct {
	LeftChildren    []int32
	RightChildren   []int32
	SplitIndices    []int32
	SplitConditions []float32 // threshold for internal nodes, leaf value for leaves
	DefaultLeft     []bool
	SplitType       []uint8 // 0 = numerical, 1 = categorical

	// Categorical splits: for node CategoriesNodes[i], the categories in
	// Categories[CategoriesSegments[i] : CategoriesSegments[i]+CategoriesSizes[i]]
	// go to the right child.
	Categories         []int64
	CategoriesNodes    []int64
	CategoriesSegments []int64
	CategoriesSizes    []int64
}

// Model is the raw, format-independent representation of an XGBoost model.
type Model struct {
	Version            [3]int
	Booster            string // "gbtree", "dart", or "gblinear"
	Objective          string
	BaseScores         []float32 // length 1 or NumGroup (as stored in learner_model_param, output space)
	NumFeature         int
	NumClass           int
	NumTarget          int
	NumParallelTree    int
	BoostedRounds      int
	Trees              []Tree
	TreeInfo           []int     // output group of every tree in Trees
	TreeWeights        []float32 // DART weight_drop (nil for gbtree)
	IterationIndptr    []int     // round r uses Trees[IterationIndptr[r] : IterationIndptr[r+1]]
	RawIterationIndptr []int     // round r uses PrimaryTrees[RawIterationIndptr[r] : RawIterationIndptr[r+1]]
	PrimaryTrees       []int     // index in Trees of the primary (g=0) tree for each physical tree
	LinearWeights      []float32 // gblinear weights: length (NumFeature + 1) * NumGroup
	FeatureNames       []string
	FeatureTypes       []string
	Attributes         map[string]string
}

// Parse detects the format (JSON or UBJSON) and parses the model.
func Parse(data []byte) (*Model, error) {
	trimmed := bytes.TrimLeft(data, " \t\r\n")
	if len(trimmed) == 0 {
		return nil, errors.New("xgbmodel: empty input")
	}
	if trimmed[0] != '{' {
		return nil, errors.New("xgbmodel: input is neither JSON nor UBJSON (expected '{')")
	}
	// UBJSON objects start with '{' followed by a type marker of the first key
	// length, or '$'/'#' container headers, or '}' (empty object). JSON objects
	// are followed by whitespace, '"' or '}'.
	if len(trimmed) > 1 {
		switch trimmed[1] {
		case 'i', 'U', 'I', 'l', 'L', '$', '#':
			return ParseUBJSON(data)
		}
	}
	return ParseJSON(data)
}

// ParseJSON parses an XGBoost JSON model.
func ParseJSON(data []byte) (*Model, error) {
	dec := json.NewDecoder(bytes.NewReader(sanitizeJSON(data)))
	dec.UseNumber()
	var root any
	if err := dec.Decode(&root); err != nil {
		return nil, fmt.Errorf("xgbmodel: invalid JSON: %w", err)
	}
	return fromGeneric(root)
}

// sanitizeJSON quotes bare NaN tokens emitted by XGBoost's C++ JSON writer for
// categorical split_conditions arrays so standard RFC 8259 decoders accept them.
func sanitizeJSON(data []byte) []byte {
	if !bytes.Contains(data, []byte("NaN")) {
		return data
	}
	out := make([]byte, 0, len(data)+64)
	inStr := false
	for i := 0; i < len(data); i++ {
		c := data[i]
		if c == '"' {
			bs := 0
			for j := i - 1; j >= 0 && data[j] == '\\'; j-- {
				bs++
			}
			if bs%2 == 0 {
				inStr = !inStr
			}
		}
		if !inStr && i+3 <= len(data) && string(data[i:i+3]) == "NaN" {
			out = append(out, `"NaN"`...)
			i += 2
			continue
		}
		out = append(out, c)
	}
	return out
}

// ParseUBJSON parses an XGBoost UBJSON model.
func ParseUBJSON(data []byte) (*Model, error) {
	root, err := ubjson.Decode(data)
	if err != nil {
		return nil, fmt.Errorf("xgbmodel: %w", err)
	}
	return fromGeneric(root)
}

type path []string

func (p path) String() string { return strings.Join(p, ".") }

func getObj(v any, p path) (map[string]any, error) {
	m, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("xgbmodel: %s: expected object, got %T", p, v)
	}
	return m, nil
}

func field(m map[string]any, p path, key string) (any, error) {
	v, ok := m[key]
	if !ok {
		return nil, fmt.Errorf("xgbmodel: missing field %s.%s", p, key)
	}
	return v, nil
}

func fieldObj(m map[string]any, p path, key string) (map[string]any, path, error) {
	v, err := field(m, p, key)
	if err != nil {
		return nil, nil, err
	}
	np := append(append(path{}, p...), key)
	o, err := getObj(v, np)
	return o, np, err
}

// scalarString returns the string representation of numbers and strings.
func scalarString(v any) (string, bool) {
	switch x := v.(type) {
	case string:
		return x, true
	case json.Number:
		return string(x), true
	case int64:
		return strconv.FormatInt(x, 10), true
	case float64:
		return strconv.FormatFloat(x, 'g', -1, 64), true
	}
	return "", false
}

func intParam(m map[string]any, p path, key string, def int) (int, error) {
	v, ok := m[key]
	if !ok {
		return def, nil
	}
	s, ok := scalarString(v)
	if !ok {
		return 0, fmt.Errorf("xgbmodel: %s.%s: expected number, got %T", p, key, v)
	}
	n, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil {
		return 0, fmt.Errorf("xgbmodel: %s.%s: %w", p, key, err)
	}
	return n, nil
}

// parseBaseScores handles "5E-1" (XGBoost < 3), "[5E-1]" (XGBoost >= 3),
// and vector base_score strings or arrays like "[0.2, 0.5, 0.3]".
func parseBaseScores(v any) ([]float32, error) {
	switch v.(type) {
	case []any, []float32, []float64:
		vals, err := toFloat32s(v, path{"base_score"})
		if err != nil {
			return nil, err
		}
		if len(vals) == 0 {
			return nil, errors.New("xgbmodel: base_score array is empty")
		}
		return vals, nil
	}
	s, ok := scalarString(v)
	if !ok {
		return nil, fmt.Errorf("xgbmodel: base_score: unexpected type %T", v)
	}
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "[")
	s = strings.TrimSuffix(s, "]")
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, errors.New("xgbmodel: base_score is empty")
	}
	parts := strings.Split(s, ",")
	out := make([]float32, 0, len(parts))
	for _, part := range parts {
		f, err := strconv.ParseFloat(strings.TrimSpace(part), 32)
		if err != nil {
			return nil, fmt.Errorf("xgbmodel: base_score: %w", err)
		}
		out = append(out, float32(f))
	}
	return out, nil
}

func toFloat32s(v any, p path) ([]float32, error) {
	switch x := v.(type) {
	case []float32:
		return x, nil
	case []float64:
		out := make([]float32, len(x))
		for i, f := range x {
			out[i] = float32(f)
		}
		return out, nil
	case []any:
		out := make([]float32, len(x))
		for i, e := range x {
			switch n := e.(type) {
			case json.Number:
				f, err := strconv.ParseFloat(string(n), 32)
				if err != nil {
					return nil, fmt.Errorf("xgbmodel: %s[%d]: %w", p, i, err)
				}
				out[i] = float32(f)
			case float64:
				out[i] = float32(n)
			case int64:
				out[i] = float32(n)
			case string: // non-finite values may be serialised as strings
				f, err := strconv.ParseFloat(n, 32)
				if err != nil {
					return nil, fmt.Errorf("xgbmodel: %s[%d]: %w", p, i, err)
				}
				out[i] = float32(f)
			default:
				return nil, fmt.Errorf("xgbmodel: %s[%d]: expected number, got %T", p, i, e)
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("xgbmodel: %s: expected numeric array, got %T", p, v)
}

func toInt64s(v any, p path) ([]int64, error) {
	switch x := v.(type) {
	case []int64:
		return x, nil
	case []int32:
		out := make([]int64, len(x))
		for i, n := range x {
			out[i] = int64(n)
		}
		return out, nil
	case []int16:
		out := make([]int64, len(x))
		for i, n := range x {
			out[i] = int64(n)
		}
		return out, nil
	case []int8:
		out := make([]int64, len(x))
		for i, n := range x {
			out[i] = int64(n)
		}
		return out, nil
	case []uint8:
		out := make([]int64, len(x))
		for i, n := range x {
			out[i] = int64(n)
		}
		return out, nil
	case []any:
		out := make([]int64, len(x))
		for i, e := range x {
			switch n := e.(type) {
			case json.Number:
				k, err := strconv.ParseInt(string(n), 10, 64)
				if err != nil {
					return nil, fmt.Errorf("xgbmodel: %s[%d]: %w", p, i, err)
				}
				out[i] = k
			case int64:
				out[i] = n
			case float64:
				if n != math.Trunc(n) {
					return nil, fmt.Errorf("xgbmodel: %s[%d]: expected integer, got %v", p, i, n)
				}
				out[i] = int64(n)
			case bool:
				if n {
					out[i] = 1
				}
			default:
				return nil, fmt.Errorf("xgbmodel: %s[%d]: expected integer, got %T", p, i, e)
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("xgbmodel: %s: expected integer array, got %T", p, v)
}

func toStrings(v any) []string {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(arr))
	for _, e := range arr {
		s, _ := e.(string)
		out = append(out, s)
	}
	return out
}

func int32Field(m map[string]any, p path, key string) ([]int32, error) {
	v, err := field(m, p, key)
	if err != nil {
		return nil, err
	}
	xs, err := toInt64s(v, append(append(path{}, p...), key))
	if err != nil {
		return nil, err
	}
	out := make([]int32, len(xs))
	for i, x := range xs {
		if x < math.MinInt32 || x > math.MaxInt32 {
			return nil, fmt.Errorf("xgbmodel: %s.%s[%d]: value %d out of range", p, key, i, x)
		}
		out[i] = int32(x)
	}
	return out, nil
}

func optInt64Field(m map[string]any, p path, key string) ([]int64, error) {
	v, ok := m[key]
	if !ok {
		return nil, nil
	}
	return toInt64s(v, append(append(path{}, p...), key))
}

func fromGeneric(root any) (*Model, error) {
	top, err := getObj(root, path{"$"})
	if err != nil {
		return nil, err
	}
	m := &Model{}
	if v, ok := top["version"]; ok {
		if vs, err := toInt64s(v, path{"version"}); err == nil {
			for i := 0; i < len(vs) && i < 3; i++ {
				m.Version[i] = int(vs[i])
			}
		}
	}
	learner, lp, err := fieldObj(top, path{}, "learner")
	if err != nil {
		return nil, err
	}
	lmp, lmpPath, err := fieldObj(learner, lp, "learner_model_param")
	if err != nil {
		return nil, err
	}
	if v, ok := lmp["base_score"]; ok {
		if m.BaseScores, err = parseBaseScores(v); err != nil {
			return nil, err
		}
	} else {
		m.BaseScores = []float32{0.5}
	}
	if m.NumFeature, err = intParam(lmp, lmpPath, "num_feature", 0); err != nil {
		return nil, err
	}
	if m.NumClass, err = intParam(lmp, lmpPath, "num_class", 0); err != nil {
		return nil, err
	}
	if m.NumTarget, err = intParam(lmp, lmpPath, "num_target", 1); err != nil {
		return nil, err
	}
	if m.NumFeature < 0 || m.NumClass < 0 || m.NumTarget < 1 {
		return nil, errors.New("xgbmodel: invalid learner_model_param")
	}

	if attrObj, ok := learner["attributes"].(map[string]any); ok {
		m.Attributes = make(map[string]string, len(attrObj))
		for k, av := range attrObj {
			if s, ok := scalarString(av); ok {
				m.Attributes[k] = s
			}
		}
	}

	obj, op, err := fieldObj(learner, lp, "objective")
	if err != nil {
		return nil, err
	}
	nameV, err := field(obj, op, "name")
	if err != nil {
		return nil, err
	}
	m.Objective, _ = nameV.(string)

	m.FeatureNames = toStrings(learner["feature_names"])
	m.FeatureTypes = toStrings(learner["feature_types"])

	gb, gbp, err := fieldObj(learner, lp, "gradient_booster")
	if err != nil {
		return nil, err
	}
	gbName, _ := gb["name"].(string)
	m.Booster = gbName
	var modelObj map[string]any
	var mp path
	switch gbName {
	case "gbtree":
		modelObj, mp, err = fieldObj(gb, gbp, "model")
	case "dart":
		inner, ip, err2 := fieldObj(gb, gbp, "gbtree")
		if err2 != nil {
			return nil, err2
		}
		modelObj, mp, err = fieldObj(inner, ip, "model")
		if err == nil {
			wv, err2 := field(gb, gbp, "weight_drop")
			if err2 != nil {
				return nil, err2
			}
			if m.TreeWeights, err = toFloat32s(wv, append(gbp, "weight_drop")); err != nil {
				return nil, err
			}
		}
	case "gblinear":
		modelObj, mp, err = fieldObj(gb, gbp, "model")
		if err != nil {
			return nil, err
		}
		if m.BoostedRounds, err = intParam(modelObj, mp, "boosted_rounds", 0); err != nil {
			return nil, err
		}
		wv, err := field(modelObj, mp, "weights")
		if err != nil {
			return nil, err
		}
		if m.LinearWeights, err = toFloat32s(wv, append(mp, "weights")); err != nil {
			return nil, err
		}
		return m, nil
	default:
		return nil, fmt.Errorf("xgbmodel: unknown booster %q", gbName)
	}
	if err != nil {
		return nil, err
	}

	m.NumParallelTree = 1
	if gmp, ok := modelObj["gbtree_model_param"].(map[string]any); ok {
		npt, err := intParam(gmp, append(mp, "gbtree_model_param"), "num_parallel_tree", 1)
		if err != nil {
			return nil, err
		}
		if npt >= 1 {
			m.NumParallelTree = npt
		}
	}
	rawIndptr, err := optInt64Field(modelObj, mp, "iteration_indptr")
	if err != nil {
		return nil, err
	}

	treesV, err := field(modelObj, mp, "trees")
	if err != nil {
		return nil, err
	}
	treesArr, ok := treesV.([]any)
	if !ok {
		return nil, fmt.Errorf("xgbmodel: %s.trees: expected array", mp)
	}
	tiV, err := field(modelObj, mp, "tree_info")
	if err != nil {
		return nil, err
	}
	ti, err := toInt64s(tiV, append(mp, "tree_info"))
	if err != nil {
		return nil, err
	}
	if len(ti) != len(treesArr) {
		return nil, fmt.Errorf("xgbmodel: tree_info has %d entries for %d trees", len(ti), len(treesArr))
	}
	if m.TreeWeights != nil && len(m.TreeWeights) != len(treesArr) {
		return nil, fmt.Errorf("xgbmodel: weight_drop has %d entries for %d trees", len(m.TreeWeights), len(treesArr))
	}
	var expTrees []Tree
	var expInfo []int
	var expWeights []float32
	if m.TreeWeights != nil {
		expWeights = make([]float32, 0, len(treesArr))
	}
	rawToExpanded := make([]int, len(treesArr)+1)
	m.PrimaryTrees = make([]int, 0, len(treesArr))
	for i, tv := range treesArr {
		rawToExpanded[i] = len(expTrees)
		m.PrimaryTrees = append(m.PrimaryTrees, len(expTrees))
		tp := append(append(path{}, mp...), "trees", strconv.Itoa(i))
		to, err := getObj(tv, tp)
		if err != nil {
			return nil, err
		}
		var t Tree
		slv, bw, err := parseTree(to, tp, &t)
		if err != nil {
			return nil, err
		}
		if slv <= 1 {
			expTrees = append(expTrees, t)
			expInfo = append(expInfo, int(ti[i]))
			if m.TreeWeights != nil {
				expWeights = append(expWeights, m.TreeWeights[i])
			}
		} else {
			for g := 0; g < slv; g++ {
				tg := t
				cond := make([]float32, len(t.SplitConditions))
				copy(cond, t.SplitConditions)
				for u, lc := range t.LeftChildren {
					if lc == -1 {
						cond[u] = bw[u*slv+g]
					}
				}
				tg.SplitConditions = cond
				expTrees = append(expTrees, tg)
				expInfo = append(expInfo, g)
				if m.TreeWeights != nil {
					expWeights = append(expWeights, m.TreeWeights[i])
				}
			}
		}
	}
	rawToExpanded[len(treesArr)] = len(expTrees)
	m.Trees = expTrees
	m.TreeInfo = expInfo
	if m.TreeWeights != nil {
		m.TreeWeights = expWeights
	}
	if len(rawIndptr) >= 2 && int(rawIndptr[len(rawIndptr)-1]) == len(treesArr) {
		m.RawIterationIndptr = make([]int, len(rawIndptr))
		m.IterationIndptr = make([]int, len(rawIndptr))
		for i, idx := range rawIndptr {
			if idx < 0 || int(idx) > len(treesArr) {
				return nil, fmt.Errorf("xgbmodel: iteration_indptr[%d]=%d out of range", i, idx)
			}
			m.RawIterationIndptr[i] = int(idx)
			m.IterationIndptr[i] = rawToExpanded[int(idx)]
		}
	} else if len(treesArr) > 0 {
		numGroup := max(m.NumClass, m.NumTarget, 1)
		step := m.NumParallelTree
		if len(expTrees) == len(treesArr) {
			step = numGroup * m.NumParallelTree
		}
		if step < 1 {
			step = 1
		}
		for pos := 0; pos < len(treesArr); pos += step {
			m.RawIterationIndptr = append(m.RawIterationIndptr, pos)
			m.IterationIndptr = append(m.IterationIndptr, rawToExpanded[pos])
		}
		m.RawIterationIndptr = append(m.RawIterationIndptr, len(treesArr))
		m.IterationIndptr = append(m.IterationIndptr, len(expTrees))
	} else {
		m.RawIterationIndptr = []int{0}
		m.IterationIndptr = []int{0}
	}
	m.BoostedRounds = max(len(m.IterationIndptr)-1, 0)
	return m, nil
}

func parseTree(o map[string]any, p path, t *Tree) (int, []float32, error) {
	slv := 1
	if tpar, ok := o["tree_param"].(map[string]any); ok {
		var err error
		slv, err = intParam(tpar, append(p, "tree_param"), "size_leaf_vector", 1)
		if err != nil {
			return 0, nil, err
		}
	}
	var err error
	if t.LeftChildren, err = int32Field(o, p, "left_children"); err != nil {
		return 0, nil, err
	}
	if t.RightChildren, err = int32Field(o, p, "right_children"); err != nil {
		return 0, nil, err
	}
	if t.SplitIndices, err = int32Field(o, p, "split_indices"); err != nil {
		return 0, nil, err
	}
	scV, err := field(o, p, "split_conditions")
	if err != nil {
		return 0, nil, err
	}
	if t.SplitConditions, err = toFloat32s(scV, append(p, "split_conditions")); err != nil {
		return 0, nil, err
	}
	dl, err := int32Field(o, p, "default_left")
	if err != nil {
		return 0, nil, err
	}
	t.DefaultLeft = make([]bool, len(dl))
	for i, v := range dl {
		t.DefaultLeft[i] = v != 0
	}
	n := len(t.LeftChildren)
	if st, ok := o["split_type"]; ok {
		xs, err := toInt64s(st, append(p, "split_type"))
		if err != nil {
			return 0, nil, err
		}
		t.SplitType = make([]uint8, len(xs))
		for i, x := range xs {
			t.SplitType[i] = uint8(x)
		}
	} else {
		t.SplitType = make([]uint8, n)
	}
	if t.Categories, err = optInt64Field(o, p, "categories"); err != nil {
		return 0, nil, err
	}
	if t.CategoriesNodes, err = optInt64Field(o, p, "categories_nodes"); err != nil {
		return 0, nil, err
	}
	if t.CategoriesSegments, err = optInt64Field(o, p, "categories_segments"); err != nil {
		return 0, nil, err
	}
	if t.CategoriesSizes, err = optInt64Field(o, p, "categories_sizes"); err != nil {
		return 0, nil, err
	}
	if n == 0 {
		return 0, nil, fmt.Errorf("xgbmodel: %s: tree has no nodes", p)
	}
	if len(t.RightChildren) != n || len(t.SplitIndices) != n || len(t.SplitConditions) != n ||
		len(t.DefaultLeft) != n || len(t.SplitType) != n {
		return 0, nil, fmt.Errorf("xgbmodel: %s: inconsistent node array lengths", p)
	}
	if len(t.CategoriesNodes) != len(t.CategoriesSegments) || len(t.CategoriesNodes) != len(t.CategoriesSizes) {
		return 0, nil, fmt.Errorf("xgbmodel: %s: inconsistent categorical arrays", p)
	}
	var bw []float32
	if slv > 1 {
		bwV, err := field(o, p, "base_weights")
		if err != nil {
			return 0, nil, err
		}
		bw, err = toFloat32s(bwV, append(p, "base_weights"))
		if err != nil {
			return 0, nil, err
		}
		if len(bw) != n*slv {
			return 0, nil, fmt.Errorf("xgbmodel: %s: base_weights length %d != %d*%d", p, len(bw), n, slv)
		}
	}
	return slv, bw, nil
}
