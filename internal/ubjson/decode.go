// Package ubjson implements a decoder for Universal Binary JSON (draft 12),
// the binary model format used by XGBoost (.ubj files).
//
// Values are decoded into a generic tree:
//
//	object            -> map[string]any
//	untyped array     -> []any
//	typed array ($d)  -> []float32
//	typed array ($D)  -> []float64
//	typed array ($i)  -> []int8
//	typed array ($U)  -> []uint8
//	typed array ($I)  -> []int16
//	typed array ($l)  -> []int32
//	typed array ($L)  -> []int64
//	integers          -> int64
//	floats            -> float64
//	strings, chars    -> string
//	true/false        -> bool
//	null              -> nil
package ubjson

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// maxDepth limits nesting to protect against malicious input.
const maxDepth = 512

type decoder struct {
	data []byte
	pos  int
}

// Decode decodes a single UBJSON value from data.
func Decode(data []byte) (any, error) {
	d := &decoder{data: data}
	m, err := d.marker()
	if err != nil {
		return nil, err
	}
	v, err := d.value(m, 0)
	if err != nil {
		return nil, fmt.Errorf("ubjson: at offset %d: %w", d.pos, err)
	}
	return v, nil
}

var errEOF = errors.New("unexpected end of input")

func (d *decoder) need(n int) ([]byte, error) {
	if n < 0 || len(d.data)-d.pos < n {
		return nil, errEOF
	}
	b := d.data[d.pos : d.pos+n]
	d.pos += n
	return b, nil
}

// marker returns the next type marker, skipping no-op markers.
func (d *decoder) marker() (byte, error) {
	for {
		b, err := d.need(1)
		if err != nil {
			return 0, err
		}
		if b[0] != 'N' {
			return b[0], nil
		}
	}
}

func (d *decoder) intOf(m byte) (int64, error) {
	switch m {
	case 'i':
		b, err := d.need(1)
		if err != nil {
			return 0, err
		}
		return int64(int8(b[0])), nil
	case 'U':
		b, err := d.need(1)
		if err != nil {
			return 0, err
		}
		return int64(b[0]), nil
	case 'I':
		b, err := d.need(2)
		if err != nil {
			return 0, err
		}
		return int64(int16(binary.BigEndian.Uint16(b))), nil
	case 'l':
		b, err := d.need(4)
		if err != nil {
			return 0, err
		}
		return int64(int32(binary.BigEndian.Uint32(b))), nil
	case 'L':
		b, err := d.need(8)
		if err != nil {
			return 0, err
		}
		return int64(binary.BigEndian.Uint64(b)), nil
	}
	return 0, fmt.Errorf("expected integer marker, got %q", m)
}

func (d *decoder) length() (int, error) {
	m, err := d.marker()
	if err != nil {
		return 0, err
	}
	n, err := d.intOf(m)
	if err != nil {
		return 0, err
	}
	if n < 0 || n > int64(len(d.data)) {
		return 0, fmt.Errorf("invalid length %d", n)
	}
	return int(n), nil
}

func (d *decoder) str() (string, error) {
	n, err := d.length()
	if err != nil {
		return "", err
	}
	b, err := d.need(n)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (d *decoder) value(m byte, depth int) (any, error) {
	if depth > maxDepth {
		return nil, errors.New("nesting too deep")
	}
	switch m {
	case 'Z':
		return nil, nil
	case 'T':
		return true, nil
	case 'F':
		return false, nil
	case 'i', 'U', 'I', 'l', 'L':
		return d.intOf(m)
	case 'd':
		b, err := d.need(4)
		if err != nil {
			return nil, err
		}
		return float64(math.Float32frombits(binary.BigEndian.Uint32(b))), nil
	case 'D':
		b, err := d.need(8)
		if err != nil {
			return nil, err
		}
		return math.Float64frombits(binary.BigEndian.Uint64(b)), nil
	case 'C':
		b, err := d.need(1)
		if err != nil {
			return nil, err
		}
		return string(b), nil
	case 'S', 'H':
		return d.str()
	case '[':
		return d.array(depth)
	case '{':
		return d.object(depth)
	}
	return nil, fmt.Errorf("unknown marker %q", m)
}

// containerHeader parses the optional `$type` and `#count` of a container.
// count is -1 if absent.
func (d *decoder) containerHeader() (typ byte, count int, err error) {
	count = -1
	if d.pos < len(d.data) && d.data[d.pos] == '$' {
		d.pos++
		b, err := d.need(1)
		if err != nil {
			return 0, 0, err
		}
		typ = b[0]
		if d.pos >= len(d.data) || d.data[d.pos] != '#' {
			return 0, 0, errors.New("typed container without count")
		}
	}
	if d.pos < len(d.data) && d.data[d.pos] == '#' {
		d.pos++
		count, err = d.length()
		if err != nil {
			return 0, 0, err
		}
	}
	return typ, count, nil
}

func (d *decoder) array(depth int) (any, error) {
	typ, count, err := d.containerHeader()
	if err != nil {
		return nil, err
	}
	if typ != 0 {
		return d.typedArray(typ, count, depth)
	}
	var out []any
	if count >= 0 {
		out = make([]any, 0, min(count, len(d.data)-d.pos))
		for i := 0; i < count; i++ {
			m, err := d.marker()
			if err != nil {
				return nil, err
			}
			v, err := d.value(m, depth+1)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	}
	out = []any{}
	for {
		m, err := d.marker()
		if err != nil {
			return nil, err
		}
		if m == ']' {
			return out, nil
		}
		v, err := d.value(m, depth+1)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
}

func elemSize(typ byte) int {
	switch typ {
	case 'i', 'U', 'C':
		return 1
	case 'I':
		return 2
	case 'l', 'd':
		return 4
	case 'L', 'D':
		return 8
	}
	return 0
}

func (d *decoder) typedArray(typ byte, n, depth int) (any, error) {
	if sz := elemSize(typ); sz > 0 {
		if n > (len(d.data)-d.pos)/sz {
			return nil, errEOF
		}
		b, _ := d.need(n * sz)
		switch typ {
		case 'i':
			out := make([]int8, n)
			for i := range out {
				out[i] = int8(b[i])
			}
			return out, nil
		case 'U':
			out := make([]uint8, n)
			copy(out, b)
			return out, nil
		case 'C':
			return string(b), nil
		case 'I':
			out := make([]int16, n)
			for i := range out {
				out[i] = int16(binary.BigEndian.Uint16(b[2*i:]))
			}
			return out, nil
		case 'l':
			out := make([]int32, n)
			for i := range out {
				out[i] = int32(binary.BigEndian.Uint32(b[4*i:]))
			}
			return out, nil
		case 'L':
			out := make([]int64, n)
			for i := range out {
				out[i] = int64(binary.BigEndian.Uint64(b[8*i:]))
			}
			return out, nil
		case 'd':
			out := make([]float32, n)
			for i := range out {
				out[i] = math.Float32frombits(binary.BigEndian.Uint32(b[4*i:]))
			}
			return out, nil
		case 'D':
			out := make([]float64, n)
			for i := range out {
				out[i] = math.Float64frombits(binary.BigEndian.Uint64(b[8*i:]))
			}
			return out, nil
		}
	}
	// Typed array of non-fixed-size elements (strings, containers, ...).
	out := make([]any, 0, min(n, len(d.data)-d.pos))
	for i := 0; i < n; i++ {
		v, err := d.value(typ, depth+1)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	return out, nil
}

func (d *decoder) object(depth int) (any, error) {
	typ, count, err := d.containerHeader()
	if err != nil {
		return nil, err
	}
	out := map[string]any{}
	readVal := func() (any, error) {
		if typ != 0 {
			return d.value(typ, depth+1)
		}
		m, err := d.marker()
		if err != nil {
			return nil, err
		}
		return d.value(m, depth+1)
	}
	if count >= 0 {
		for i := 0; i < count; i++ {
			k, err := d.str()
			if err != nil {
				return nil, err
			}
			v, err := readVal()
			if err != nil {
				return nil, err
			}
			out[k] = v
		}
		return out, nil
	}
	for {
		if d.pos < len(d.data) && d.data[d.pos] == '}' {
			d.pos++
			return out, nil
		}
		k, err := d.str()
		if err != nil {
			return nil, err
		}
		v, err := readVal()
		if err != nil {
			return nil, err
		}
		out[k] = v
	}
}
