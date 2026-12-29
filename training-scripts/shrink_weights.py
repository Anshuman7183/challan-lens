"""Store the big weights of an ONNX model in 8 bits. They are turned back into normal numbers when the model loads,
so the model still calculates with 32-bit floats. usage: python shrink_weights.py in.onnx out.onnx"""
import sys
import numpy as np, onnx
from onnx import helper, numpy_helper as nh, TensorProto as T


def shrink(w):
    """8-bit weights with one scale per row or column, whichever is closer to the original."""
    best = None
    for ax in range(w.ndim if w.ndim < 3 else 2):
        other = tuple(i for i in range(w.ndim) if i != ax)
        s = np.abs(w).max(other, keepdims=True) / 127
        s[s == 0] = 1
        q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
        e = float(np.square(q * s - w).sum())
        if best is None or e < best[0]:
            best = e, q, s.astype(np.float32)
    return best[1:]


def main(src, dst, least=1024):
    m = onnx.load(src); g = m.graph
    new, keep = [], []
    for t in g.initializer:
        if t.data_type != T.FLOAT or np.prod(t.dims) < least or len(t.dims) < 2:
            keep.append(t); continue
        q, s = shrink(nh.to_array(t)); n = t.name
        keep += [nh.from_array(q, n + "_q"), nh.from_array(s, n + "_s")]
        new += [helper.make_node("Cast", [n + "_q"], [n + "_f"], to=T.FLOAT, name=n + "_cast"),
                helper.make_node("Mul", [n + "_f", n + "_s"], [n], name=n + "_mul")]
    del g.initializer[:]; g.initializer.extend(keep)
    old = list(g.node); del g.node[:]; g.node.extend(new + old)
    onnx.checker.check_model(m); onnx.save(m, dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
