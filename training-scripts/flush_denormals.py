"""Set denormal weights to exactly zero. They change nothing in the output but make CPUs ~50x slower.

    python flush_denormals.py in.onnx out.onnx
"""
import sys,onnx,numpy as np
from onnx import numpy_helper as H
m=onnx.load(sys.argv[1]); n=0
def fix(t):
    global n
    a=H.to_array(t)
    if a.dtype!=np.float32: return
    k=(np.abs(a)<1.2e-38)&(a!=0)
    if k.any(): b=a.copy(); b[k]=0; n+=int(k.sum()); t.CopyFrom(H.from_array(b,t.name))
for i in m.graph.initializer: fix(i)
for q in m.graph.node:
    if q.op_type=='Constant':
        for t in q.attribute:
            if t.name=='value': fix(t.t)
onnx.save(m,sys.argv[2]); print('zeroed',n)
