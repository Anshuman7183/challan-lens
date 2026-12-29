"""Load the Awiros Indian plate weights in PaddleOCR code, save an inference graph."""
import argparse
A=argparse.ArgumentParser(description=__doc__); A.add_argument("weights",help="folder with test.py and model.safetensors from Awiros/anpr-ocr")
A.add_argument("--paddleocr",required=True,help="folder with the PaddleOCR source code"); A.add_argument("--out",required=True,help="where to save the graph, without an ending")
A.add_argument("--check",help="folder for one input and output, to compare the ONNX version with later"); A=A.parse_args()
import sys, copy, importlib.util, numpy as np
sys.path.insert(0,A.paddleocr)
import paddle
from safetensors.numpy import load_file
src=open(A.weights+"/test.py").read()
ns={}; s=src.index("CTC_NUM_CLASSES ="); e=src.index("IMAGE_SHAPE ="); exec(src[s:e],ns)
from ppocr.modeling.architectures import build_model
paddle.set_device("cpu")
m=build_model(copy.deepcopy(ns["MODEL_CONFIG"])["Architecture"]); m.eval()
sd=load_file(A.weights+"/model.safetensors")
r=m.set_state_dict({k:paddle.to_tensor(v) for k,v in sd.items()}); print("missing/unexpected",[len(x) for x in r])
x=paddle.to_tensor(np.random.RandomState(0).randn(1,3,48,320).astype("float32"))
o=m(x); o=o if not isinstance(o,(list,tuple,dict)) else (o.get("ctc") if isinstance(o,dict) else o[0]); print(o.shape)
if A.check: np.save(A.check+"/x.npy",x.numpy()); np.save(A.check+"/y.npy",o.numpy())
net=paddle.jit.to_static(m,input_spec=[paddle.static.InputSpec([None,3,48,320],"float32")])
paddle.jit.save(net,A.out); print("saved")
