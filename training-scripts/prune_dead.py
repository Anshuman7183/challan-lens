"""Remove channels of the plate model that can never change the output. The readings stay the same.

    python prune_dead.py in.onnx out.onnx [--half]

--half stores the weights with 16 instead of 32 bits. The model still computes with 32 bits.

Most channels died during the authors' training: their weights are exactly zero (see flush_denormals.py).
A channel is removed only if it is always zero, if nothing after it uses it, or if it is always the
same number, which is then added to the next layer's bias.
"""
import sys,os,tempfile,collections,numpy as np,onnx,onnxruntime as o
from onnx import numpy_helper as H
def fuse(src,dst):
    s=o.SessionOptions(); s.log_severity_level=3; s.graph_optimization_level=o.GraphOptimizationLevel.ORT_ENABLE_BASIC; s.optimized_model_filepath=dst
    o.InferenceSession(src,s,providers=['CPUExecutionProvider'])
def prune(m):
    g=m.graph; W={i.name:H.to_array(i).copy() for i in g.initializer}; P=onnx.shape_inference.infer_shapes(m).graph
    A=lambda n,k,d=None: next((onnx.helper.get_attribute_value(a) for a in n.attribute if a.name==k),d)
    for u in [n for n in g.node if n.op_type=='Unsqueeze']:          # adding an axis and taking it away again does nothing
        q=[n for n in g.node if u.output[0] in n.input]
        if len(q)==1 and q[0].op_type=='Squeeze' and (W[u.input[1]]==W[q[0].input[1]]).all():
            for n in g.node:
                for i,t in enumerate(n.input):
                    if t==q[0].output[0]: n.input[i]=u.input[0]
            g.node.remove(u); g.node.remove(q[0])
    conv=[n for n in g.node if n.op_type=='Conv']; full=lambda n: A(n,'group',1)==1
    # width (number of channels) of every tensor on the picture path, starting from the convolutions
    C={}
    for n in conv: C[n.output[0]]=W[n.input[1]].shape[0]; C[n.input[0]]=W[n.input[1]].shape[1]*A(n,'group',1)
    TIE={'Relu','Sigmoid','MaxPool','AveragePool','Mul','Add'}
    for _ in range(5):
        for n in g.node:
            if n.op_type in TIE and not any(i in W for i in n.input):
                k=[C[t] for t in [*n.input,*n.output] if t in C]
                if k: [C.setdefault(t,k[0]) for t in [*n.input,*n.output]]
            if n.op_type=='Concat' and any(t in C for t in n.output) and A(n,'axis')==1 and all(t in C for t in n.input): assert sum(C[t] for t in n.input)==C[n.output[0]]
    up={t:t for t in C}
    def root(t):
        while up[t]!=t: t=up[t]
        return t
    zero={t:np.zeros(k,bool) for t,k in C.items()}; const={t:np.full(k,np.nan) for t,k in C.items()}; use=collections.defaultdict(list)
    for n in g.node:
        ts=[t for t in [*n.input,*n.output] if t in C]; x=n.output[0]
        if n.op_type=='Conv' and full(n):
            w=np.abs(W[n.input[1]]); dead=w.reshape(len(w),-1).max(1)==0
            live_in=~(const[n.input[0]]==0); dead|=(w[:,live_in].reshape(len(w),-1).max(1)==0 if live_in.any() else True); b=W[n.input[2]] if len(n.input)>2 else np.zeros(len(w)); const[x]=np.where(dead,b,np.nan); use[n.input[0]].append(('conv',n))
        elif n.op_type=='Conv':
            w=np.abs(W[n.input[1]]).reshape(C[x],-1).max(1); b=W[n.input[2]]; const[x]=np.where((w==0)|(const[n.input[0]]==0),b,np.nan); up[root(x)]=root(n.input[0])
        elif n.op_type in TIE and x in C and len(ts)==len(n.input)+1:
            v=[const[t] for t in n.input]
            const[x]={'Relu':lambda:np.maximum(v[0],0),'Sigmoid':lambda:1/(1+np.exp(-v[0])),'MaxPool':lambda:v[0],'AveragePool':lambda:v[0],'Mul':lambda:np.where((v[0]==0)|(v[-1]==0),0,v[0]*v[-1]),'Add':lambda:v[0]+v[-1]}[n.op_type]()
            for t in n.input: up[root(t)]=root(x)
        elif n.op_type=='Concat' and x in C and all(t in C for t in n.input):
            const[x]=np.concatenate([const[t] for t in n.input]); k=0
            for t in n.input: use[t].append(('cat',x,k)); k+=C[t]
        else:
            for t in n.input:
                if t in C: use[t].append(('all',))
    for t in g.output:
        if t.name in C: use[t.name].append(('all',))
    first={i.name for i in g.input}
    open_=lambda n: not any(A(n,'pads',[0]))          # without padding, a constant channel only shifts the bias
    keep={root(t):np.ones(C[t],bool) for t in C}
    while True:
        new={r:np.zeros_like(k) for r,k in keep.items()}
        for t in C:
            need=np.zeros(C[t],bool)
            for u in use[t]:
                if u[0]=='all': need[:]=1; break
                if u[0]=='conv': w=np.abs(W[u[1].input[1]])[keep[root(u[1].output[0])]]; need|=(w.max((0,2,3))>0)&(np.isnan(const[t]) if open_(u[1]) else ~(const[t]==0)) if len(w) else False
                else: need|=keep[root(u[1])][u[2]:u[2]+C[t]]
            if t in first: need[:]=1
            new[root(t)]|=need
        for r in new: new[r]&=keep[r]
        if all((new[r]==keep[r]).all() for r in keep): break
        keep=new
    # a concat keeps exactly what its parts keep
    for n in g.node:
        if n.op_type=='Concat' and n.output[0] in C: keep[root(n.output[0])]=np.concatenate([keep[root(t)] for t in n.input])
    for n in conv:
        a,b=keep[root(n.input[0])],keep[root(n.output[0])]; w=W[n.input[1]]
        bias=W[n.input[2]]
        if full(n) and open_(n): v=np.where(a,0,np.nan_to_num(const[n.input[0]])).astype('f8'); bias=(bias+(w.astype('f8').sum((2,3))*v).sum(1)).astype('f4')
        w=w[b][:,a] if full(n) else w[b]
        W[n.input[1]]=w; W[n.input[2]]=bias[b]
        for q in n.attribute:
            if q.name=='group' and not full(n): q.i=int(b.sum())
        assert w.shape[0]>0
    used=collections.Counter(n.input[1] for n in conv); assert max(used.values())==1
    for i in g.initializer: i.CopyFrom(H.from_array(np.ascontiguousarray(W[i.name]),i.name))
    del g.value_info[:]
    while len(m.opset_import)>1: del m.opset_import[1]
    assert m.opset_import[0].domain==''; onnx.checker.check_model(m); return m
def half(m):
    g=m.graph; new=[]
    for i in g.initializer:
        a=H.to_array(i)
        if a.dtype==np.float32 and a.size>64:
            n=i.name; assert np.abs(a).max()<6e4; i.CopyFrom(H.from_array(a.astype(np.float16),n+'_16')); new.append(onnx.helper.make_node('Cast',[n+'_16'],[n],to=1))
    old=list(g.node); del g.node[:]; g.node.extend(new+old); onnx.checker.check_model(m); return m
if __name__=='__main__':
    t=os.path.join(tempfile.mkdtemp(),'fused.onnx'); fuse(sys.argv[1],t); m=onnx.load(t); a=sum(H.to_array(i).size for i in m.graph.initializer)
    m=prune(m); m=half(m) if '--half' in sys.argv else m; onnx.save(m,sys.argv[2]); print('weights',a,'->',sum(H.to_array(i).size for i in m.graph.initializer),'| MB',round(os.path.getsize(sys.argv[2])/1e6,2))
