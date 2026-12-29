"""Head/helmet classifier: match person boxes to labelled heads, DINOv2-small features + logistic regression, split by image."""
import pickle,xml.etree.ElementTree as ET,glob,os,cv2,numpy as np,onnxruntime as o,time
from concurrent.futures import ThreadPoolExecutor
def head(b):
    x1,y1,x2,y2=b; w=x2-x1; h=y2-y1; s=max(min(h*.42,w*1.15),12); cx=(x1+x2)/2; return cx-s/2,y1-.06*s,cx+s/2,y1+.94*s
def labelled_heads(found):
    """Pairs every labelled head with a person found by cache_det.py: (picture, person box, head box, helmet or not)."""
    r=pickle.load(open(found,'rb'))
    S=[]; heads=0
    for f,(W,H),xy,c,s in r:
        a=f.replace('/images/','/annotations/').rsplit('.',1)[0]+'.xml'
        hs=[]
        for ob in ET.parse(a).getroot().iter('object'):
            q=[float(ob.find('bndbox/'+k).text) for k in('xmin','ymin','xmax','ymax')]; hs.append((q,ob.find('name').text=='With Helmet'))
        heads+=len(hs)
        P=[b for b,k in zip(xy,c) if k==0]; used=set()
        for q,l in hs:
            cx,cy=(q[0]+q[2])/2,(q[1]+q[3])/2; best=None
            for i,b in enumerate(P):
                if i in used: continue
                bw,bh=b[2]-b[0],b[3]-b[1]
                if b[0]<=cx<=b[2] and b[1]-.05*bh<=cy<=b[1]+.35*bh:
                    d=abs(b[1]-q[1])/bh+abs((b[0]+b[2])/2-cx)/bw
                    if best is None or d<best[0]: best=(d,i)
            if best: used.add(best[1]); S.append((f,P[best[1]],q,l))
    print('labelled heads',heads,'matched to a detected person',len(S),'no helmet',sum(1-x[3] for x in S))
    return S
if __name__=='__main__':
    import argparse
    A=argparse.ArgumentParser(description=__doc__); A.add_argument('found',help='pickle file from cache_det.py'); A.add_argument('out',help='npz file for the features')
    A.add_argument('--model',default='models/features.onnx'); A=A.parse_args(); S=labelled_heads(A.found)
    so=o.SessionOptions(); so.intra_op_num_threads=1
    N=o.InferenceSession(A.model,so,providers=['CPUExecutionProvider']); M=np.array([.485,.456,.406],'f4');D=np.array([.229,.224,.225],'f4')
    def feat(im,b):
        H,W=im.shape[:2]; x1,y1,x2,y2=[int(round(v)) for v in b]; x1=max(x1,0);y1=max(y1,0);x2=min(max(x2,x1+4),W);y2=min(max(y2,y1+4),H)
        c=cv2.cvtColor(cv2.resize(im[y1:y2,x1:x2],(126,126),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB).astype('f4')/255
        h=N.run(None,{N.get_inputs()[0].name:((c-M)/D).transpose(2,0,1)[None]})[0][0]; return np.concatenate([h[0],h[1:].mean(0)])
    def go(x):
        f,b,q,l=x; im=cv2.imread(f); return feat(im,head(b)),l,f
    t=time.time()
    with ThreadPoolExecutor(4) as p: R=list(p.map(go,S))
    X=np.stack([a for a,_,_ in R]);y=np.array([int(not l) for _,l,_ in R]);g=np.array([f for *_,f in R]); np.savez(A.out,X=X,y=y,g=g); print(X.shape,time.time()-t)
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold,cross_val_predict; from sklearn.metrics import confusion_matrix,roc_auc_score
    for C in (.001,.01,.1):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000,class_weight='balanced')); p=cross_val_predict(m,X,y,groups=g,cv=GroupKFold(5),method='predict_proba')[:,1]
        print(C,'auc',roc_auc_score(y,p),'cm',confusion_matrix(y,p>.5).tolist())
        for th in (.5,.7,.8,.9,.95): k=p>=th; print('   th',th,'precision',round(y[k].mean(),3),'recall',round(k[y==1].mean(),3))
