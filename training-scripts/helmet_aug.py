"""Retrain the helmet check with small, blurred and mirrored copies, and test by head size (split by picture)."""
import sys,argparse; from pathlib import Path; ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
A=argparse.ArgumentParser(description=__doc__); A.add_argument('found',help='pickle file from cache_det.py'); A.add_argument('out',help='classifier to write, for example helmet.npz')
A.add_argument('--model',default=ROOT/'models'/'features.onnx'); A.add_argument('--save-features',help='npz file to keep the features in'); A=A.parse_args()
import re,cv2,numpy as np,warnings,time; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor
from helmet_train import labelled_heads; S=labelled_heads(A.found)
from tvd.detect import HelmetCheck,Box,head_box as hb,crop
H=HelmetCheck.__new__(HelmetCheck); from tvd.detect import session; H.s=session(A.model,1); H.name=H.s.get_inputs()[0].name
R=np.random.RandomState(0); SZ=(16,24,32,48)
def small(c,n):
    c=cv2.resize(c,(n,n),interpolation=cv2.INTER_AREA); c=cv2.GaussianBlur(c,(3,3),R.uniform(.3,.9)); return cv2.imdecode(cv2.imencode('.jpg',c,[1,int(R.randint(50,90))])[1],1)
def go(x):
    f,b,q,l=x; im=cv2.imread(f); c=crop(im,hb(Box(*b,'person',1)))
    v=[c,c[:,::-1].copy()]+[small(c,n) if i%2 else small(c[:,::-1].copy(),n) for i,n in enumerate(SZ)]
    return H.features(v),int(not l),f
t=time.time()
with ThreadPoolExecutor(4) as p: r2=list(p.map(go,S))
X=np.stack([a for a,_,_ in r2]); y=np.array([b for _,b,_ in r2]); g=np.array([c for *_,c in r2]); print(X.shape,time.time()-t); A.save_features and np.savez(A.save_features,X=X,y=y,g=g)
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.model_selection import GroupKFold; from sklearn.metrics import roc_auc_score
def mk(): return make_pipeline(StandardScaler(),LogisticRegression(C=.003,max_iter=1500,class_weight='balanced'))
P={k:np.zeros((len(y),6)) for k in('old','new')}
for tr,te in GroupKFold(5).split(X,y,g):
    a=mk().fit(X[tr,0],y[tr]); b=mk().fit(X[tr].reshape(-1,768),np.repeat(y[tr],6))
    for v in range(6): P['old'][te,v]=a.predict_proba(X[te,v])[:,1]; P['new'][te,v]=b.predict_proba(X[te,v])[:,1]
for k in P:
    for v,n in enumerate(('full','mirror')+SZ):
        p=P[k][:,v]; o=[f"{th}: P{y[p>=th].mean():.3f} R{(p>=th)[y==1].mean():.2f}" for th in(.5,.75,.85)]; print(k,n,'auc %.3f'%roc_auc_score(y,p),o)
m=mk().fit(X.reshape(-1,768),np.repeat(y,6)); s,l=m[0],m[1]; w=l.coef_[0]/s.scale_; b=l.intercept_[0]-(l.coef_[0]*s.mean_/s.scale_).sum()
np.savez(A.out,w=w.astype('f4'),b=np.float32(b))
