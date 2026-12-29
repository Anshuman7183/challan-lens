"""Find people and vehicles in many pictures once and save the result, for helmet_train.py and helmet_aug.py."""
import argparse
A=argparse.ArgumentParser(description=__doc__); A.add_argument('pictures',help='for example "helmet-data/images/*.png"'); A.add_argument('out',help='pickle file to write')
A.add_argument('--most',type=int,help='stop after this many pictures'); A.add_argument('--model',default='models/road_users.onnx'); A=A.parse_args()
import onnxruntime as o,cv2,numpy as np,glob,sys,pickle,os,time
from concurrent.futures import ThreadPoolExecutor
so=o.SessionOptions(); so.intra_op_num_threads=1; so.inter_op_num_threads=1
S=o.InferenceSession(A.model,so,providers=["CPUExecutionProvider"])
def det(f):
    im=cv2.imread(f); h,w=im.shape[:2]; x=cv2.cvtColor(cv2.resize(im,(640,640)),cv2.COLOR_BGR2RGB).astype('f4')/255
    l,b=S.run(None,{"pixel_values":x.transpose(2,0,1)[None]}); p=1/(1+np.exp(-l[0])); c=p.argmax(1); s=p.max(1); k=s>.3
    b=b[0][k]; xy=np.stack([(b[:,0]-b[:,2]/2)*w,(b[:,1]-b[:,3]/2)*h,(b[:,0]+b[:,2]/2)*w,(b[:,1]+b[:,3]/2)*h],1)
    return f,(w,h),xy,c[k],s[k]
fs=sorted(f.replace(os.sep,'/') for f in glob.glob(A.pictures))[:A.most]; t=time.time()
with ThreadPoolExecutor(4) as p: r=list(p.map(det,fs))
pickle.dump(r,open(A.out,'wb')); print(len(fs),time.time()-t)
