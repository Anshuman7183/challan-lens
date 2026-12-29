"""Compare the Awiros plate reader (Paddle version) with fast-plate-ocr on labelled plate pictures."""
import argparse
A=argparse.ArgumentParser(description=__doc__); A.add_argument('plates',help='parquet file with the columns image, plate_text and source')
A.add_argument('--model',required=True,help='saved Paddle model without its ending, made by export_ocr.py'); A.add_argument('--letters',required=True,help='en_dict.txt from the Awiros model')
A.add_argument('--out',default='bench.csv',help='where to save every reading'); A=A.parse_args()
import pandas as pd,cv2,numpy as np,time,sys,re,json,os
import paddle.inference as pi
d=pd.read_parquet(A.plates)
P=re.compile(r'^([A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-Z]{1,2})$')
d['t']=d.plate_text.str.upper().str.replace(r'[^A-Z0-9]','',regex=True)
import hashlib; d['h']=d.image.map(lambda x:hashlib.md5(x['bytes']).hexdigest())
d=d.drop_duplicates('h'); d['ok']=d.t.str.match(P)
print(len(d),'unique crops',d.ok.sum(),'with valid Indian label',d[d.ok].t.nunique(),'different plates')
d=d[d.ok]
ims=[cv2.imdecode(np.frombuffer(x['bytes'],np.uint8),1) for x in d.image]
M=A.model
c=pi.Config(M+'.json',M+'.pdiparams'); c.disable_gpu(); c.set_cpu_math_library_num_threads(2); c.disable_glog_info()
p=pi.create_predictor(c); ih=p.get_input_handle(p.get_input_names()[0]); oh=p.get_output_handle(p.get_output_names()[0])
D=['']+[l.rstrip('\n') for l in open(A.letters)]
if len(D)<64: D.append(' ')
def prep(im):
    h,w=im.shape[:2]; nw=max(1,min(int(w*48/h),320)); r=cv2.resize(im,(nw,48)); o=np.zeros((48,320,3),np.uint8); o[:,:nw]=r
    return ((o.astype('f4')/255-.5)/.5).transpose(2,0,1)
t=time.time(); res=[]
for i in range(0,len(ims),16):
    ih.copy_from_cpu(np.stack([prep(x) for x in ims[i:i+16]])); p.run(); y=oh.copy_to_cpu()
    for q in y:
        a=q.argmax(1); m=q.max(1); s='';cf=[];pr=0
        for k,v in zip(a,m):
            if k!=pr and k!=0: s+=D[k];cf.append(v)
            pr=k
        res.append((re.sub('[^A-Z0-9]','',s.upper()),float(np.min(cf)) if cf else 0.))
print('indian ocr ms/plate',1000*(time.time()-t)/len(ims))
d['a']=[r[0] for r in res]; d['ac']=[r[1] for r in res]
from fast_plate_ocr import LicensePlateRecognizer
f=LicensePlateRecognizer('cct-s-v2-global-model',device='cpu'); t=time.time()
out=[f.run_one(x) if hasattr(f,'run_one') else f.run(x)[0] for x in ims]
d['b']=[re.sub('[^A-Z0-9]','',(o.plate if hasattr(o,'plate') else o).upper()) for o in out]; print('global ocr ms/plate',1000*(time.time()-t)/len(ims))
for n in 'ab':
    e=d[n]==d.t; print(n,'exact all',round(e.mean(),4), e.groupby(d.source).agg(['mean','size']).to_string())
    asp=np.array([x.shape[1]/x.shape[0] for x in ims]); print('   two-row-ish (<2.2)',e[asp<2.2].mean(),(asp<2.2).sum(),' one-row',e[asp>=2.2].mean())
d['w']=[x.shape[1] for x in ims]
d.drop(columns='image').to_csv(A.out,index=False)
for c in (.5,.7,.8,.9,.95): k=d.ac>=c; print('conf>=',c,'kept',round(k.mean(),3),'right',round((d.a==d.t)[k].mean(),4))
print(d[d.a!=d.t][['t','a','ac','b','source','w']].head(30).to_string())
