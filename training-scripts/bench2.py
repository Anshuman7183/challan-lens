"""Measure the plate reader on labelled plate pictures (the "How good is it" table in the README)."""
import sys,os,argparse; os.environ['OPENBLAS_NUM_THREADS']='1'; from pathlib import Path; ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
A=argparse.ArgumentParser(description=__doc__); A.add_argument('plates',help='parquet file with the columns image, plate_text and source')
A.add_argument('--model',default=ROOT/'models'/'plate_ocr.onnx'); A.add_argument('--two-line',help='text file with the numbers of the real two-line plates, separated by spaces or lines'); A=A.parse_args()
import pandas as pd,cv2,numpy as np,time,hashlib
from concurrent.futures import ThreadPoolExecutor
from tvd.plate_ocr import *
d=pd.read_parquet(A.plates); d['t']=d.plate_text.str.upper().str.replace(r'[^A-Z0-9]','',regex=True)
d['h']=d.image.map(lambda x:hashlib.md5(x['bytes']).hexdigest()); d=d.drop_duplicates('h'); d=d[d.t.map(is_valid_plate)]
ims=[cv2.imdecode(np.frombuffer(x['bytes'],np.uint8),1) for x in d.image]; asp=np.array([x.shape[1]/x.shape[0] for x in ims])
R=PlateReader(A.model,1); t=time.time()
with ThreadPoolExecutor(4) as p: r=list(p.map(R.read,ims))
print('sec',time.time()-t,len(d)); d['a']=[x.text for x in r];d['c']=[x.confidence for x in r];d['raw']=[x.raw for x in r]; ok=(d.a==d.t).values
print('exact',ok.mean(),'raw',(d.raw==d.t).mean(),'one-line',ok[asp>=2.4].mean(),(asp>=2.4).sum(),'squarer',ok[asp<2.4].mean(),(asp<2.4).sum())
u=pd.DataFrame({'t':d.t.values,'ok':ok}).groupby('t').ok.mean(); print('averaged per different plate',u.mean(),len(u))
for c in (.5,.7,.8,.9,.95,.99): k=(d.c>=c).values; print(c,'kept',round(k.mean(),3),'right',round(ok[k].mean(),4),'wrong',int((~ok[k]).sum()))
print(d[~ok][['t','a','c','raw','source']].sample(min(25,int((~ok).sum())),random_state=1).to_string())
if A.two_line:
    TWO=set(open(A.two_line).read().split()); k=d.t.isin(TWO).values&(asp<2.4); print('real two-line',ok[k].mean(),k.sum(),'pictures',d.t[k].nunique(),'plates','| tilted one-line',ok[(asp<2.4)&~k].mean())
