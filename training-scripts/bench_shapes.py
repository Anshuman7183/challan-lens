"""Measure the plate reader on a folder of plate pictures, separately for one-line and two-line plates.

    python bench_shapes.py pictures [--two-line list.txt] [--shape 1.8]

The plate number is read from the start of each file name, as in OD-01AM-0000_jpg.rf.123.jpg. The list holds the
numbers of the two-line plates, sorted by eye. --shape gives two-line pictures that were stretched too wide their normal shape back (width / height).
"""
import sys,argparse,re; from pathlib import Path; ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
A=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); A.add_argument('pictures'); A.add_argument('--two-line'); A.add_argument('--shape',type=float)
A.add_argument('--border',type=int,default=0,help='pixels to cut off on every side, for pictures with a drawn frame'); A.add_argument('--model',default=ROOT/'models'/'plate_ocr.onnx'); A=A.parse_args()
import cv2; from concurrent.futures import ThreadPoolExecutor; from tvd.plate_ocr import PlateReader,is_valid_plate
two=set(open(A.two_line).read().split()) if A.two_line else set(); todo=[]
for f in sorted(Path(A.pictures).rglob('*.jpg')):
    t=re.sub('[^A-Z0-9]','',re.split(r'_jpg|_cropped|_png|_jpeg|\.',f.name)[0].upper()); t='O'+t[1:] if t.startswith('0D') else t
    if not is_valid_plate(t): continue
    im=cv2.imread(str(f)); b=A.border; im=im[b:len(im)-b,b:im.shape[1]-b]; h,w=im.shape[:2]
    if min(h,w)<22: continue
    if t in two and A.shape and w/h>=2.4: im=cv2.resize(im,(int(h*A.shape),h),interpolation=cv2.INTER_AREA)
    todo.append((t,im))
R=PlateReader(A.model,1)
with ThreadPoolExecutor(4) as p: out=list(p.map(lambda x:R.read(x[1]),todo))
for name,want in (('one-line',False),('two-line',True)):
    g=[(t==r.text,r.confidence) for (t,_),r in zip(todo,out) if (t in two)==want]
    if g:
        print(f'{name}: {sum(o for o,_ in g)} of {len(g)} exactly right ({sum(o for o,_ in g)/len(g):.1%})')
        for c in (.5,.8,.9): k=[o for o,q in g if q>=c]; print(f'   at least {c:.0%} sure: covers {len(k)/len(g):.0%}, right {sum(k)/max(1,len(k)):.1%}')
