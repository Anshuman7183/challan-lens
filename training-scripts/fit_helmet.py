"""Fit the first helmet classifier on the features saved by helmet_train.py."""
import argparse
A=argparse.ArgumentParser(description=__doc__); A.add_argument('features',help='npz file from helmet_train.py'); A.add_argument('out',help='classifier to write, for example helmet.npz'); A=A.parse_args()
import numpy as np,cv2,sys,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
z=np.load(A.features); X,y=z['X'],z['y']; s=StandardScaler().fit(X); m=LogisticRegression(C=.01,max_iter=3000,class_weight='balanced').fit(s.transform(X),y)
w=m.coef_[0]/s.scale_; b=m.intercept_[0]-(m.coef_[0]*s.mean_/s.scale_).sum(); np.savez(A.out,w=w.astype('f4'),b=np.float32(b))
print(abs(1/(1+np.exp(-(X@w+b)))-m.predict_proba(s.transform(X))[:,1]).max())
