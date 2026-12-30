"""
Shared code of the fixed-k LightGBM baseline (scripts/fixed_k_lgbm_cic.py, scripts/fixed_k_lgbm_ciciot.py).

The baseline is the cascade's own Stage 1 LightGBM model at packet k, used as a fixed-k detector: flows shorter than k
are scored at their last packet, the threshold is the class-conditional conformal one at alpha on the calibration
block (as for the fixed-k random forest), k = 1..10 with the same two validation rules. Saved models, no training.
"""
import os
import sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO); sys.path.insert(0, REPO)
OUT = 'results/fixed_k_lgbm'
os.makedirs(OUT, exist_ok=True)
import numpy as np,pandas as pd
from src.baselines.simple import conformal_alert,end_time
from scripts.matched_observed_far import detection_at_far
A=(0.001,0.01); SEEDS=(42,1,2,3,4); KS=range(1,11)
def fk(S,n,k): return S[np.arange(len(n)),np.minimum(k,n)-1]
def picks(val,test,tol=.005):
    b=max(val.values()); kb=min(k for k in val if val[k]==b)
    return {'LGBM val max':kb,'LGBM val smallest':min(k for k in val if val[k]>=b-tol),'LGBM oracle':min(k for k in test if test[k]==max(test.values()))}
def cross(far,c,o):
    f=np.log10(np.clip(far,1e-7,None)); d=c-o
    return [10**(f[i]-d[i]*(f[i+1]-f[i])/(d[i+1]-d[i])) for i in range(len(d)-1) if np.sign(d[i])!=np.sign(d[i+1]) and d[i]!=d[i+1]]
