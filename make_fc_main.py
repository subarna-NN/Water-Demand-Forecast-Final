#!/usr/bin/env python3
# =====================================================================
# REGENERATE fc_main.npz  (XGBoost + naive forecasts over rolling origins)
# One file, one command.  Colab:  !python make_fc_main.py
# Self-contained (embeds the data loader + the Step-0 gen logic).
# Produces fc_main.npz, which Steps 2/3/4/6 need. Resumable: if Colab
# times out, just run it again and it continues. ~20-30 min first time.
# =====================================================================
import os, sys, time, subprocess
try: import wf4bwdf as b
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as b
import numpy as np, pandas as pd, xgboost as xgb, warnings
warnings.filterwarnings('ignore')
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
TAG='main'; TRAIN_WEEKS=52

def load():
    d=b.load_complete_dataset()
    Y=d['dma-inflows'].astype(float); W=d['weather'].astype(float); C=d['calendar']
    idx=Y.index
    cal=pd.DataFrame({'hour':idx.hour,'dow':idx.dayofweek,'hol':C['Holiday'].astype(int).values},index=idx)
    return Y,W,cal,C,d['dma-properties']
def features(Y,W,cal,k):
    y=Y.iloc[:,k].values; F=pd.DataFrame(index=Y.index)
    F['hour']=cal['hour'].values; F['dow']=cal['dow'].values; F['hol']=cal['hol'].values
    for c in W.columns: F[c]=W[c].values
    lags=[]
    for L in (168,336,504,672):
        s=np.full(len(y),np.nan); s[L:]=y[:-L]; F[f'lag{L}']=s; lags.append(s)
    F['lagmean']=np.nanmean(np.vstack(lags),axis=0)
    return F,y
def monday_origins(idx,s,e):
    ts=idx.to_series()
    m=ts[(idx.dayofweek==0)&(idx.hour==0)&(idx>=pd.Timestamp(s,tz=idx.tz))&(idx<=pd.Timestamp(e,tz=idx.tz))]
    return [idx.get_loc(t) for t in m.index]

Y,W,cal,C,P=load(); idx=Y.index
origins=monday_origins(idx,'2021-03-01','2023-03-20'); H=168; K=Y.shape[1]
fn=f'fc_{TAG}.npz'
if os.path.exists(fn):
    D=dict(np.load(fn)); done=int(D['done'])
else:
    z=np.full((len(origins),K,H),np.nan); D=dict(yh=z.copy(),nv=z.copy(),q05=z.copy(),q95=z.copy(),yt=z.copy()); done=0
Fs=[features(Y,W,cal,k) for k in range(K)]
p=dict(tree_method='hist',max_depth=6,learning_rate=0.1,subsample=0.8,colsample_bytree=0.8,nthread=-1,verbosity=0)
t0=time.time()
for i in range(done,len(origins)):
    o=origins[i]
    for k in range(K):
        F,y=Fs[k]; X=F.values
        tr=np.arange(max(0,o-TRAIN_WEEKS*168),o); tr=tr[~np.isnan(y[tr])]
        te=np.arange(o,min(o+H,len(y))); n=len(te)
        D['yt'][i,k,:n]=y[te]; D['nv'][i,k,:n]=F['lagmean'].values[te]
        if len(tr)<24*7*4: continue
        m=xgb.XGBRegressor(n_estimators=150,objective='reg:absoluteerror',**p).fit(X[tr],y[tr]); D['yh'][i,k,:n]=m.predict(X[te])
        mq=xgb.XGBRegressor(n_estimators=150,objective='reg:quantileerror',quantile_alpha=np.array([0.05,0.95]),**p).fit(X[tr],y[tr])
        qq=mq.predict(X[te]); D['q05'][i,k,:n]=qq[:,0]; D['q95'][i,k,:n]=qq[:,1]
    if i%4==3 or i==len(origins)-1:
        np.savez(fn+'.tmp.npz',origins=np.array(origins),done=i+1,**{k:v for k,v in D.items() if k not in('origins','done')}); os.replace(fn+'.tmp.npz',fn)
        print(i+1,len(origins),f'{time.time()-t0:.0f}s',flush=True)
print('done -> fc_main.npz ready for Step 6 (and Steps 2/3/4).')
