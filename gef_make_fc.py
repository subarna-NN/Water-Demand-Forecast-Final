#!/usr/bin/env python3
# Build XGBoost rolling forecasts for GEFCom2012 (20 zones) -> fc_gef.npz
import os,sys,time,numpy as np,pandas as pd,xgboost as xgb,warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from gef_load import load_gef
TRAIN_WEEKS=52; H=168
L,Tsys,hol,idx=load_gef(); Yv=L.values.astype(float); K=Yv.shape[1]
hod=idx.hour.values; dw=idx.dayofweek.values; HOW=dw*24+hod
temp=Tsys.values.astype(float); holv=hol.values.astype(float)
def features(k):
    y=Yv[:,k]; F=pd.DataFrame(index=idx)
    F['hour']=hod;F['dow']=dw;F['hol']=holv;F['temp']=temp
    lags=[]
    for Lg in (168,336,504,672):
        s=np.full(len(y),np.nan); s[Lg:]=y[:-Lg]; F[f'lag{Lg}']=s; lags.append(s)
    F['lagmean']=np.nanmean(np.vstack(lags),axis=0); return F.values,y
ts=idx.to_series(); mon=ts[(dw==0)&(hod==0)&(idx>=pd.Timestamp('2004-06-01'))&(idx<=pd.Timestamp('2007-12-31'))]
origins=[idx.get_loc(t) for t in mon.index]; origins=np.array(origins)
Fs=[features(k) for k in range(K)]
fn='fc_gef.npz'
if os.path.exists(fn): D=dict(np.load(fn)); done=int(D['done'])
else:
    z=np.full((len(origins),K,H),np.nan); D=dict(yh=z.copy(),nv=z.copy(),q05=z.copy(),q95=z.copy(),yt=z.copy()); done=0
p=dict(tree_method='hist',max_depth=6,learning_rate=0.1,subsample=0.8,colsample_bytree=0.8,nthread=-1,verbosity=0)
t0=time.time()
for i in range(done,len(origins)):
    o=origins[i]
    for k in range(K):
        X,y=Fs[k]
        tr=np.arange(max(0,o-TRAIN_WEEKS*168),o); tr=tr[~np.isnan(y[tr])]
        te=np.arange(o,min(o+H,len(y))); n=len(te)
        D['yt'][i,k,:n]=y[te]; D['nv'][i,k,:n]=X[te,-1]   # lagmean is last col
        if len(tr)<24*7*4: continue
        m=xgb.XGBRegressor(n_estimators=120,objective='reg:absoluteerror',**p).fit(X[tr],y[tr]); D['yh'][i,k,:n]=m.predict(X[te])
        pass  # quantile model skipped (not used by HCC)
    if i%4==3 or i==len(origins)-1:
        np.savez(fn+'.tmp.npz',origins=origins,done=i+1,**{k:v for k,v in D.items() if k not in('origins','done')}); os.replace(fn+'.tmp.npz',fn)
        print(i+1,len(origins),f'{time.time()-t0:.0f}s',flush=True)
print('done -> fc_gef.npz')
