# =====================================================================
# STEP 10 - VALIDATION-BASED HYPERPARAMETER TUNING 
# =====================================================================
import os, sys, subprocess, itertools
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import binom
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> upload it to /content first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; hodA=idx.hour.values
temp=(Wt['Temperature'] if 'Temperature' in Wt.columns else Wt.iloc[:,0]).values.astype(float); temp=np.where(np.isfinite(temp),temp,np.nanmean(temp))
def season_of(m): return ['winter','spring','summer','autumn'][(m%12)//3]
ts=idx.to_series(); monday=ts[(idx.dayofweek==0)&(idx.hour==0)&(idx>=pd.Timestamp('2021-03-01',tz=idx.tz))&(idx<=pd.Timestamp('2023-03-20',tz=idx.tz))]
O=np.array([idx.get_loc(t) for t in monday.index]); start=int(np.searchsorted(idx[O],pd.Timestamp('2021-10-04',tz=idx.tz))); nO=len(O); times=idx[O]
D=np.load('fc_main.npz'); F=D['yh']; yt=D['yt']
def cq(s,alpha=A):
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method='higher')
def wq(s,w,alpha=A):
    m=~np.isnan(s)&~np.isnan(w)&(w>0); s=s[m];w=w[m]
    if len(s)==0: return np.nan
    o=np.argsort(s); s=s[o];w=w[o]; cw=np.cumsum(w)/(w.sum()+w.max()); j=np.searchsorted(cw,1-alpha); return s[j] if j<len(s) else s[-1]
def hcc_q(Re,eh,w,tau):
    qh=np.zeros(24)
    for hr in range(24):
        mo=eh==hr; mp=(eh//6)==(hr//6); no=mo.sum(); npa=mp.sum()
        s=np.concatenate([Re[mo],Re[mp],Re]); wt=np.concatenate([w[mo],w[mp]*(tau/(no+tau)),w*(tau/(no+tau))*(tau/(npa+tau))])
        qh[hr]=wq(s,wt)
    return qh
def iscore(y,lo,hi,alpha=A): return (hi-lo)+np.where(y<lo,(2/alpha)*(lo-y),0.0)+np.where(y>hi,(2/alpha)*(y-hi),0.0)
def build_pool(i,k):
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]; eage=np.repeat([(i-j) for j in ext],H); etemp=temp[epos]
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    yh=F[i,k]; y=yt[i,k]
    if np.all(np.isnan(yh)) or np.all(np.isnan(y)): return None
    Re=np.abs((yt[ext,k]-F[ext,k]).ravel()); ok=np.isfinite(y[:n]); seas=season_of(times[i].month)
    return dict(Re=Re,eh=eh,eage=eage,etemp=etemp,Tlag=Tlag,yk=y[:n][ok],yc=yh[:n][ok],hh=hh[ok],
                cell=np.array([f"{k}|{hr}|{seas}" for hr in hh[ok]]),seas=seas,hC=None,k=k,
                Rc=np.abs((yt[list(range(i-CALW,i)),k]-F[list(range(i-CALW,i)),k]).ravel()),
                cblk=hodA[np.concatenate([np.arange(O[j],O[j]+H) for j in range(i-CALW,i)])]//6,hb=hh[ok]//6)

val_ids=list(range(start,start+24)); test_ids=list(range(start+24,nO))
print(f'[step10] validation origins={len(val_ids)}  test origins={len(test_ids)}')
pools_val=[p for i in val_ids for k in range(K) if (p:=build_pool(i,k))]

def hcc_half(p,sig,tau,decay):
    ew=np.exp(-p['eage']/decay); tsim=np.exp(-((p['etemp']-p['Tlag'][p['eh']])**2)/(2*sig**2)); return hcc_q(p['Re'],p['eh'],ew*tsim,tau)[p['hh']]
def assemble(pools,fn):
    ys,cs,hs,ck,sv=[],[],[],[],[]
    for p in pools:
        hw=fn(p); ys.append(p['yk']); cs.append(p['yc']); hs.append(hw); ck.append(p['cell']); sv.append(np.array([p['seas']]*len(p['yk'])))
    return np.concatenate(ys),np.concatenate(cs),np.concatenate(hs),np.concatenate(ck),np.concatenate(sv)
def matched_f(y,c,h,t=0.90):
    lo_,hi_=0.3,3.0
    for _ in range(35):
        f=(lo_+hi_)/2; cov=((y>=np.maximum(c-f*h,0))&(y<=c+f*h)); lo_,hi_=(f,hi_) if cov.mean()<t else (lo_,f)
    return (lo_+hi_)/2

print('[step10] grid-searching hyperparameters on VALIDATION (matched conditional UCE) ...')
grid=list(itertools.product([2.0,3.0,5.0],[20.0,40.0,80.0],[4.0,6.0,10.0])); best=None
for sig,tau,dec in grid:
    y,c,h,ck,_=assemble(pools_val,lambda p:hcc_half(p,sig,tau,dec)); f=matched_f(y,c,h)
    cov=((y>=np.maximum(c-f*h,0))&(y<=c+f*h)); cc=pd.DataFrame({'cell':ck,'cov':cov}).groupby('cell')['cov'].mean(); uce=float(np.maximum(0.90-cc,0).mean())
    if best is None or uce<best[0]: best=(uce,sig,tau,dec)
SIG,TAU,DECAY=best[1],best[2],best[3]
print(f'[step10] FROZEN from validation: sigma_T={SIG}  tau={TAU:.0f}  decay={DECAY:.0f}  (val UCE={best[0]:.4f})')

# ---- TEST-ONLY evaluation with frozen params ----
rows=[]
for i in test_ids:
    for k in range(K):
        p=build_pool(i,k)
        if p is None: continue
        hC=np.zeros(24)
        for b in range(4):
            q=cq(p['Rc'][p['cblk']==b]) if (p['cblk']==b).sum()>10 else cq(p['Rc']); hC[b*6:(b+1)*6]=q
        ew=np.exp(-p['eage']/DECAY); tsim=np.exp(-((p['etemp']-p['Tlag'][p['eh']])**2)/(2*SIG**2))
        sets={'Const+ToD':hC[p['hh']],'HCC(no temp)':hcc_q(p['Re'],p['eh'],ew,TAU)[p['hh']],'HCC+temp(frozen)':hcc_q(p['Re'],p['eh'],ew*tsim,TAU)[p['hh']]}
        for mn,hw in sets.items():
            for t in range(len(p['yk'])): rows.append((mn,p['cell'][t],p['seas'],float(p['yk'][t]),float(p['yc'][t]),float(hw[t])))
R=pd.DataFrame(rows,columns=['method','cell','season','y','center','half'])
meths=['Const+ToD','HCC(no temp)','HCC+temp(frozen)']
y=R['y'].values;c=R['center'].values;h=R['half'].values; ck=R['cell'].values; sv=R['season'].values; mk={m:(R['method']==m).values for m in meths}
cc_n=pd.DataFrame({'cell':ck[mk['Const+ToD']]}).groupby('cell').size().values; nf=binom.cdf(np.ceil(0.85*cc_n)-1,cc_n,0.90).mean()
def cov_at(m,f): lo=np.maximum(c[m]-f*h[m],0); hi=c[m]+f*h[m]; return (y[m]>=lo)&(y[m]<=hi),(hi-lo)
def fcl(m,cv): return float((pd.DataFrame({'cell':ck[m],'cov':cv}).groupby('cell')['cov'].mean()<0.85).mean())
def win(m): lo=np.maximum(c[m]-h[m],0); hi=c[m]+h[m]; return float(np.mean(iscore(y[m],lo,hi)))
def ff(m,t=0.90):
    lo_,hi_=0.3,3.0
    for _ in range(40):
        mid=(lo_+hi_)/2; cov,_=cov_at(m,mid); lo_,hi_=(mid,hi_) if cov.mean()<t else (lo_,mid)
    return (lo_+hi_)/2
print(f"\n==== STEP 10: TEST-ONLY results (noise floor {nf*100:.1f}%) ====")
print('NATIVE:'); print(f"{'method':18s} {'cov':>6} {'width':>7} {'fail%':>6} {'spring':>7} {'Winkler':>8}")
nat={}; mat={}
for m in meths:
    mask=mk[m]; cov,w=cov_at(mask,1.0); nat[m]=fcl(mask,cov)*100
    print(f"{m:18s} {cov.mean():6.3f} {w.mean():7.3f} {nat[m]:6.1f} {cov[sv[mask]=='spring'].mean():7.3f} {win(mask):8.2f}")
print('\nMATCHED to 0.90:'); print(f"{'method':18s} {'width':>7} {'fail%':>6} {'spring':>7}")
for m in meths:
    mask=mk[m]; f=ff(mask); cov,w=cov_at(mask,f); mat[m]=fcl(mask,cov)*100
    print(f"{m:18s} {w.mean():7.3f} {mat[m]:6.1f} {cov[sv[mask]=='spring'].mean():7.3f}")
pd.DataFrame({'method':meths,'native_fail%':[nat[m] for m in meths],'matched_fail%':[mat[m] for m in meths]}).to_csv('step10_validation.csv',index=False)
print(f"[step10] saved step10_validation.csv  (frozen: sigma_T={SIG}, tau={TAU:.0f}, decay={DECAY:.0f})")

# ---- plot ----
cols=plt.cm.tab10(np.linspace(0,1,10)); x=np.arange(len(meths)); w=0.38
plt.figure(figsize=(7.5,4.2))
plt.bar(x-w/2,[nat[m] for m in meths],w,label='native',color=cols[0])
plt.bar(x+w/2,[mat[m] for m in meths],w,label='matched to 0.90',color=cols[1])
plt.axhline(nf*100,color='r',ls='--',lw=1.3,label=f'noise floor (~{nf*100:.0f}%)')
plt.xticks(x,['Const+ToD','HCC\n(no temp)','HCC+temp\n(frozen)'],fontsize=8)
plt.ylabel('cells < 0.85 (%)'); plt.title(f'Held-out TEST, hyperparams frozen on validation (sig={SIG:.0f},tau={TAU:.0f},decay={DECAY:.0f})')
plt.legend(fontsize=8); plt.tight_layout(); plt.show()
print('[step10] DONE.')
