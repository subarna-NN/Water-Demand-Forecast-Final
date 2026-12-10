# =====================================================================
# STEP 12 - GIBBS-CHERIAN-CANDES baseline
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import QuantileRegressor
from scipy.stats import binom
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; SIG=3.0; TAU=20.0; DECAY=10.0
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
EYE=np.eye(24)
def gcc_half(Re,eh,etemp,hh_test,Ttest_hh):   # GCC: quantile regression of |resid| on [hour onehot, temp, temp^2]
    mu=etemp.mean(); sd=etemp.std() if etemp.std()>1e-6 else 1.0
    z=(etemp-mu)/sd; Phi=np.column_stack([EYE[eh],z,z**2])
    try:
        qr=QuantileRegressor(quantile=1-A,alpha=0.0,solver='highs').fit(Phi,Re)
        zt=(Ttest_hh-mu)/sd; return np.maximum(qr.predict(np.column_stack([EYE[hh_test],zt,zt**2])),0.0)
    except Exception:
        return np.array([cq(Re[eh==hr]) if (eh==hr).sum()>10 else cq(Re) for hr in hh_test])
test_ids=list(range(start+24,nO)); rows=[]
print('[step12] GCC eval (~5 min) ...',flush=True)
for i in test_ids:
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; seas=season_of(times[i].month)
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); chh=hodA[cpos]
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]; eage=np.repeat([(i-j) for j in ext],H); etemp=temp[epos]
    ew=np.exp(-eage/DECAY)
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    tsim=np.exp(-((etemp-Tlag[eh])**2)/(2*SIG**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        yk=y[:n]; ok=np.isfinite(yk); yc=yh[:n]; mok=np.isfinite(Re)
        gh=gcc_half(Re[mok],eh[mok],etemp[mok],hh,Tlag[hh])
        hHt=hcc_q(Re,eh,ew*tsim,TAU)[hh]
        hCh=np.array([cq(Rc[chh==hr]) if (chh==hr).sum()>10 else cq(Rc) for hr in range(24)])[hh]
        for mn,hw in {'Const+PerHour':hCh,'GCC(hour+temp)':gh,'HCC+temp(ours)':hHt}.items():
            for t in range(n):
                if ok[t]: rows.append((mn,k,int(hh[t]),seas,float(yk[t]),float(yc[t]),float(hw[t])))
    if i%20==0: print('  origin',i,flush=True)
R=pd.DataFrame(rows,columns=['method','k','hour','season','y','center','half'])
order=['Const+PerHour','GCC(hour+temp)','HCC+temp(ours)']
y=R['y'].values;c=R['center'].values;h=R['half'].values; ck=(R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']).values; sv=R['season'].values
mk={m:(R['method']==m).values for m in order}
cc_n=pd.DataFrame({'cell':ck[mk['Const+PerHour']]}).groupby('cell').size().values; nf=binom.cdf(np.ceil(0.85*cc_n)-1,cc_n,0.90).mean()
def cov_at(m,f): lo=np.maximum(c[m]-f*h[m],0); hi=c[m]+f*h[m]; return (y[m]>=lo)&(y[m]<=hi),(hi-lo)
def fcl(m,cv): return float((pd.DataFrame({'cell':ck[m],'cov':cv}).groupby('cell')['cov'].mean()<0.85).mean())
def win(m): lo=np.maximum(c[m]-h[m],0); hi=c[m]+h[m]; return float(np.mean(iscore(y[m],lo,hi)))
def ff(m,t=0.90):
    lo_,hi_=0.3,3.0
    for _ in range(40):
        mid=(lo_+hi_)/2; cov,_=cov_at(m,mid); lo_,hi_=(mid,hi_) if cov.mean()<t else (lo_,mid)
    return (lo_+hi_)/2
print(f"\n==== STEP 12: GCC baseline (held-out test; noise floor {nf*100:.1f}%) ====")
print('NATIVE:'); print(f"{'method':18s} {'cov':>6} {'width':>7} {'fail%':>6} {'spring':>7} {'Winkler':>8}")
nat=[];mat=[]
for m in order:
    mask=mk[m]; cov,w=cov_at(mask,1.0); ffn=fcl(mask,cov)*100; nat.append(ffn)
    print(f"{m:18s} {cov.mean():6.3f} {w.mean():7.3f} {ffn:6.1f} {cov[sv[mask]=='spring'].mean():7.3f} {win(mask):8.2f}")
print('\nMATCHED to 0.90:'); print(f"{'method':18s} {'width':>7} {'fail%':>6} {'spring':>7}")
for m in order:
    mask=mk[m]; f=ff(mask); cov,w=cov_at(mask,f); ffm=fcl(mask,cov)*100; mat.append(ffm)
    print(f"{m:18s} {w.mean():7.3f} {ffm:6.1f} {cov[sv[mask]=='spring'].mean():7.3f}")
pd.DataFrame({'method':order,'native_fail%':nat,'matched_fail%':mat}).to_csv('step12_gcc.csv',index=False); print('[step12] saved step12_gcc.csv')
cols=plt.cm.tab10(np.linspace(0,1,10))
plt.figure(figsize=(7.5,4.2)); x=np.arange(3); w=0.38
plt.bar(x-w/2,nat,w,label='native',color=cols[0]); plt.bar(x+w/2,mat,w,label='matched 0.90',color=cols[1])
plt.axhline(nf*100,color='r',ls='--',lw=1.3,label=f'noise floor (~{nf*100:.0f}%)')
plt.xticks(x,order,fontsize=8); plt.ylabel('cells < 0.85 (%)'); plt.title('Item 5: HCC+temp vs GCC (conditional on hour+temp), held-out test')
for i,v in enumerate(nat): plt.text(i-w/2,v+0.3,f'{v:.1f}',ha='center',fontsize=7)
for i,v in enumerate(mat): plt.text(i+w/2,v+0.3,f'{v:.1f}',ha='center',fontsize=7)
plt.legend(fontsize=8); plt.tight_layout(); plt.show()
print('[step12] DONE.')
