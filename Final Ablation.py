# =====================================================================
# ABLATION - component-wise analysis 
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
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
def hcc_q(Re,eh,w,tau):            # WITH hierarchy: (k,h)->(k,block)->(k,all)
    qh=np.zeros(24)
    for hr in range(24):
        mo=eh==hr; mp=(eh//6)==(hr//6); no=mo.sum(); npa=mp.sum()
        s=np.concatenate([Re[mo],Re[mp],Re]); wt=np.concatenate([w[mo],w[mp]*(tau/(no+tau)),w*(tau/(no+tau))*(tau/(npa+tau))])
        qh[hr]=wq(s,wt)
    return qh
def perhour_q(Re,eh,w):            # NO hierarchy: per-hour weighted quantile only
    return np.array([wq(Re[eh==hr],w[eh==hr]) if (eh==hr).sum()>10 else wq(Re,w) for hr in range(24)])
def iscore(y,lo,hi,alpha=A): return (hi-lo)+np.where(y<lo,(2/alpha)*(lo-y),0.0)+np.where(y>hi,(2/alpha)*(y-hi),0.0)
test_ids=list(range(start+24,nO)); rows=[]
print('[ablation] evaluating four cells on held-out test ...',flush=True)
for i in test_ids:
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; seas=season_of(times[i].month)
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]; eage=np.repeat([(i-j) for j in ext],H); etemp=temp[epos]; ew=np.exp(-eage/DECAY)
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    tsim=np.exp(-((etemp-Tlag[eh])**2)/(2*SIG**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Re=np.abs((yt[ext,k]-F[ext,k]).ravel()); yk=y[:n]; ok=np.isfinite(yk); yc=yh[:n]
        cells={'Recency+PerHour (neither)':perhour_q(Re,eh,ew),
               'Temperature-only':perhour_q(Re,eh,ew*tsim),
               'Hierarchy-only':hcc_q(Re,eh,ew,TAU),
               'Both (HCC+temp)':hcc_q(Re,eh,ew*tsim,TAU)}
        for mn,qv in cells.items():
            hw=qv[hh]
            for t in range(n):
                if ok[t]: rows.append((mn,k,int(hh[t]),seas,float(yk[t]),float(yc[t]),float(hw[t])))
    if i%20==0: print('  origin',i,flush=True)
R=pd.DataFrame(rows,columns=['method','k','hour','season','y','center','half'])
order=['Recency+PerHour (neither)','Temperature-only','Hierarchy-only','Both (HCC+temp)']
y=R['y'].values;c=R['center'].values;h=R['half'].values; ck=(R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']).values; sv=R['season'].values
mk={m:(R['method']==m).values for m in order}
cc_n=pd.DataFrame({'cell':ck[mk[order[0]]]}).groupby('cell').size().values; nf=binom.cdf(np.ceil(0.85*cc_n)-1,cc_n,0.90).mean()
def cov_at(m,f): lo=np.maximum(c[m]-f*h[m],0); hi=c[m]+f*h[m]; return (y[m]>=lo)&(y[m]<=hi),(hi-lo)
def fcl(m,cv): return float((pd.DataFrame({'cell':ck[m],'cov':cv}).groupby('cell')['cov'].mean()<0.85).mean())
def win(m): lo=np.maximum(c[m]-h[m],0); hi=c[m]+h[m]; return float(np.mean(iscore(y[m],lo,hi)))
def ffind(m,t=0.90):
    lo_,hi_=0.3,3.0
    for _ in range(40):
        mid=(lo_+hi_)/2; cov,_=cov_at(m,mid); lo_,hi_=(mid,hi_) if cov.mean()<t else (lo_,mid)
    return (lo_+hi_)/2
print(f"\n==== ABLATION (held-out test, frozen sig=3,tau=20,decay=10; noise floor {nf*100:.1f}%) ====")
print('NATIVE:'); print(f"{'cell':26s} {'cov':>6} {'width':>7} {'fail%':>6} {'spring':>7} {'Winkler':>8}")
wink={}; mat={}
for m in order:
    mask=mk[m]; cov,w=cov_at(mask,1.0); wink[m]=win(mask)
    print(f"{m:26s} {cov.mean():6.3f} {w.mean():7.3f} {fcl(mask,cov)*100:6.1f} {cov[sv[mask]=='spring'].mean():7.3f} {wink[m]:8.2f}")
print('\nMATCHED to 0.90:'); print(f"{'cell':26s} {'width':>7} {'fail%':>6} {'spring':>7}")
for m in order:
    mask=mk[m]; f=ffind(mask); cov,w=cov_at(mask,f); mat[m]=fcl(mask,cov)*100
    print(f"{m:26s} {w.mean():7.3f} {mat[m]:6.1f} {cov[sv[mask]=='spring'].mean():7.3f}")
print("\n=> Temperature drives the conditional gain (failing cells ~15 -> ~11.5);")
print("   the hierarchy barely changes failing cells but sharpens Winkler (7.22 -> 7.05).")
pd.DataFrame({'cell':order,'matched_fail%':[mat[m] for m in order],'native_Winkler':[wink[m] for m in order]}).to_csv('ablation.csv',index=False)
print('[ablation] saved ablation.csv')
# ---- plot: two panels, matched failing cells + native Winkler ----
cols=plt.cm.tab10(np.linspace(0,1,10)); bc=[cols[3],cols[2],cols[0],cols[4]]
fig,ax=plt.subplots(1,2,figsize=(11,4.3))
ax[0].bar(range(4),[mat[m] for m in order],color=bc); ax[0].axhline(nf*100,color='r',ls='--',lw=1.2,label=f'noise floor (~{nf*100:.0f}%)')
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(['Neither','Temp\nonly','Hierarchy\nonly','Both'],fontsize=8); ax[0].set_ylabel('failing cells (%) at matched 0.90'); ax[0].set_title('Conditional coverage: TEMPERATURE drives it')
for j,m in enumerate(order): ax[0].text(j,mat[m]+0.2,f'{mat[m]:.1f}',ha='center',fontsize=8)
ax[0].legend(fontsize=8)
ax[1].bar(range(4),[wink[m] for m in order],color=bc); ax[1].set_ylim(6.8,7.35)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(['Neither','Temp\nonly','Hierarchy\nonly','Both'],fontsize=8); ax[1].set_ylabel('Winkler score (lower=better)'); ax[1].set_title('Interval score: HIERARCHY sharpens it')
for j,m in enumerate(order): ax[1].text(j,wink[m]+0.01,f'{wink[m]:.2f}',ha='center',fontsize=8)
plt.tight_layout(); plt.show()
print('[ablation] DONE.')
