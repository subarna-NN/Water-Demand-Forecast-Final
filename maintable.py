# =====================================================================
# STEP 11 - MAIN RESULTS TABLE: stronger baselines
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import binom
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; SIG=3.0; TAU=20.0; DECAY=10.0   # frozen from validation (step10)
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> upload it to /content first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; names=list(Y.columns); hodA=idx.hour.values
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
test_ids=set(range(start+24,nO)); rows=[]; aci={}
print('[step11] rolling evaluation (ACI warms up from first origin; test recorded only) ...',flush=True)
for i in range(start,nO):
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; hb=hh//6; seas=season_of(times[i].month)
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); chh=hodA[cpos]; cblk=chh//6
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]; eage=np.repeat([(i-j) for j in ext],H); etemp=temp[epos]
    ew=np.exp(-eage/DECAY)
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    tsim=np.exp(-((etemp-Tlag[eh])**2)/(2*SIG**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        yk=y[:n]; ok=np.isfinite(yk); yc=yh[:n]
        hCb=np.zeros(24)
        for b in range(4):
            q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc); hCb[b*6:(b+1)*6]=q
        hCh=np.array([cq(Rc[chh==hr]) if (chh==hr).sum()>10 else cq(Rc) for hr in range(24)])
        hRb=np.zeros(24)
        for b in range(4):
            mbe=(eh//6)==b; hRb[b*6:(b+1)*6]=wq(Re[mbe],ew[mbe]) if mbe.sum()>10 else wq(Re,ew)
        hRh=np.array([wq(Re[eh==hr],ew[eh==hr]) if (eh==hr).sum()>10 else wq(Re,ew) for hr in range(24)])
        hAb=np.zeros(24)
        for b in range(4):
            al=aci.get((k,b),A); hAb[b*6:(b+1)*6]=cq(Rc[cblk==b],al) if (cblk==b).sum()>10 else cq(Rc,al)
        hH=hcc_q(Re,eh,ew,TAU); hHt=hcc_q(Re,eh,ew*tsim,TAU)
        sets={'Const+ToD(4-blk)':hCb[hh],'Const+PerHour':hCh[hh],'Recency+ToD(4-blk)':hRb[hh],
              'Recency+PerHour':hRh[hh],'ACI+ToD':hAb[hh],'HCC(no temp)':hH[hh],'HCC+temp(ours)':hHt[hh]}
        if i in test_ids:
            for mn,hw in sets.items():
                for t in range(n):
                    if ok[t]: rows.append((mn,k,int(hh[t]),seas,float(yk[t]),float(yc[t]),float(hw[t])))
        for b in range(4):
            mb=hb==b
            if mb.sum()>0:
                lo=np.maximum(yc[mb]-hAb[b*6],0); hi=yc[mb]+hAb[b*6]; rz=((yk[mb]>=lo)&(yk[mb]<=hi)).mean()
                aci[(k,b)]=float(np.clip(aci.get((k,b),A)+0.03*(A-(1-rz)),0.01,0.30))
    if i%25==0: print('  origin',i,'/',nO,flush=True)
R=pd.DataFrame(rows,columns=['method','k','hour','season','y','center','half'])
order=['Const+ToD(4-blk)','Const+PerHour','Recency+ToD(4-blk)','Recency+PerHour','ACI+ToD','HCC(no temp)','HCC+temp(ours)']
y=R['y'].values;c=R['center'].values;h=R['half'].values; ck=(R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']).values; sv=R['season'].values
mk={m:(R['method']==m).values for m in order}
cc_n=pd.DataFrame({'cell':ck[mk['Const+ToD(4-blk)']]}).groupby('cell').size().values; nf=binom.cdf(np.ceil(0.85*cc_n)-1,cc_n,0.90).mean()
def cov_at(m,f): lo=np.maximum(c[m]-f*h[m],0); hi=c[m]+f*h[m]; return (y[m]>=lo)&(y[m]<=hi),(hi-lo)
def fcl(m,cv): return float((pd.DataFrame({'cell':ck[m],'cov':cv}).groupby('cell')['cov'].mean()<0.85).mean())
def win(m): lo=np.maximum(c[m]-h[m],0); hi=c[m]+h[m]; return float(np.mean(iscore(y[m],lo,hi)))
def ffind(m,t=0.90):
    lo_,hi_=0.3,3.0
    for _ in range(40):
        mid=(lo_+hi_)/2; cov,_=cov_at(m,mid); lo_,hi_=(mid,hi_) if cov.mean()<t else (lo_,mid)
    return (lo_+hi_)/2
print(f"\n==== STEP 11 MAIN TABLE (held-out test, frozen sig=3,tau=20,decay=10; noise floor {nf*100:.1f}%) ====")
nat=[]; mat=[]
print('NATIVE:'); print(f"{'method':20s} {'cov':>6} {'width':>7} {'fail%':>6} {'spring':>7} {'Winkler':>8}")
for m in order:
    mask=mk[m]; cov,w=cov_at(mask,1.0); ff=fcl(mask,cov)*100; nat.append(ff)
    print(f"{m:20s} {cov.mean():6.3f} {w.mean():7.3f} {ff:6.1f} {cov[sv[mask]=='spring'].mean():7.3f} {win(mask):8.2f}")
print('\nMATCHED to 0.90 (headline):'); print(f"{'method':20s} {'width':>7} {'fail%':>6} {'spring':>7}")
for m in order:
    mask=mk[m]; f=ffind(mask); cov,w=cov_at(mask,f); ff=fcl(mask,cov)*100; mat.append(ff)
    print(f"{m:20s} {w.mean():7.3f} {ff:6.1f} {cov[sv[mask]=='spring'].mean():7.3f}")
pd.DataFrame({'method':order,'native_fail%':nat,'matched_fail%':mat}).to_csv('step11_maintable.csv',index=False)
print('[step11] saved step11_maintable.csv')
# ---- plot: matched failing cells by method ----
cols=plt.cm.tab10(np.linspace(0,1,10))
colors=[cols[3]]*6+[cols[2]]  # highlight ours
plt.figure(figsize=(9,4.4)); plt.bar(range(len(order)),mat,color=colors)
plt.axhline(nf*100,color='r',ls='--',lw=1.3,label=f'noise floor (~{nf*100:.0f}%)')
plt.xticks(range(len(order)),[m.replace('+','+\n').replace('(','\n(') for m in order],fontsize=7)
plt.ylabel('cells < 0.85 (%) at matched 0.90'); plt.title('Main table: HCC+temp vs stronger per-hour baselines (held-out test)')
for i,v in enumerate(mat): plt.text(i,v+0.3,f'{v:.1f}',ha='center',fontsize=8)
plt.legend(fontsize=8); plt.tight_layout(); plt.show()
print('[step11] DONE.')
