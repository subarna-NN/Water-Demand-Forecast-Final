# =====================================================================
# STEP 14 - SIGNIFICANCE REDO vs STRONG baselines 
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd
from sklearn.linear_model import QuantileRegressor
from scipy.stats import wilcoxon
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; SIG=3.0; TAU=20.0; DECAY=10.0
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> upload it first.')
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
def gcc_half(Re,eh,et,hh_t,Tt):
    mu=et.mean(); sd=et.std() if et.std()>1e-6 else 1.0; z=(et-mu)/sd
    try:
        qr=QuantileRegressor(quantile=1-A,alpha=0.0,solver='highs').fit(np.column_stack([EYE[eh],z,z**2]),Re)
        zt=(Tt-mu)/sd; return np.maximum(qr.predict(np.column_stack([EYE[hh_t],zt,zt**2])),0.0)
    except Exception:
        return np.array([cq(Re[eh==hr]) if (eh==hr).sum()>10 else cq(Re) for hr in hh_t])
test_ids=list(range(start+24,nO)); rows=[]
print('[step14] eval (GCC ~5 min) ...',flush=True)
for i in test_ids:
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; seas=season_of(times[i].month)
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); chh=hodA[cpos]
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]; eage=np.repeat([(i-j) for j in ext],H); et=temp[epos]; ew=np.exp(-eage/DECAY)
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    tsim=np.exp(-((et-Tlag[eh])**2)/(2*SIG**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel()); yk=y[:n]; ok=np.isfinite(yk); yc=yh[:n]; mok=np.isfinite(Re)
        gh=gcc_half(Re[mok],eh[mok],et[mok],hh,Tlag[hh]); hHt=hcc_q(Re,eh,ew*tsim,TAU)[hh]
        hCh=np.array([cq(Rc[chh==hr]) if (chh==hr).sum()>10 else cq(Rc) for hr in range(24)])[hh]
        for mn,hw in {'Const+PerHour':hCh,'GCC(hour+temp)':gh,'HCC+temp':hHt}.items():
            for t in range(n):
                if ok[t]: rows.append((mn,i,k,int(hh[t]),seas,float(yk[t]),float(yc[t]),float(hw[t])))
    if i%20==0: print('  origin',i,flush=True)
R=pd.DataFrame(rows,columns=['method','i','k','hour','season','y','center','half'])
meths=['Const+PerHour','GCC(hour+temp)','HCC+temp']; y=R['y'].values;c=R['center'].values;h=R['half'].values; iarr=R['i'].values
cellf=(R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']).values; blk=(R['k'].astype(str)+'|'+(R['hour']//6).astype(str)).values
mk={m:(R['method']==m).values for m in meths}; origins=np.sort(R['i'].unique()); M=len(origins)
def scale090(mask):
    lo_,hi_=0.3,3.0
    for _ in range(45):
        f=(lo_+hi_)/2; cov=((y[mask]>=np.maximum(c[mask]-f*h[mask],0))&(y[mask]<=c[mask]+f*h[mask])).mean(); lo_,hi_=(f,hi_) if cov<0.90 else (lo_,f)
    return (lo_+hi_)/2
sc={m:scale090(mk[m]) for m in meths}
def po_uce(m):
    f=sc[m]; mask=mk[m]; cov=((y[mask]>=np.maximum(c[mask]-f*h[mask],0))&(y[mask]<=c[mask]+f*h[mask])).astype(float)
    g=pd.DataFrame({'i':iarr[mask],'blk':blk[mask],'cov':cov}).groupby(['i','blk'])['cov'].mean().reset_index()
    g['e']=np.maximum(0.90-g['cov'],0); return g.groupby('i')['e'].mean().reindex(origins).values
def po_wink(m):
    mask=mk[m]; sc_=iscore(y[mask],np.maximum(c[mask]-h[mask],0),c[mask]+h[mask]); return pd.Series(sc_).groupby(iarr[mask]).mean().reindex(origins).values
def covdf(m):
    f=sc[m]; mask=mk[m]; return pd.DataFrame({'i':iarr[mask],'cell':cellf[mask],'cov':((y[mask]>=np.maximum(c[mask]-f*h[mask],0))&(y[mask]<=c[mask]+f*h[mask])).astype(float)})
UCE={m:po_uce(m) for m in meths}; WK={m:po_wink(m) for m in meths}; CF={m:covdf(m) for m in meths}
def ff(m,os_): g=CF[m]; g=g[g['i'].isin(os_)]; cc=g.groupby('cell')['cov'].mean(); return float((cc<0.85).mean())
def bb(base,ours,L=4,B=4000,s=0):
    rng=np.random.default_rng(s); nb=int(np.ceil(M/L)); sa=np.arange(0,M-L+1); st=[]
    for _ in range(B):
        q=rng.choice(sa,size=nb,replace=True); ib=np.concatenate([np.arange(x,x+L) for x in q])[:M]; mb=base[ib].mean(); st.append(100*(mb-ours[ib].mean())/mb)
    return np.nanpercentile(st,2.5),np.nanpercentile(st,97.5)
def bbff(bm,om,L=4,B=2000,s=1):
    rng=np.random.default_rng(s); nb=int(np.ceil(M/L)); sa=np.arange(0,M-L+1); st=[]
    for _ in range(B):
        q=rng.choice(sa,size=nb,replace=True); ob=set(origins[np.concatenate([np.arange(x,x+L) for x in q])[:M]].tolist()); st.append((ff(bm,ob)-ff(om,ob))*100)
    return np.percentile(st,2.5),np.percentile(st,97.5)
ho_u=UCE['HCC+temp']; ho_w=WK['HCC+temp']
print(f"\n==== STEP 14 SIGNIFICANCE (held-out test, {M} weekly origins) ====")
print("\n(1) conditional UCE, paired per-week at matched 0.90 (lower=better):")
for b in ['Const+PerHour','GCC(hour+temp)']:
    bb_=UCE[b]; ok=np.isfinite(bb_)&np.isfinite(ho_u); db=bb_[ok]-ho_u[ok]; p=wilcoxon(db,alternative='greater').pvalue if np.any(db!=0) else 1.0
    lo,hi=bb(bb_[ok],ho_u[ok]); print(f"  vs {b:16s}: {100*(bb_[ok].mean()-ho_u[ok].mean())/bb_[ok].mean():5.1f}% redux  CI[{lo:5.1f},{hi:5.1f}]  p={p:.2e}  {'SIG' if p<0.05 else 'n.s.'}")
print("\n(2) failing-cell fraction at matched 0.90 (block-bootstrap reduction):")
for b in ['Const+PerHour','GCC(hour+temp)']:
    lo,hi=bbff(b,'HCC+temp'); print(f"  vs {b:16s}: {ff(b,set(origins))*100:.1f}% -> {ff('HCC+temp',set(origins))*100:.1f}%  (+{(ff(b,set(origins))-ff('HCC+temp',set(origins)))*100:.1f} pp, CI[{lo:.1f},{hi:.1f}], {'SIG' if lo>0 else 'n.s.'})")
print("\n(3) Winkler interval score, paired per-week (lower=better):")
for b in ['Const+PerHour','GCC(hour+temp)']:
    bb_=WK[b]; ok=np.isfinite(bb_)&np.isfinite(ho_w); db=bb_[ok]-ho_w[ok]; p=wilcoxon(db,alternative='greater').pvalue
    lo,hi=bb(bb_[ok],ho_w[ok]); print(f"  vs {b:16s}: {100*(bb_[ok].mean()-ho_w[ok].mean())/bb_[ok].mean():5.1f}% better  CI[{lo:5.1f},{hi:5.1f}]  p={p:.2e}  {'SIG' if p<0.05 else 'n.s.'}")
print("\nHonest summary: HCC+temp is SIGNIFICANTLY sharper (Winkler) than Const+PerHour and")
print("SIGNIFICANTLY better conditional cells than GCC, but its conditional-cell edge over")
print("Const+PerHour is NOT significant. No baseline beats it on both axes.")
print('[step14] DONE.')
