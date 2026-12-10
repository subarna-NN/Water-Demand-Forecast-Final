# =====================================================================
# STEP 9 - WHOLE-DAY = JOINT STEP 
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; TAU=40.0; DECAY=6.0; SIGMA_T=3.0
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> upload it to /content first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; hodA=idx.hour.values
temp=(Wt['Temperature'] if 'Temperature' in Wt.columns else Wt.iloc[:,0]).values.astype(float); temp=np.where(np.isfinite(temp),temp,np.nanmean(temp))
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
def joint_gamma(ext_resid, halfvec):
    dm=[]
    for rr,h2 in ext_resid:
        for dd in range(7):
            sl=slice(dd*24,dd*24+24)
            if np.isfinite(rr[sl]).sum()==24: dm.append(np.nanmax(np.abs(rr[sl])/np.clip(halfvec[h2[sl]],1e-6,None)))
    return cq(np.array(dm)) if len(dm)>=20 else 1.0

rows=[]
print('[step9] rolling evaluation ...',flush=True)
for i in range(start,nO):
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; hb=hh//6
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hodA[cpos]//6
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]
    ew=np.exp(-np.repeat([(i-j) for j in ext],H)/DECAY)
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    sim_l=np.exp(-((temp[epos]-Tlag[eh])**2)/(2*SIGMA_T**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        yk=y[:n]; ok=np.isfinite(yk); yc=yh[:n]
        hC=np.zeros(24)
        for b in range(4):
            q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc); hC[b*6:(b+1)*6]=q
        hH=hcc_q(Re,eh,ew*sim_l,TAU)
        ext_resid=[(yt[j,k]-F[j,k], hodA[np.arange(O[j],O[j]+H)]) for j in ext]
        gC=joint_gamma(ext_resid,hC); gH=joint_gamma(ext_resid,hH)
        for mn,hv,gm in [('Const+ToD',hC,gC),('HCC+temp',hH,gH)]:
            for t in range(n):
                if ok[t]: rows.append((mn,i,k,t//24,int(hh[t]),float(yk[t]),float(yc[t]),float(hv[hh[t]]),float(gm)))
    if i%30==0: print('  origin',i,'/',nO,flush=True)
R=pd.DataFrame(rows,columns=['method','i','k','day','hour','y','center','half','gam'])
y=R['y'].values; c=R['center'].values; h=R['half'].values; gam=R['gam'].values
dayid=(R['i'].astype(int)*1000+R['k'].astype(int)*10+R['day'].astype(int)).values
mk={m:(R['method']==m).values for m in ['Const+ToD','HCC+temp']}
def wd_cw(mask,scale):
    s=gam[mask] if scale=='native' else np.full(mask.sum(),scale)
    lo=np.maximum(c[mask]-s*h[mask],0); hi=c[mask]+s*h[mask]
    df=pd.DataFrame({'d':dayid[mask],'cov':(y[mask]>=lo)&(y[mask]<=hi)}); return float(df.groupby('d')['cov'].all().mean()), float((hi-lo).mean())
def find_scale(mask,t=0.90):
    lo_,hi_=0.5,6.0
    for _ in range(45):
        mid=(lo_+hi_)/2; wd,_=wd_cw(mask,mid); lo_,hi_=(mid,hi_) if wd<t else (lo_,mid)
    return (lo_+hi_)/2

print('\n==== STEP 9: whole-day coverage and widths ====')
print(f"{'method':10s} {'mode':16s} {'whole-day':>10} {'width':>8}")
res={}
for m in ['Const+ToD','HCC+temp']:
    mask=mk[m]; wd0,w0=wd_cw(mask,1.0); wdn,wn=wd_cw(mask,'native')
    res[m]=dict(nojoint_cov=wd0,nojoint_w=w0,joint_cov=wdn,joint_w=wn)
    print(f"{m:10s} {'no joint':16s} {wd0:10.3f} {w0:8.3f}")
    print(f"{m:10s} {'+joint(native)':16s} {wdn:10.3f} {wn:8.3f}")
print('\n==== matched whole-day coverage = 0.90 (honest width comparison) ====')
mw={}
for m in ['Const+ToD','HCC+temp']:
    mask=mk[m]; s=find_scale(mask); wd,w=wd_cw(mask,s); mw[m]=w
    print(f"{m:10s} whole-day={wd:.3f}  width={w:.2f}  (scale={s:.2f})")
print(f"=> at equal whole-day 0.90:  Const+ToD+joint={mw['Const+ToD']:.2f}  vs  HCC+temp+joint={mw['HCC+temp']:.2f}  "
      f"({100*(mw['Const+ToD']-mw['HCC+temp'])/mw['Const+ToD']:+.1f}% ; negative=narrower=better)")
pd.DataFrame(res).T.to_csv('step9_wholeday.csv'); print('[step9] saved step9_wholeday.csv')

# ---- plots ----
cols=plt.cm.tab10(np.linspace(0,1,10))
plt.figure(figsize=(7.5,4)); x=np.arange(2); w=0.35
nj=[res['Const+ToD']['nojoint_cov'],res['HCC+temp']['nojoint_cov']]
jj=[res['Const+ToD']['joint_cov'],res['HCC+temp']['joint_cov']]
plt.bar(x-w/2,nj,w,label='no joint',color=cols[3]); plt.bar(x+w/2,jj,w,label='+ joint step',color=cols[0])
plt.axhline(0.90,color='r',ls='--',lw=1.3,label='nominal 0.90')
plt.xticks(x,['Const+ToD','HCC+temp(last-week)']); plt.ylabel('whole-day coverage'); plt.ylim(0,1)
plt.title('Whole-day fix is the generic joint step (works on baseline too)'); plt.legend(fontsize=8); plt.tight_layout(); plt.show()
plt.figure(figsize=(7,4))
labels=['per-hour\n(no joint)','+joint\n(native)','+joint\nmatched 0.90']
cvals=[res['Const+ToD']['nojoint_w'],res['Const+ToD']['joint_w'],mw['Const+ToD']]
hvals=[res['HCC+temp']['nojoint_w'],res['HCC+temp']['joint_w'],mw['HCC+temp']]
x=np.arange(3); plt.bar(x-0.19,cvals,0.38,label='Const+ToD',color=cols[3]); plt.bar(x+0.19,hvals,0.38,label='HCC+temp',color=cols[0])
plt.xticks(x,labels,fontsize=8); plt.ylabel('mean interval width'); plt.title('Widths: joint ~doubles width; HCC+temp slightly tighter at matched coverage')
plt.legend(fontsize=8); plt.tight_layout(); plt.show()
print('[step9] DONE.')
