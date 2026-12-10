# =====================================================================
# STEP 8 - TEMPERATURE-LEAKAGE FIX  (deployable main result)
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import binom
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; TAU=40.0; DECAY=6.0; SIGMA_T=3.0
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> upload it to /content first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; names=list(Y.columns); hodA=idx.hour.values
temp=(Wt['Temperature'] if 'Temperature' in Wt.columns else Wt.iloc[:,0]).values.astype(float)
temp=np.where(np.isfinite(temp),temp,np.nanmean(temp))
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

rows=[]   # method,k,hour,season,y,center,half
print('[step8] rolling evaluation ...',flush=True)
for i in range(start,nO):
    o=O[i]; pos=np.arange(o,min(o+H,len(idx))); n=len(pos); hh=hodA[pos]; hb=hh//6; seas=season_of(times[i].month)
    ci=list(range(i-CALW,i)); cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hodA[cpos]//6
    ext=list(range(max(0,i-EXTW),i)); epos=np.concatenate([np.arange(O[j],O[j]+H) for j in ext]); eh=hodA[epos]
    ew=np.exp(-np.repeat([(i-j) for j in ext],H)/DECAY)
    # test-week temperature: ORACLE = this week (future info); LAG = last week (deployable)
    Tora=np.array([np.nanmean(temp[pos][hh==hr]) if (hh==hr).any() else np.nanmean(temp[pos]) for hr in range(24)])
    ppos=np.arange(O[i-1],O[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    sim_o=np.exp(-((temp[epos]-Tora[eh])**2)/(2*SIGMA_T**2))
    sim_l=np.exp(-((temp[epos]-Tlag[eh])**2)/(2*SIGMA_T**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        yk=y[:n]; ok=np.isfinite(yk); yc=yh[:n]
        half=np.zeros(n)
        for b in range(4):
            q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc); half[hb==b]=q
        sets={'Const+ToD':half.copy(),
              'HCC(no temp)':hcc_q(Re,eh,ew,TAU)[hh],
              'HCC+temp(last-week)':hcc_q(Re,eh,ew*sim_l,TAU)[hh],
              'HCC+temp(oracle)':hcc_q(Re,eh,ew*sim_o,TAU)[hh]}
        for mn,hw in sets.items():
            for t in range(n):
                if ok[t]: rows.append((mn,k,int(hh[t]),seas,float(yk[t]),float(yc[t]),float(hw[t])))
    if i%20==0: print('  origin',i,'/',nO,flush=True)
R=pd.DataFrame(rows,columns=['method','k','hour','season','y','center','half'])
meths=['Const+ToD','HCC(no temp)','HCC+temp(last-week)','HCC+temp(oracle)']
y=R['y'].values; c=R['center'].values; h=R['half'].values
cellkey=(R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']).values
seasv=R['season'].values; mk={m:(R['method']==m).values for m in meths}
def cov_at(mask,f):
    lo=np.maximum(c[mask]-f*h[mask],0); hi=c[mask]+f*h[mask]; return (y[mask]>=lo)&(y[mask]<=hi),(hi-lo)
def failcells(mask,covv):
    df=pd.DataFrame({'cell':cellkey[mask],'cov':covv}); cc=df.groupby('cell')['cov'].mean(); return float((cc<0.85).mean())
def find_f(mask,t=0.90):
    lo_,hi_=0.3,3.0
    for _ in range(40):
        mid=(lo_+hi_)/2; cov,_=cov_at(mask,mid); lo_,hi_=(mid,hi_) if cov.mean()<t else (lo_,mid)
    return (lo_+hi_)/2
cc_n=pd.DataFrame({'cell':cellkey[mk['Const+ToD']]}).groupby('cell').size().values
nf90=binom.cdf(np.ceil(0.85*cc_n)-1,cc_n,0.90).mean()

print('\n==== STEP 8: temperature-leakage fix (water) ====')
print('NATIVE (each method own coverage):')
print(f"{'method':22s} {'cov':>6} {'width':>7} {'fail%':>6} {'spring':>7}")
nat_ff=[]; spring=[]
for m in meths:
    mask=mk[m]; cov,w=cov_at(mask,1.0); ff=failcells(mask,cov)*100; sp=cov[seasv[mask]=='spring'].mean()
    nat_ff.append(ff); spring.append(sp); print(f"{m:22s} {cov.mean():6.3f} {w.mean():7.3f} {ff:6.1f} {sp:7.3f}")
print(f"noise floor (cells <0.85 by chance at true 0.90): {nf90*100:.1f}%")
print('\nMATCHED to 0.90 marginal coverage (honest comparison):')
print(f"{'method':22s} {'cov':>6} {'width':>7} {'fail%':>6} {'spring':>7}")
mat_ff=[]
for m in meths:
    mask=mk[m]; f=find_f(mask); cov,w=cov_at(mask,f); ff=failcells(mask,cov)*100; sp=cov[seasv[mask]=='spring'].mean()
    mat_ff.append(ff); print(f"{m:22s} {cov.mean():6.3f} {w.mean():7.3f} {ff:6.1f} {sp:7.3f}   (f={f:.2f})")
pd.DataFrame({'method':meths,'native_fail_pct':nat_ff,'matched_fail_pct':mat_ff,'spring_cov':spring}).to_csv('step8_templag.csv',index=False)
print('[step8] saved step8_templag.csv')

# ---- plots (plt.show) ----
cols=plt.cm.tab10(np.linspace(0,1,10)); x=np.arange(4); w=0.38
plt.figure(figsize=(8,4.2))
plt.bar(x-w/2,nat_ff,w,label='native (own coverage)',color=cols[0])
plt.bar(x+w/2,mat_ff,w,label='matched to 0.90',color=cols[1])
plt.axhline(nf90*100,color='r',ls='--',lw=1.3,label=f'noise floor (~{nf90*100:.0f}%)')
plt.xticks(x,['Const+ToD','HCC\n(no temp)','HCC+temp\n(last-week)','HCC+temp\n(oracle)'],fontsize=8)
plt.ylabel('cells with coverage < 0.85 (%)'); plt.title('Conditional failures: last-week temperature retains the benefit')
plt.legend(fontsize=8); plt.tight_layout(); plt.show()
plt.figure(figsize=(7,4))
plt.bar(range(4),spring,0.6,color=[cols[3],cols[2],cols[4],cols[0]])
plt.axhline(0.90,color='r',ls='--',lw=1.3,label='nominal 0.90'); plt.axhline(0.85,color='k',ls=':',lw=1,label='0.85 fail line')
plt.ylim(0.80,0.93); plt.xticks(range(4),['Const+ToD','HCC\n(no temp)','HCC+temp\n(last-week)','HCC+temp\n(oracle)'],fontsize=8)
plt.ylabel('spring coverage'); plt.title('Spring (the real failure): last-week temperature nearly closes it')
plt.legend(fontsize=8); plt.tight_layout(); plt.show()
print('[step8] DONE.')
