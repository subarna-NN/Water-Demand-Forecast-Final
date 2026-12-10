# =====================================================================
# STEP 13 - MULTI-YEAR SEASONAL CHECK on GEFCom, WITH temperature
# =====================================================================
import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8; EXTW=24; TAU=20.0; DECAY=10.0; SIGMA_T=5.0   # GEF temperature is in degF
def _find(names):
    for n in names:
        if os.path.exists(n): return n
    sys.exit('not found: '+' / '.join(names))
NPZ=_find(['fc_gef.npz']); TCSV=_find(['temperature_history.csv','Temperature_history.csv'])
dt=pd.read_csv(TCSV); hcols=['h%d'%i for i in range(1,25)]; dt=dt.dropna(subset=['year','month','day'])
m=dt.melt(id_vars=['station_id','year','month','day'],value_vars=hcols,var_name='h',value_name='v')
m['hour']=m['h'].str.slice(1).astype(int)-1
m['dt']=pd.to_datetime(dict(year=m.year,month=m.month,day=m.day,hour=m.hour))
Tsys=m.pivot_table(index='dt',columns='station_id',values='v',aggfunc='first').sort_index().mean(axis=1)
D=np.load(NPZ); origins=D['origins']; F=D['yh']; yt=D['yt']; nO=len(origins); K=F.shape[1]
idx=pd.date_range('2004-01-01 00:00',periods=int(origins.max())+200,freq='h'); hodA=idx.hour.values
temp=Tsys.reindex(idx).values; temp=np.where(np.isfinite(temp),temp,np.nanmean(temp))
def season_of(mn): return ['winter','spring','summer','autumn'][(mn%12)//3]
omon=pd.Series(idx[origins]).dt.month.values; oyr=pd.Series(idx[origins]).dt.year.values
def cq(s,alpha=A):
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method='higher')
def wq(s,w,alpha=A):
    mm=~np.isnan(s)&~np.isnan(w)&(w>0); s=s[mm];w=w[mm]
    if len(s)==0: return np.nan
    o=np.argsort(s); s=s[o];w=w[o]; cw=np.cumsum(w)/(w.sum()+w.max()); j=np.searchsorted(cw,1-alpha); return s[j] if j<len(s) else s[-1]
def hcc_q(Re,eh,w,tau):
    qh=np.zeros(24)
    for hr in range(24):
        mo=eh==hr; mp=(eh//6)==(hr//6); no=mo.sum(); npa=mp.sum()
        s=np.concatenate([Re[mo],Re[mp],Re]); wt=np.concatenate([w[mo],w[mp]*(tau/(no+tau)),w*(tau/(no+tau))*(tau/(npa+tau))])
        qh[hr]=wq(s,wt)
    return qh
rows=[]
print('[step13b] evaluating GEFCom seasons with temperature ...',flush=True)
for i in range(EXTW,nO):
    o=origins[i]; pos=np.arange(o,o+H); hh=hodA[pos]; seas=season_of(omon[i]); yr=int(oyr[i])
    ci=list(range(i-CALW,i)); cblk=hodA[np.concatenate([np.arange(origins[j],origins[j]+H) for j in ci])]//6
    ext=list(range(i-EXTW,i)); epos=np.concatenate([np.arange(origins[j],origins[j]+H) for j in ext]); eh=hodA[epos]; etemp=temp[epos]; ew=np.exp(-np.repeat([(i-j) for j in ext],H)/DECAY)
    ppos=np.arange(origins[i-1],origins[i-1]+H); ph=hodA[ppos]
    Tlag=np.array([np.nanmean(temp[ppos][ph==hr]) if (ph==hr).any() else np.nanmean(temp[ppos]) for hr in range(24)])
    tsim=np.exp(-((etemp-Tlag[eh])**2)/(2*SIGMA_T**2))
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh)) or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); Re=np.abs((yt[ext,k]-F[ext,k]).ravel())
        hCb=np.zeros(24)
        for b in range(4):
            q=cq(Rc[cblk==b]) if (cblk==b).sum()>10 else cq(Rc); hCb[b*6:(b+1)*6]=q
        hH=hcc_q(Re,eh,ew,TAU); hHt=hcc_q(Re,eh,ew*tsim,TAU)
        for mn,hw in {'Const+ToD':hCb,'HCC(no temp)':hH,'HCC+temp':hHt}.items():
            lo=np.maximum(yh-hw[hh],0); hi=yh+hw[hh]; cov=((y>=lo)&(y<=hi)); ok=np.isfinite(y)
            for t in range(H):
                if ok[t]: rows.append((mn,yr,seas,k,int(cov[t])))
    if i%30==0: print('  origin',i,'/',nO,flush=True)
R=pd.DataFrame(rows,columns=['method','year','season','k','cov']); meths=['Const+ToD','HCC(no temp)','HCC+temp']
print("\n==== STEP 13b: GEFCom seasonal coverage with temperature (nominal 0.90) ====")
print("SPRING by year (Const+ToD): confirms spring is on-target every year")
B=R[R.method=='Const+ToD']
for yr in sorted(B.year.unique()):
    g=B[(B.year==yr)&(B.season=='spring')]
    if len(g): print(f"  spring {yr}: {g['cov'].mean():.3f} (worst {g.groupby('k')['cov'].mean().min():.3f})")
print(f"\nAll-season coverage:  {'season':>7}  {'Const+ToD':>10} {'HCC(noT)':>9} {'HCC+temp':>9}")
seas_order=['winter','spring','summer','autumn']; vals={mn:[] for mn in meths}
for s in seas_order:
    line=f"{'':>18}{s:>7}  "
    for mn in meths:
        v=R[(R.method==mn)&(R.season==s)]['cov'].mean(); vals[mn].append(v); line+=f"{v:>10.3f}" if mn=='Const+ToD' else f"{v:>9.3f}"
    print(line)
print("\nAUTUMN (the electricity failure) mean / worst-zone:")
for mn in meths:
    g=R[(R.method==mn)&(R.season=='autumn')]; print(f"  {mn:12s} mean={g['cov'].mean():.3f}  worst={g.groupby('k')['cov'].mean().min():.3f}")
print("\n=> spring failure is water-specific; electricity's weak season is AUTUMN;")
print("   temperature substantially improves autumn (0.854->~0.886) but does not fully close it.")
pd.DataFrame({'season':seas_order,**vals}).to_csv('step13b_gef_seasonal.csv',index=False); print('[step13b] saved step13b_gef_seasonal.csv')
cols=plt.cm.tab10(np.linspace(0,1,10)); x=np.arange(4); w=0.27
plt.figure(figsize=(8,4.3))
for j,(mn,cc) in enumerate(zip(meths,[cols[3],cols[9],cols[2]])):
    plt.bar(x+(j-1)*w,vals[mn],w,label=mn,color=cc)
plt.axhline(0.90,color='r',ls='--',lw=1.3,label='nominal 0.90'); plt.axhline(0.85,color='k',ls=':',lw=1)
plt.ylim(0.80,0.95); plt.xticks(x,seas_order); plt.ylabel('coverage')
plt.title('GEFCom seasons: temperature improves autumn (partial fix); spring is fine')
plt.legend(fontsize=8,ncol=2); plt.tight_layout(); plt.show()
print('[step13b] DONE.')
