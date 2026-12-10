# =====================================================================
# SHIFT / CONDITIONAL-COVERAGE DIAGNOSTICS
# =====================================================================
import os, sys, subprocess
try: import wf4bwdf as WF
except Exception:
    subprocess.run([sys.executable,'-m','pip','install','-q','wf4bwdf'],check=True); import wf4bwdf as WF
import numpy as np, pandas as pd, matplotlib.pyplot as plt
BASE='/content' if os.path.isdir('/content') else os.getcwd(); os.chdir(BASE)
A=0.10; H=168; CALW=8
if not os.path.exists('fc_main.npz'): sys.exit('fc_main.npz not found -> run make_fc_main.py first.')
d=WF.load_complete_dataset(); Y=d['dma-inflows'].astype(float); Wt=d['weather'].astype(float)
idx=Y.index; K=Y.shape[1]; Yv=Y.values; names=list(Y.columns)
hod=idx.hour.values; dw=idx.dayofweek.values
temp=Wt['Temperature'].values if 'Temperature' in Wt.columns else Wt.iloc[:,0].values
def season_of(m): return ['winter','spring','summer','autumn'][(m%12)//3]
ts=idx.to_series(); monday=ts[(idx.dayofweek==0)&(idx.hour==0)&(idx>=pd.Timestamp('2021-03-01',tz=idx.tz))&(idx<=pd.Timestamp('2023-03-20',tz=idx.tz))]
O=np.array([idx.get_loc(t) for t in monday.index]); start=int(np.searchsorted(idx[O],pd.Timestamp('2021-10-04',tz=idx.tz))); nO=len(O); times=idx[O]
D=np.load('fc_main.npz'); F=D['yh']; yt=D['yt']
def cqa(s,alpha=A):        # conformal quantile at level alpha
    s=s[~np.isnan(s)]; n=len(s); return np.nan if n==0 else np.quantile(s,min(1.0,np.ceil((n+1)*(1-alpha))/n),method='higher')
cq=lambda s: cqa(s,A)
def wcq(s,w,alpha=A):      # weighted (recency) conformal quantile
    ok=~np.isnan(s); s=s[ok];w=w[ok]
    if len(s)==0: return np.nan
    o=np.argsort(s); s=s[o];w=w[o]; cw=np.cumsum(w)/(w.sum()+w.max()); j=np.searchsorted(cw,1-alpha); return s[j] if j<len(s) else np.inf

rows=[]; dayrec=[]; dvol=[]; aci={}
for i in range(start,nO):
    o=O[i]; ci=list(range(i-CALW,i)); pos=np.arange(o,min(o+H,len(idx))); n=len(pos)
    cpos=np.concatenate([np.arange(O[j],O[j]+H) for j in ci]); cblk=hod[cpos]//6; hb=hod[pos]//6; hh=hod[pos]
    seas=season_of(times[i].month); tw=np.nanmean(temp[pos])
    ext=list(range(max(0,i-3*CALW),i)); eblk=np.concatenate([(hod[np.arange(O[j],O[j]+H)]//6) for j in ext]) if ext else np.array([])
    eage=np.repeat([(i-j) for j in ext],H); ww=np.exp(-eage/4.0)
    for k in range(K):
        yh=F[i,k]; y=yt[i,k]
        if np.all(np.isnan(yh))or np.all(np.isnan(y)): continue
        Rc=np.abs((yt[ci,k]-F[ci,k]).ravel()); q=cq(Rc); Rext=np.abs((yt[ext,k]-F[ext,k]).ravel())
        lo=yh.astype(float).copy(); hi=yh.astype(float).copy()          # Const+ToD (base)
        loR=yh.astype(float).copy(); hiR=yh.astype(float).copy()        # recency+ToD
        loA=yh.astype(float).copy(); hiA=yh.astype(float).copy()        # ACI+ToD
        for b6 in range(4):
            mb=hb==b6
            qb=cq(Rc[cblk==b6]) if (cblk==b6).sum()>10 else q
            lo[:n][mb]=np.maximum(yh[:n][mb]-qb,0); hi[:n][mb]=yh[:n][mb]+qb
            qr=wcq(Rext[eblk==b6],ww[eblk==b6]) if (eblk==b6).sum()>10 else q
            loR[:n][mb]=np.maximum(yh[:n][mb]-qr,0); hiR[:n][mb]=yh[:n][mb]+qr
            al=aci.get((k,b6),A); qa=cqa(Rc[cblk==b6],al) if (cblk==b6).sum()>10 else cqa(Rc,al)
            loA[:n][mb]=np.maximum(yh[:n][mb]-qa,0); hiA[:n][mb]=yh[:n][mb]+qa
        cov=((y>=lo)&(y<=hi)); covR=((y>=loR)&(y<=hiR)); covA=((y>=loA)&(y<=hiA)); ok=np.isfinite(y)&np.isfinite(lo)
        for g in range(n):
            if ok[g]: rows.append((i,k,int(hh[g]),seas,float(tw),int(cov[g]),int(covR[g]),int(covA[g])))
        for dd in range(min(7,n//24)):
            sl=slice(dd*24,dd*24+24)
            if np.isfinite(y[sl]).sum()<24: continue
            dayrec.append((seas,int(cov[sl].all())))
            dres=[ (yt[j,k][sl].sum()-F[j,k][sl].sum()) for j in ci if np.isfinite(yt[j,k][sl]).sum()==24 ]
            if len(dres)>=5:
                qd=cq(np.abs(np.array(dres))); DFd=yh[sl].sum()
                dvol.append((seas,y[sl].sum(),lo[sl].sum(),hi[sl].sum(),max(DFd-qd,0),DFd+qd))
        for b6 in range(4):      # ACI update (per zone,block)
            mb=hb==b6
            if mb.sum()>0:
                rz=((y[:n][mb]>=loA[:n][mb])&(y[:n][mb]<=hiA[:n][mb])).mean()
                aci[(k,b6)]=float(np.clip(aci.get((k,b6),A)+0.03*(A-(1-rz)),0.01,0.30))

R=pd.DataFrame(rows,columns=['i','k','hour','season','temp','cov','covR','covA'])
wk=R.groupby('i')['temp'].first()
R['hot']=R['i'].isin(set(wk[wk>=wk.quantile(.90)].index))
R['schange']=R['i'].isin(set(i for i in R['i'].unique() if times[i].month in {3,6,9,12}))
R['tband']=pd.qcut(R['temp'],4,labels=['Cold','Cool','Warm','Hot'])
def cw(df,col='cov'):
    z=df.groupby('k')[col].mean(); return df[col].mean(), z.min(), names[int(z.idxmin())]

print('==== DIAGNOSTICS (XGBoost, nominal 90%) ====')
print('\nITEM 1 - Const+ToD coverage under shift (mean, worst zone):')
for s in ['winter','spring','summer','autumn']:
    m,wz,zn=cw(R[R.season==s]); print(f'  season {s:>7}: cov={m:.3f}  (worst {wz:.3f} @ {zn})')
print('  -- by temperature band --')
for tb in ['Cold','Cool','Warm','Hot']:
    m,wz,zn=cw(R[R.tband==tb]); print(f'  temp  {tb:>7}: cov={m:.3f}  (worst {wz:.3f} @ {zn})')
for lab,msk in [('hottest 10% wks',R.hot),('season-change wks',R.schange)]:
    m,wz,zn=cw(R[msk]); print(f'  {lab:>16}: cov={m:.3f}  (worst {wz:.3f} @ {zn})')
m,wz,zn=cw(R); print(f'  {"OVERALL":>16}: cov={m:.3f}  (worst {wz:.3f} @ {zn})')

print('\nITEM 2 - do recency weighting AND ACI repair it? (coverage by season):')
print(f'  {"":>7}   {"base":>6} {"recency":>8} {"ACI":>6}   (worst zone each)')
for s in ['winter','spring','summer','autumn']:
    g=R[R.season==s]; mb,wb,_=cw(g,'cov'); mr,wr,_=cw(g,'covR'); ma,wa,_=cw(g,'covA')
    print(f'  {s:>7} : {mb:6.3f} {mr:8.3f} {ma:6.3f}   worst[{wb:.3f}/{wr:.3f}/{wa:.3f}]')
mb,_,_=cw(R,'cov'); mr,_,_=cw(R,'covR'); ma,_,_=cw(R,'covA')
print(f'  {"OVERALL":>7} : {mb:6.3f} {mr:8.3f} {ma:6.3f}')
# cells that stay below 0.85 under each method
def ffrac(col):
    g=R.copy(); g['cell']=g.k.astype(str)+'|'+g.hour.astype(str)+'|'+g.season; cc=g.groupby('cell')[col].mean(); return (cc<0.85).mean()
print(f'  fraction of zone×hour×season cells below 0.85:  base={ffrac("cov"):.3f}  recency={ffrac("covR"):.3f}  ACI={ffrac("covA"):.3f}')
print('  => simple fixes reduce but do NOT eliminate the failing cells.')

DR=pd.DataFrame(dayrec,columns=['season','all24'])
print(f'\nITEM 3a - whole-day coverage: {DR["all24"].mean():.3f} of days cover all 24 hours  ('+", ".join(f"{s} {g['all24'].mean():.2f}" for s,g in DR.groupby('season'))+')')
DV=pd.DataFrame(dvol,columns=['season','DT','slo','shi','dlo','dhi'])
print('ITEM 3b - daily-volume intervals (target 0.90):')
print(f'   sum-of-hourly-edges   : coverage={((DV.DT>=DV.slo)&(DV.DT<=DV.shi)).mean():.3f}  width={(DV.shi-DV.slo).mean():.1f}')
print(f'   direct daily conformal: coverage={((DV.DT>=DV.dlo)&(DV.DT<=DV.dhi)).mean():.3f}  width={(DV.dhi-DV.dlo).mean():.1f}')

R['cell']=R['k'].astype(str)+'|'+R['hour'].astype(str)+'|'+R['season']; cc=R.groupby('cell')['cov'].agg(['mean','count'])
print(f'\nITEM 4 - cells: {len(cc)} zone×hour×season cells, median pts≈{cc["count"].median():.0f}; coverage sd={cc["mean"].std():.3f}, 5th pct={cc["mean"].quantile(.05):.3f}, frac<0.85={(cc["mean"]<0.85).mean():.2f}')

R.to_csv('diag_percell.csv',index=False); cc.to_csv('diag_cells.csv'); DR.to_csv('diag_wholeday.csv',index=False); DV.to_csv('diag_dailyvolume.csv',index=False)
print('\n[diag] saved diag_percell.csv, diag_cells.csv, diag_wholeday.csv, diag_dailyvolume.csv')

# ---- figures (plt.show + PNG, distinct tab10 colours) ----
cols=plt.cm.tab10(np.linspace(0,1,10))
# 1. coverage by season: base vs recency vs ACI  (ITEM 2 - fixes don't repair)
seas=['winter','spring','summer','autumn']; x=np.arange(4); wd=0.26
plt.figure(figsize=(7.5,4))
for mi,(col,lab) in enumerate([('cov','Const+ToD'),('covR','Recency+ToD'),('covA','ACI+ToD')]):
    vals=[R[R.season==s][col].mean() for s in seas]; plt.bar(x+(mi-1)*wd,vals,wd,label=lab,color=cols[mi*3])
plt.axhline(0.9,color='r',ls='--',lw=1.2,label='nominal 0.90'); plt.axhline(0.85,color='k',ls=':',lw=1)
plt.ylim(0.78,0.96); plt.xticks(x,seas); plt.ylabel('coverage'); plt.title('ITEM 2 - do recency / ACI repair the shift?'); plt.legend(fontsize=8,ncol=2); plt.tight_layout()
plt.savefig('diag_fig1_season_fixes.png',dpi=150,bbox_inches='tight'); plt.show()
# 2. coverage by temperature band (ITEM 1) - mean and worst zone
tbs=['Cold','Cool','Warm','Hot']; mean_b=[R[R.tband==t]['cov'].mean() for t in tbs]; worst_b=[cw(R[R.tband==t])[1] for t in tbs]
plt.figure(figsize=(7,4)); plt.bar(range(4),mean_b,0.6,color=cols[0],label='mean coverage')
plt.plot(range(4),worst_b,'o-',color=cols[3],label='worst zone')
plt.axhline(0.9,color='r',ls='--',lw=1.2,label='nominal 0.90'); plt.axhline(0.85,color='k',ls=':',lw=1)
plt.ylim(0.75,0.96); plt.xticks(range(4),tbs); plt.ylabel('coverage'); plt.title('ITEM 1 - coverage by temperature band (Const+ToD)'); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig('diag_fig2_tempband.png',dpi=150,bbox_inches='tight'); plt.show()
# 3. per-cell coverage histogram (ITEM 4)
plt.figure(figsize=(7,4)); plt.hist(cc['mean'],bins=30,color=cols[2],alpha=0.85)
plt.axvline(0.9,color='r',ls='--',lw=1.2,label='nominal 0.90'); plt.axvline(0.85,color='k',ls=':',lw=1.2,label='0.85 fail line')
plt.xlabel('per-cell coverage'); plt.ylabel('# zone×hour×season cells'); plt.title('ITEM 4 - conditional coverage spread across cells'); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig('diag_fig3_cellhist.png',dpi=150,bbox_inches='tight'); plt.show()
print('[diag] saved diag_fig1_season_fixes.png, diag_fig2_tempband.png, diag_fig3_cellhist.png  -- DONE.')
