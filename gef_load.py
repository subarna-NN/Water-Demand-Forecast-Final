# shared loader for GEFCom2012: parse the 3 CSVs -> hourly load matrix (zones), system temperature, calendar
import numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import os
def _find(names):
    for n in names:
        if os.path.exists(n): return n
    raise FileNotFoundError('upload one of: '+', '.join(names))
LOAD=_find(['Load_history.csv','load_history.csv','/mnt/user-data/attachments/88f51e4c-27b6-5efd-97b7-7c6389f8d184/8affa6dc-Load_history.csv'])
TEMP=_find(['temperature_history.csv','Temperature_history.csv','/mnt/user-data/attachments/88f51e4c-27b6-5efd-97b7-7c6389f8d184/cab9fbb4-temperature_history.csv'])
def _long(path,idcol,thousands):
    df=pd.read_csv(path,thousands=thousands) if thousands else pd.read_csv(path)
    hcols=[f'h{i}' for i in range(1,25)]
    df=df.dropna(subset=['year','month','day'])
    m=df.melt(id_vars=[idcol,'year','month','day'],value_vars=hcols,var_name='h',value_name='v')
    m['hour']=m['h'].str.slice(1).astype(int)-1
    m['dt']=pd.to_datetime(dict(year=m.year.astype(int),month=m.month.astype(int),day=m.day.astype(int),hour=m.hour))
    return m.pivot_table(index='dt',columns=idcol,values='v',aggfunc='first').sort_index()
def load_gef():
    L=_long(LOAD,'zone_id',',')      # time x 20 zones
    T=_long(TEMP,'station_id',None)  # time x 11 stations
    idx=L.index
    L=L.reindex(idx); T=T.reindex(idx)
    # keep period where load is present
    valid=L.notna().any(axis=1); idx=L.index[valid]; L=L.loc[idx]; T=T.reindex(idx)
    Tsys=T.mean(axis=1)              # system mean temperature
    cal_h=USFederalHolidayCalendar().holidays(start=idx.min(),end=idx.max())
    hol=pd.Series(idx.normalize().isin(cal_h).astype(int),index=idx)
    return L,Tsys,hol,idx
if __name__=='__main__':
    L,Tsys,hol,idx=load_gef()
    print('load matrix:',L.shape,'(time x zones); zones=',list(L.columns))
    print('period:',idx.min(),'->',idx.max(),' hours=',len(idx))
    print('hourly spacing ok:',bool((idx.to_series().diff().dropna()==pd.Timedelta("1h")).mean()>0.98))
    print('missing per zone (frac):',np.round(L.isna().mean().values,3))
    print('temp range:',np.nanmin(Tsys.values),'to',np.nanmax(Tsys.values),' mean',round(np.nanmean(Tsys.values),1))
    print('holidays flagged:',int(hol.sum()),'hours')
