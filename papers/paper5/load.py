"""Data loaders for Paper 5. Reads the French Data Library zip files and the Cboe VIX history from
data/raw/ (see data/README.md); nothing is redistributed."""
import pandas as pd, numpy as np, io, os, zipfile
RAW=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','data','raw')
ZIP={'F-F_Research_Data_Factors_daily.csv':'F-F_Research_Data_Factors_daily_CSV.zip',
     '12_Industry_Portfolios_Daily.csv':'12_Industry_Portfolios_daily_CSV.zip',
     '49_Industry_Portfolios_Daily.csv':'49_Industry_Portfolios_daily_CSV.zip'}
def read(name):
    with zipfile.ZipFile(os.path.join(RAW,'french',ZIP[name])) as z:
        return z.read(z.namelist()[0]).decode('latin-1').replace('\r\n','\n')
def ff():
    t=read('F-F_Research_Data_Factors_daily.csv').split('\n')
    i=[k for k,l in enumerate(t) if l.startswith(',Mkt-RF')][0]
    rows=[l for l in t[i+1:] if l[:8].strip().isdigit()]
    df=pd.read_csv(io.StringIO('\n'.join([t[i]]+rows)),index_col=0)
    df.index=pd.to_datetime(df.index.astype(str))
    return (df['Mkt-RF']+df['RF']).rename('mkt')
def ind(n=49):
    t=read(f'{n}_Industry_Portfolios_Daily.csv').split('\n')
    a=[k for k,l in enumerate(t) if 'Average Value Weighted Returns -- Daily' in l][0]
    h=a+1; rows=[]
    for l in t[h+1:]:
        if not l[:8].strip().isdigit(): break
        rows.append(l)
    df=pd.read_csv(io.StringIO('\n'.join([t[h]]+rows)),index_col=0)
    df.index=pd.to_datetime(df.index.astype(str)); df.columns=[c.strip() for c in df.columns]
    return df.where(df>-99)
def vix():
    v=pd.read_csv(os.path.join(RAW,'cboe','VIX_History.csv'),parse_dates=['DATE'],index_col='DATE')
    return v.CLOSE
if __name__=='__main__':
    m=ff(); I=ind(); print(m.index[0],m.index[-1],len(m)); print(I.shape, I.index[-1]); print(I.notna().idxmax().sort_values().tail(5)); print(vix().index[[0,-1]])
