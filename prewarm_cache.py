
"""Prewarm cache for Ajinkya's Stocks pick (Top300)"""
import requests, io, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import yfinance as yf
OUT = Path(__file__).parent / 'cache_ajinkya' / 'prices'
OUT.mkdir(parents=True, exist_ok=True)
def fetch_symbols():
    urls = ["https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv","https://archives.nseindia.com/content/equities/EQUITY_L.csv"]
    syms=set()
    for u in urls:
        try:
            r=requests.get(u, timeout=10)
            if r.status_code==200 and r.text:
                try:
                    df=pd.read_csv(io.StringIO(r.text))
                    for c in ['Symbol','SYMBOL','symbol']:
                        if c in df.columns:
                            for s in df[c].dropna().astype(str): syms.add(s.strip().upper())
                            break
                except Exception:
                    for line in r.text.splitlines()[1:]:
                        parts=line.split(',')
                        if parts and parts[0].strip(): syms.add(parts[0].strip().upper())
        except: pass
    return sorted([s for s in syms if s.isalnum() and 2<=len(s)<=12])
def get_top300():
    syms = fetch_symbols()
    tickers = [s + '.NS' for s in syms]
    meta={}
    def w(tk):
        try:
            info = yf.Ticker(tk).info
            return tk, info.get('marketCap',0)
        except:
            return tk, 0
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i+100]
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures={ex.submit(w,tk):tk for tk in batch}
            for fut in futures:
                try:
                    tk,mc=fut.result(); meta[tk]=mc
                except: pass
    ranked = sorted(meta.items(), key=lambda x: x[1] or 0, reverse=True)
    return [tk for tk,mc in ranked[:300]]
def download_prices(tickers):
    end=datetime.now(); start=end - timedelta(days=365*3)
    import pandas as pd
    for i in range(0, len(tickers), 50):
        chunk = tickers[i:i+50]
        try:
            df_all = yf.download(chunk, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), group_by='ticker', progress=False)
        except Exception:
            df_all = {}
        if len(chunk)==1:
            tk=chunk[0]
            try:
                sub = df_all[['Open','High','Low','Close','Volume']].dropna()
                if not sub.empty: sub.to_parquet(OUT / f"{tk.replace('/','_')}.parquet")
            except: pass
        else:
            for tk in chunk:
                try:
                    sub = df_all[tk][['Open','High','Low','Close','Volume']].dropna()
                    if not sub.empty: sub.to_parquet(OUT / f"{tk.replace('/','_')}.parquet")
                except:
                    try:
                        single = yf.download(tk, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False)
                        if not single.empty:
                            sub = single[['Open','High','Low','Close','Volume']].dropna()
                            if not sub.empty: sub.to_parquet(OUT / f"{tk.replace('/','_')}.parquet")
                    except: pass
if __name__ == '__main__':
    top = get_top300()
    print('Downloading', len(top), 'tickers...')
    download_prices(top)
    print('Done.')
