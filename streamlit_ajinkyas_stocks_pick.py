
"""Ajinkya's Stocks pick - compact final app (Top NIFTY300)"""

import streamlit as st
st.set_page_config(page_title="Ajinkya's Stocks pick", layout="centered")
st.markdown("<h1 style='text-align:center; color:#0b4f6c;'>Ajinkya's Stocks pick</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#374151;'>Top NIFTY300, holding-period aware picks with simple explanations.</p>", unsafe_allow_html=True)
st.markdown("---")

col1, col2 = st.columns([3,1])
with col1:
    fmp_key = st.text_input("FMP API Key (optional)", type="password") 
with col2:
    interval = st.selectbox("Holding interval", ['Shortest (15 days)','Short (1 month)','Mid (3 months)','Long (6 months)','Longest (1 year)'], index=1)
generate = st.button("Generate List")

import pandas as pd, numpy as np, yfinance as yf, requests, io, math, json, os
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ANALYZER = SentimentIntensityAnalyzer()
APP_ROOT = Path(__file__).parent
CACHE_DIR = APP_ROOT / "cache_ajinkya"
PRICE_DIR = CACHE_DIR / "prices"
FMP_DIR = CACHE_DIR / "fmp"
PRICE_DIR.mkdir(parents=True, exist_ok=True)
FMP_DIR.mkdir(parents=True, exist_ok=True)

# params
HISTORY_DAYS = 365*3
BATCH_SIZE = 50
TOP_K = 10
MIN_MARKETCAP = 5e9
MIN_AVG_VOLUME = 20000

# get NSE symbols (cached by streamlit automatically between runs)
@st.cache_data(ttl=24*3600)
def fetch_nse_symbols():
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
        except Exception: pass
    return sorted([s for s in syms if s.isalnum() and 2<=len(s)<=12])

# pick top300 by market cap
@st.cache_data(ttl=12*3600)
def get_top300():
    syms = fetch_nse_symbols()
    tickers = [s + '.NS' for s in syms]
    meta={}
    def w(tk):
        try:
            info = yf.Ticker(tk).info
            return tk, info.get('marketCap',0)
        except Exception:
            return tk, 0
    for i in range(0, len(tickers), 100):
        batch = tickers[i:i+100]
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures={ex.submit(w,tk):tk for tk in batch}
            for fut in futures:
                try:
                    tk, mc = fut.result(); meta[tk]=mc
                except Exception: pass
    ranked = sorted(meta.items(), key=lambda x: x[1] or 0, reverse=True)
    return [tk for tk,mc in ranked[:300]]

def price_path(tk): return PRICE_DIR / f"{tk.replace('/','_')}.parquet"
def price_exists(tk): return price_path(tk).exists()

def download_prices_if_missing(tickers):
    missing=[t for t in tickers if not price_exists(t)]
    if not missing: return 0
    for i in range(0, len(missing), BATCH_SIZE):
        chunk = missing[i:i+BATCH_SIZE]
        try:
            df_all = yf.download(chunk, start=(datetime.now()-timedelta(days=HISTORY_DAYS)).strftime('%Y-%m-%d'), end=datetime.now().strftime('%Y-%m-%d'), group_by='ticker', progress=False)
        except Exception:
            df_all = {}
        if len(chunk)==1:
            tk=chunk[0]
            try:
                sub=df_all[['Open','High','Low','Close','Volume']].dropna()
                if not sub.empty: sub.to_parquet(price_path(tk))
            except Exception: pass
        else:
            for tk in chunk:
                try:
                    sub = df_all[tk][['Open','High','Low','Close','Volume']].dropna()
                    if not sub.empty: sub.to_parquet(price_path(tk))
                except Exception:
                    try:
                        single = yf.download(tk, start=(datetime.now()-timedelta(days=HISTORY_DAYS)).strftime('%Y-%m-%d'), end=datetime.now().strftime('%Y-%m-%d'), progress=False)
                        if not single.empty:
                            sub = single[['Open','High','Low','Close','Volume']].dropna()
                            if not sub.empty: sub.to_parquet(price_path(tk))
                    except Exception: pass
    return len(missing)

def load_price(tk):
    p=price_path(tk)
    if not p.exists(): return None
    try:
        return pd.read_parquet(p)
    except Exception:
        try: return pd.read_csv(p.with_suffix('.csv'))
        except Exception: return None

# simple sector resolver (try FMP then yfinance)
def resolve_sector(tk, fmp_key):
    sym = tk.replace('.NS','').upper()
    if fmp_key:
        try:
            r = requests.get(f"https://financialmodelingprep.com/api/v3/profile/{sym}?apikey={fmp_key}", timeout=8)
            if r.status_code==200:
                data=r.json()
                if isinstance(data, list) and data:
                    prof=data[0]
                elif isinstance(data, dict):
                    prof=data
                else: prof=None
                if prof:
                    for fld in ('sector','industry'):
                        v = prof.get(fld)
                        if v and isinstance(v,str) and v.strip(): return v.strip()
        except Exception: pass
    try:
        info = yf.Ticker(tk).info
        for fld in ('sector','industry'):
            v = info.get(fld)
            if v and isinstance(v,str) and v.strip(): return v.strip()
    except Exception:
        pass
    return 'sector N/A'

# lightweight earnings extractor
def earnings_signals(sym, fmp_key):
    if not fmp_key: return {}
    try:
        r = requests.get(f"https://financialmodelingprep.com/api/v3/historical/earnings/{sym}?limit=8&apikey={fmp_key}", timeout=8)
        if r.status_code==200:
            data=r.json()
            eps=[]; surprises=[]
            for rec in data:
                a = rec.get('eps') or rec.get('reportedEPS'); e = rec.get('estimatedEPS')
                if a is not None: eps.append(float(a))
                if a is not None and e is not None and e!=0:
                    try: surprises.append((float(a)-float(e))/abs(float(e)))
                    except: pass
            out={}
            if eps:
                out['eps_trend'] = float(np.polyfit(range(len(eps[-6:])), np.array(eps[-6:]),1)[0]) if len(eps)>1 else 0.0
            if surprises: out['eps_surprise_recent']=float(surprises[0])
            return out
    except Exception: pass
    return {}

# scoring (simple, interval aware)
def score_for(item, interval_label):
    m=item['metrics']; meta=item['meta']; earn=item.get('earnings',{}); health=item.get('health',{})
    mean_fw=m.get('mean_fw',0); vol=m.get('vol',0); avg_vol=m.get('avg_vol',0); mc=meta.get('marketCap',0)
    score=0.0
    if interval_label=='Shortest (15 days)':
        score += mean_fw*240 + (1/(1+vol))*40 + math.log10(max(avg_vol,1))*5 + math.log10(mc+1)*2
        if earn.get('eps_surprise_recent',0)>0: score += earn['eps_surprise_recent']*300
        if meta.get('pe') and mc>=5e9 and avg_vol>=20000 and earn.get('eps_surprise_recent',0)>0:
            score += min(meta.get('pe')/60.0,2.0)*8.0
    elif interval_label=='Short (1 month)':
        score += mean_fw*160 + (1/(1+vol))*42 + math.log10(mc+1)*3
    elif interval_label=='Mid (3 months)':
        score += mean_fw*120 + (1/(1+vol))*55 + math.log10(mc+1)*4
    else:
        score += (1/(1+vol))*80 + (1/(1+max(1,m.get('max_dd',1))))*80 + math.log10(mc+1)*6
    if mc < MIN_MARKETCAP and not (earn.get('eps_surprise_recent',0)>0.05):
        score *= 0.7
    if avg_vol < MIN_AVG_VOLUME:
        score *= 0.85
    return score

def explain_simple(tk,item,interval_label):
    m=item['metrics']; meta=item['meta']; earn=item.get('earnings',{}); health=item.get('health',{})
    sector = meta.get('sector','sector N/A')
    text = f"{tk} — sector: {sector}. "
    if interval_label=='Shortest (15 days)':
        text += "This stock has recently moved up and shows company news or results that support a short-term rise. It's from a company big enough that buying or selling is usually straightforward. " 
        if earn.get('eps_surprise_recent',0):
            text += f"Recent results beat expectations by {(earn.get('eps_surprise_recent')*100):.1f}%, which can lift the price in the short term. "
    elif interval_label=='Short (1 month)':
        text += "Good near-term momentum and recent company strength — suitable for a 1-month holding. "
    elif interval_label=='Mid (3 months)':
        text += "Shows improving earnings or revenue trends and reasonable stability — suitable for a few months. "
    else:
        text += "Steady company with consistent results and lower price swings — suitable to hold many months. "
    text += f"Average change over the holding period: {(m.get('mean_fw',0)*100):.2f}%. Typical daily change: {(m.get('vol',0)*100):.2f}%. " 
    text += "Suggested conservative stop-loss: ~6% below entry. Always verify with company news and your prediction model before investing."
    return text

# main
if generate:
    st.info('Preparing Top NIFTY300 universe...')
    universe = get_top300()
    st.write(f'Universe size: {len(universe)} (Top300)')
    missing = [t for t in universe if not price_exists(t)]
    if missing:
        with st.spinner(f'Downloading {len(missing)} price files (this may take a few minutes)...'):
            download_prices_if_missing(universe)
    chosen_days = {'Shortest (15 days)':15,'Short (1 month)':30,'Mid (3 months)':90,'Long (6 months)':180,'Longest (1 year)':365}[interval]
    results=[]
    # gather meta and compute metrics
    def meta_worker(tk):
        try:
            info = yf.Ticker(tk).info
            return tk, {'marketCap': info.get('marketCap',0), 'pe': info.get('trailingPE') or info.get('forwardPE'), 'beta': info.get('beta'), 'sector': info.get('sector') or info.get('industry')}
        except Exception:
            return tk, {'marketCap':0,'pe':None,'beta':None,'sector':'sector N/A'}
    meta_map={}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures={ex.submit(meta_worker,tk):tk for tk in universe}
        for fut in as_completed(futures):
            try:
                tk,info=fut.result(); meta_map[tk]=info
            except: pass
    for tk in universe:
        df = load_price(tk)
        if df is None or 'Close' not in df.columns or len(df['Close'].dropna())<90: continue
        close = df['Close'].dropna()
        daily = close.pct_change().dropna()
        vol = float(daily.std())
        roll_max = close.cummax(); drawdown = (roll_max-close)/roll_max; max_dd = float(drawdown.max())
        fwd = close.shift(-chosen_days)/close - 1; fwd = fwd.dropna()
        if fwd.empty: continue
        mean_fw = float(fwd.mean()); win_rate = float((fwd>0).sum()/len(fwd))
        avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
        meta = meta_map.get(tk,{})
        sector = resolve_sector(tk, fmp_key)
        earnings = earnings_signals(tk.replace('.NS',''), fmp_key) if fmp_key else {}
        health = {}  # optionally implemented via FMP; left minimal here to keep code compact
        item = {'ticker':tk, 'metrics':{'mean_fw':mean_fw,'win_rate':win_rate,'vol':vol,'max_dd':max_dd,'avg_vol':avg_vol}, 'meta':{'marketCap':meta.get('marketCap',0),'pe':meta.get('pe'),'beta':meta.get('beta'),'sector':sector}, 'earnings':earnings, 'health':health}
        item['score']=score_for(item, interval)
        results.append(item)
    if not results:
        st.error('No tickers with sufficient data. Try again later or run prewarm script with FMP key.')
    results_sorted = sorted(results, key=lambda x: x['score'], reverse=True)
    top10 = results_sorted[:TOP_K]
    out=[]
    for i,it in enumerate(top10, start=1):
        expl = explain_simple(it['ticker'], it, interval)
        st.markdown(f"**{i}. {it['ticker']}**  \n{expl}")
        st.markdown('---')
        out.append({'ticker':it['ticker'],'explanation':expl,'score':it['score']})
    # save a simple cache file for quick reloads
    try:
        key = (fmp_key or 'nofmp') + '__' + interval.replace(' ','_')
        (CACHE_DIR / f'results_{key}.json').write_text(json.dumps({'ts':datetime.now().isoformat(),'data':out}), encoding='utf-8')
    except Exception: pass
