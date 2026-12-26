# Trading Engine Mini V2 — single-file Streamlit web app
# Install: pip install streamlit pandas numpy plotly
# Run: streamlit run app_v2.py
# Upload OHLCV CSV with Date, Open, High, Low, Close, Volume columns.
# Paper mode only. No broker connection or live orders.

import json, math
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Trading Engine Mini V2", page_icon="📈", layout="wide")
DEFAULT = dict(timeframes=["15m","1h","1d"], ema_fast=20, ema_mid=50, ema_slow=200,
 rsi_period=14, macd_fast=12, macd_slow=26, macd_signal=9,
 supertrends=[[14,3],[10,3],[9,2]], capital=5000.0, risk_per_trade=100.0,
 stop_loss_pct=2.0, target_pct=4.0, paper_mode=True, live_trading_enabled=False)
CFG_PATH=Path("config.json")

def load_cfg():
    try: return {**DEFAULT, **json.loads(CFG_PATH.read_text())} if CFG_PATH.exists() else DEFAULT.copy()
    except Exception: return DEFAULT.copy()
def save_cfg(c): CFG_PATH.write_text(json.dumps(c,indent=2))
def normalize(df):
    d=df.copy(); d.columns=[str(c).strip().lower().replace(" ","_") for c in d.columns]
    d=d.rename(columns={"timestamp":"date","datetime":"date","time":"date","vol":"volume","oi":"open_interest"})
    need=["open","high","low","close","volume"]
    missing=[x for x in need if x not in d]
    if missing: raise ValueError("Missing CSV columns: "+", ".join(missing))
    d["date"]=pd.to_datetime(d["date"],errors="coerce") if "date" in d else range(len(d))
    for c in need+([ "open_interest"] if "open_interest" in d else []): d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna(subset=need).sort_values("date").reset_index(drop=True)
    if len(d)<30: raise ValueError("At least 30 valid candles are required.")
    return d
def indicators(d,c):
    d=d.copy(); cl=d.close
    d["ema20"]=cl.ewm(span=int(c["ema_fast"]),adjust=False).mean()
    d["ema50"]=cl.ewm(span=int(c["ema_mid"]),adjust=False).mean()
    d["ema200"]=cl.ewm(span=int(c["ema_slow"]),adjust=False).mean()
    delta=cl.diff(); gain=delta.clip(lower=0).ewm(alpha=1/int(c["rsi_period"]),adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/int(c["rsi_period"]),adjust=False).mean()
    d["rsi"]=(100-100/(1+gain/loss.replace(0,np.nan))).fillna(50)
    mf=cl.ewm(span=int(c["macd_fast"]),adjust=False).mean()
    ms=cl.ewm(span=int(c["macd_slow"]),adjust=False).mean()
    d["macd"]=mf-ms; d["macd_signal"]=d.macd.ewm(span=int(c["macd_signal"]),adjust=False).mean()
    tr=pd.concat([d.high-d.low,(d.high-cl.shift()).abs(),(d.low-cl.shift()).abs()],axis=1).max(axis=1)
    d["atr"]=tr.ewm(alpha=1/14,adjust=False).mean()
    d["vol_avg"]=d.volume.rolling(20).mean(); d["vol_ratio"]=(d.volume/d.vol_avg.replace(0,np.nan)).fillna(1)
    body=(d.close-d.open).abs(); rng=(d.high-d.low).replace(0,np.nan)
    bull=(d.close>d.open)&(d.close.shift()<d.open.shift())&(d.close>=d.open.shift())&(d.open<=d.close.shift())
    bear=(d.close<d.open)&(d.close.shift()>d.open.shift())&(d.open>=d.close.shift())&(d.close<=d.open.shift())
    d["candle"]=np.select([bull,bear,body/rng<.1],["Bullish Engulfing","Bearish Engulfing","Doji"],default="—")
    for period,mult in c["supertrends"]:
        atr=tr.ewm(alpha=1/int(period),adjust=False).mean(); mid=(d.high+d.low)/2
        up=mid+float(mult)*atr; lo=mid-float(mult)*atr
        direction=np.ones(len(d),dtype=int); line=np.zeros(len(d))
        if len(d): line[0]=lo.iloc[0]
        for i in range(1,len(d)):
            direction[i]=1 if cl.iloc[i]>up.iloc[i-1] else (-1 if cl.iloc[i]<lo.iloc[i-1] else direction[i-1])
            line[i]=lo.iloc[i] if direction[i]>0 else up.iloc[i]
        key=f"st_{period}_{mult}"; d[key]=direction; d[key+"_line"]=line
    return d
def identify(d):
    x=d.iloc[-1]; checks=[
      ("EMA 20/50",2 if x.close>x.ema20>x.ema50 else (-2 if x.close<x.ema20<x.ema50 else 0)),
      ("EMA 200",1 if x.close>x.ema200 else (-1 if x.close<x.ema200 else 0)),
      ("RSI",1 if x.rsi>=55 else (-1 if x.rsi<=45 else 0)),
      ("MACD",1 if x.macd>x.macd_signal else (-1 if x.macd<x.macd_signal else 0)),
      ("Supertrend",1 if sum(int(x[k]) for k in d.columns if k.startswith("st_") and not k.endswith("_line"))>0 else -1),
      ("Volume",1 if x.vol_ratio>=1.2 and x.close>x.open else (-1 if x.vol_ratio>=1.2 and x.close<x.open else 0))]
    score=sum(v for _,v in checks); signal="BUY" if score>=4 else ("SELL" if score<=-4 else "NO TRADE")
    return signal,score,min(95,int(abs(score)/8*100)),checks
def sizing(entry,capital,risk,slpct,tgpct):
    qty=min(math.floor(capital/entry),math.floor(risk/(entry*slpct/100))) if entry>0 else 0
    return max(0,qty),entry*(1-slpct/100),entry*(1+tgpct/100),max(0,qty)*entry*slpct/100
def demo():
    rng=np.random.default_rng(8); n=260; close=2200*np.exp(np.cumsum(rng.normal(.0003,.012,n)))
    op=np.r_[close[0],close[:-1]]
    return pd.DataFrame({"date":pd.date_range(end=pd.Timestamp.now(),periods=n,freq="h"),
      "open":op,"high":np.maximum(op,close)*1.006,"low":np.minimum(op,close)*.994,
      "close":close,"volume":rng.integers(50000,250000,n)})

cfg=load_cfg()
st.title("📈 Trading Engine Mini V2")
st.caption("Self-identifying rule-based scanner • Indicators • Risk manager • Paper trading • Backtesting")
with st.sidebar:
    st.header("Engine Controls"); symbol=st.text_input("Symbol","RELIANCE").upper().strip()
    timeframe=st.selectbox("Timeframe",cfg["timeframes"],index=1)
    upload=st.file_uploader("Upload OHLCV CSV",type=["csv"])
    use_demo=st.toggle("Demo data (not live)",value=upload is None)
    st.divider(); st.subheader("Indicators")
    cfg["ema_fast"]=st.number_input("EMA Fast",2,100,int(cfg["ema_fast"]))
    cfg["ema_mid"]=st.number_input("EMA Mid",5,200,int(cfg["ema_mid"]))
    cfg["ema_slow"]=st.number_input("EMA Slow",20,400,int(cfg["ema_slow"]))
    cfg["rsi_period"]=st.number_input("RSI period",2,50,int(cfg["rsi_period"]))
    cfg["macd_fast"]=st.number_input("MACD fast",2,50,int(cfg["macd_fast"]))
    cfg["macd_slow"]=st.number_input("MACD slow",5,100,int(cfg["macd_slow"]))
    cfg["macd_signal"]=st.number_input("MACD signal",2,50,int(cfg["macd_signal"]))
    st.caption("Supertrend sets: (14,3), (10,3), (9,2)")
    st.divider(); st.subheader("Capital & Risk")
    cfg["capital"]=st.number_input("Paper capital ₹",1000.0,10000000.0,float(cfg["capital"]),step=500.0)
    cfg["risk_per_trade"]=st.number_input("Risk per trade ₹",10.0,100000.0,float(cfg["risk_per_trade"]),step=10.0)
    cfg["stop_loss_pct"]=st.number_input("Stop-loss %",.1,20.0,float(cfg["stop_loss_pct"]),step=.1)
    cfg["target_pct"]=st.number_input("Target %",.1,50.0,float(cfg["target_pct"]),step=.1)
    if st.button("Save settings"): save_cfg(cfg); st.success("Settings saved.")
    st.warning("LIVE TRADING DISABLED — PAPER MODE ONLY")
try:
    raw=normalize(pd.read_csv(upload)) if upload is not None else demo()
    data=indicators(raw,cfg)
except Exception as e:
    st.error(f"Data error: {e}"); st.stop()
signal,score,confidence,checks=identify(data); last=data.iloc[-1]
qty,sl,target,risk_used=sizing(float(last.close),cfg["capital"],cfg["risk_per_trade"],cfg["stop_loss_pct"],cfg["target_pct"])
m=st.columns(4); m[0].metric("Last price",f"₹{last.close:,.2f}"); m[1].metric("Self identification",signal,f"Score {score:+d}")
m[2].metric("Signal strength",f"{confidence}%"); m[3].metric("Volume ratio",f"{last.vol_ratio:.2f}x")
if upload is None: st.info("Demo data is synthetic. Upload real OHLCV candles to analyze a real symbol. No live market feed is connected.")
t=st.tabs(["Dashboard","Self Scanner","Risk Manager","Paper Trading","Backtesting","Settings"])
with t[0]:
    fig=go.Figure(go.Candlestick(x=data.date,open=data.open,high=data.high,low=data.low,close=data.close,name=symbol))
    for col,label in [("ema20","EMA fast"),("ema50","EMA mid"),("ema200","EMA slow")]:
        fig.add_trace(go.Scatter(x=data.date,y=data[col],name=label))
    fig.update_layout(template="plotly_dark",height=470,xaxis_rangeslider_visible=False)
    st.plotly_chart(fig,use_container_width=True)
    st.subheader("Indicator readings")
    st.dataframe(data.tail(15)[["date","open","high","low","close","volume","rsi","macd","macd_signal","atr","candle"]],use_container_width=True,hide_index=True)
with t[1]:
    st.subheader("Automatic setup identification")
    st.metric("Detected setup",signal,f"Score {score:+d}")
    st.caption("Rule-based screening only; not a guaranteed prediction or trade recommendation.")
    st.dataframe(pd.DataFrame(checks,columns=["Parameter","Score"]),use_container_width=True,hide_index=True)
    st.write("Current candle pattern:",last.candle)
    st.write("OI status:", "OI column uploaded; interpretation not yet enabled." if "open_interest" in data else "OI data unavailable.")
with t[2]:
    a,b,c=st.columns(3); a.metric("Suggested quantity",qty); b.metric("Stop-loss",f"₹{sl:,.2f}"); c.metric("Target",f"₹{target:,.2f}")
    st.write(f"Entry ₹{last.close:,.2f} • Planned max loss ₹{risk_used:,.2f} • Capital used ₹{qty*last.close:,.2f}")
    if qty==0: st.warning("Current capital/risk settings allow zero quantity.")
with t[3]:
    if "trades" not in st.session_state: st.session_state.trades=[]
    st.caption("Simulated orders only. No broker connection.")
    side=st.selectbox("Order side",["BUY","SELL"]); q=st.number_input("Quantity",1,100000,max(1,qty))
    entry=st.number_input("Entry price",min_value=.01,value=float(last.close),key="paper_entry")
    psl=st.number_input("Stop-loss price",min_value=.01,value=float(sl if qty else last.close*.98))
    ptg=st.number_input("Target price",min_value=.01,value=float(target if qty else last.close*1.04))
    if st.button("Place paper trade",type="primary"):
        valid=(psl<entry<ptg) if side=="BUY" else (ptg<entry<psl)
        if not valid: st.error("BUY: SL < Entry < Target. SELL: Target < Entry < SL.")
        else:
            st.session_state.trades.append(dict(time=datetime.now().isoformat(timespec="seconds"),symbol=symbol,side=side,qty=int(q),entry=float(entry),stop_loss=float(psl),target=float(ptg),status="OPEN",exit=None,pnl=0.0))
            st.success("Paper trade added.")
    if st.session_state.trades:
        st.dataframe(pd.DataFrame(st.session_state.trades),use_container_width=True,hide_index=True)
        opened=[i for i,x in enumerate(st.session_state.trades) if x["status"]=="OPEN"]
        if opened:
            ix=st.selectbox("Open trade to close",opened,format_func=lambda i:f'{i+1}: {st.session_state.trades[i]["symbol"]} {st.session_state.trades[i]["side"]}')
            ex=st.number_input("Exit price",min_value=.01,value=float(last.close))
            if st.button("Close paper trade"):
                tr=st.session_state.trades[ix]; tr["exit"]=float(ex); tr["status"]="CLOSED"
                tr["pnl"]=(ex-tr["entry"])*tr["qty"]*(1 if tr["side"]=="BUY" else -1)
                st.success(f"Closed. P&L ₹{tr['pnl']:.2f}")
        st.metric("Realized paper P&L",f"₹{sum(x['pnl'] for x in st.session_state.trades if x['status']=='CLOSED'):,.2f}")
    else: st.info("No paper trades yet.")
with t[4]:
    st.caption("Simplified historical backtest. Next-candle close fill; fees, slippage, options premiums and OI logic excluded.")
    score_vec=(np.where((data.close>data.ema20)&(data.ema20>data.ema50),2,np.where((data.close<data.ema20)&(data.ema20<data.ema50),-2,0))
      +np.where(data.close>data.ema200,1,-1)+np.where(data.rsi>=55,1,np.where(data.rsi<=45,-1,0))+np.where(data.macd>data.macd_signal,1,-1))
    bt=data.copy(); bt["position"]=np.where(score_vec>=3,1,np.where(score_vec<=-3,-1,0))
    bt["return"]=bt.position.shift(1).fillna(0)*bt.close.pct_change().fillna(0)
    bt["equity"]=cfg["capital"]*(1+bt["return"]).cumprod(); peak=bt.equity.cummax()
    a,b,c=st.columns(3); a.metric("Return",f"{(bt.equity.iloc[-1]/cfg['capital']-1)*100:.2f}%")
    b.metric("Max drawdown",f"{((bt.equity/peak)-1).min()*100:.2f}%"); c.metric("Ending equity",f"₹{bt.equity.iloc[-1]:,.2f}")
    st.line_chart(bt.set_index("date").equity)
with t[5]:
    st.json(cfg); st.write("Selected timeframe:",timeframe)
    st.write("Data:", "Uploaded OHLCV" if upload is not None else "Synthetic demo")
    st.warning("Not yet implemented: live broker feed, automatic multi-symbol batch scanning, OI build-up classification, persistent trade database, option-premium model and production-grade backtesting. Live orders are disabled.")
    st.download_button("Download config.json",json.dumps(cfg,indent=2),file_name="config.json",mime="application/json")
st.divider()
st.caption("Trading Engine Mini V2 • Paper research tool • Not connected to a broker.")
