import gc
import io
import re
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import requests

DEFAULT_DATA_URL = "https://drive.google.com/file/d/1IR5E97VSLsR9B3F_R0oAihl3IRjoIVPn/view?usp=drive_link"
TF_OPTIONS = ["1m", "5m", "15m", "1h", "4h", "1day", "1 week", "1month", "quarterly", "annually"]
TF_TO_RULE = {
    "1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h",
    "1day": "1D", "1 week": "1W", "1month": "1ME", "quarterly": "QE", "annually": "YE",
}

st.set_page_config(page_title="HRF Statistics Studio", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #0b0f17 0%, #0e1420 55%, #090d14 100%); color: #e6edf7; }
    [data-testid="stSidebar"] { background: #0a0e16; border-right: 1px solid rgba(148, 163, 184, 0.14); }
    code, pre, [data-testid="stMetricValue"] { font-family: monospace !important; }
    .hrf-header {
        background: linear-gradient(135deg, rgba(20, 29, 46, 0.95) 0%, rgba(15, 22, 36, 0.95) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22); border-radius: 12px; padding: 16px 22px; margin-bottom: 14px;
    }
    .hrf-panel-note {
        background: rgba(15, 23, 42, 0.72); border-left: 3px solid #38bdf8;
        border-radius: 0 8px 8px 0; padding: 10px 14px; margin-bottom: 12px; color: #cbd5e1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hrf-header">
        <h1 style="margin: 0 0 4px 0; font-size: 1.65rem; color: #f8fafc;">HRF Statistics & Rolling Volatility Studio</h1>
        <p style="margin: 0; color: #94a3b8; font-size: 0.9rem;">
            Custom-timeframe rolling volatility (mean, median, mode), [0–1] statistical risk score, return distributions, streaks, 24h clock pivots, and price magnets.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Data & Timeframe")
data_url_input = st.sidebar.text_input("Data Link Override (Optional)", value="")
active_data_url = data_url_input.strip() if data_url_input.strip() else DEFAULT_DATA_URL.strip()
tf_choice = st.sidebar.selectbox("Base Timeframe", TF_OPTIONS, index=3)
use_all_bars = st.sidebar.checkbox("Show All Loaded Bars", value=False)
chart_window_bars = st.sidebar.slider("Recent Bars Window", min_value=50, max_value=50000, value=400, step=50, disabled=use_all_bars)

if st.sidebar.button("Clear Cache & Free Memory"):
    st.cache_data.clear()
    gc.collect()
    st.rerun()

status_slot = st.sidebar.empty()


def _slice_window(series_or_df, bars, all_bars=False):
    return series_or_df if all_bars else series_or_df.tail(max(10, int(bars)))


def calculate_hrf_path_drawdown(price_series):
    prices = np.asarray(price_series, dtype=np.float32)
    if prices.size == 0:
        return np.zeros(0, dtype=np.float32)
    peaks = np.maximum.accumulate(prices)
    return np.where(prices >= peaks, 0.0, (prices - peaks) / np.where(peaks == 0.0, 1.0, peaks)).astype(np.float32)


def _extract_gdrive_id(url):
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m2 = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    return m2.group(1) if m2 else None


def _open_remote_response(raw_url):
    u = raw_url.strip()
    file_id = _extract_gdrive_id(u)
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0"}
    if file_id:
        dl_url = f"https://drive.usercontent.google.com/download?export=download&id={file_id}&confirm=t"
        resp = session.get(dl_url, headers=headers, stream=True, timeout=180)
        resp.raise_for_status()
        if "text/html" in resp.headers.get("Content-Type", ""):
            action_match = re.search(r'action="([^"]+)"', resp.text)
            inputs = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', resp.text))
            if action_match and inputs:
                resp = session.get(action_match.group(1).replace("&amp;", "&"), params=inputs, headers=headers, stream=True, timeout=180)
                resp.raise_for_status()
        if "text/html" in resp.headers.get("Content-Type", ""):
            raise ValueError("Google Drive returned HTML instead of file data.")
        return resp
    resp = session.get(u, headers=headers, stream=True, timeout=180)
    resp.raise_for_status()
    return resp


def _normalize_ohlcv(df):
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if not isinstance(out.index, pd.DatetimeIndex):
        time_col = next((c for c in ["time", "timestamp", "date", "open_time", "datetime"] if c in out.columns), None)
        if time_col is not None:
            ts = out[time_col]
            if pd.api.types.is_numeric_dtype(ts):
                s_vals = pd.to_numeric(ts, errors="coerce")
                max_v = float(s_vals.max()) if not s_vals.dropna().empty else 0.0
                unit = "us" if max_v > 1e14 else ("ms" if max_v > 1e11 else "s")
                out.index = pd.to_datetime(s_vals, unit=unit, errors="coerce")
            else:
                out.index = pd.to_datetime(ts, errors="coerce")
        else:
            out.index = pd.to_datetime(out.index, errors="coerce")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")
    out.index.name = "time"
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in out.columns:
            out[col] = out["close"] if (col in {"open", "high", "low"} and "close" in out.columns) else 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    out = out[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    out = out[~out.index.isna()].sort_index()
    return out[~out.index.duplicated(keep="last")]


def _resample_ohlcv(df, rule):
    if df is None or df.empty or not rule:
        return df
    return df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["close"])


@st.cache_data(ttl=3600, max_entries=1, show_spinner="Caching base BTC archive...")
def _load_base_archive_once(raw_url):
    resp = _open_remote_response(raw_url)
    raw_bytes = resp.content
    if not raw_bytes:
        raise ValueError("Remote file returned empty bytes.")
    is_parquet = ".parquet" in raw_url.lower() or raw_bytes[:4] == b"PAR1" or raw_bytes[-4:] == b"PAR1"
    buf = io.BytesIO(raw_bytes)
    del raw_bytes
    gc.collect()
    if is_parquet:
        raw_df = pd.read_parquet(buf, engine="pyarrow")
        del buf
        gc.collect()
        cleaned = _normalize_ohlcv(raw_df)
        del raw_df
        gc.collect()
        return cleaned if not cleaned.empty else None
    chunks = []
    for part in pd.read_csv(buf, chunksize=100000):
        c = _normalize_ohlcv(part)
        if not c.empty:
            chunks.append(c)
    del buf
    gc.collect()
    if not chunks:
        return None
    merged = pd.concat(chunks).sort_index()
    return merged[~merged.index.duplicated(keep="last")]


@st.cache_data(ttl=1800, max_entries=8, show_spinner=False)
def _get_resampled_archive(raw_url, tf_label):
    rule = TF_TO_RULE.get(tf_label)
    if not rule:
        return None
    base_df = _load_base_archive_once(raw_url)
    return _resample_ohlcv(base_df, rule) if base_df is not None and not base_df.empty else None


@st.cache_data(ttl=120, max_entries=8, show_spinner=False)
def _fetch_kraken_ohlc(tf_label):
    tf_map = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1day": 1440, "1 week": 10080, "1month": 21600, "quarterly": 21600, "annually": 21600}
    resp = requests.get(f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval={tf_map.get(tf_label, 1440)}", timeout=12)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise ValueError(", ".join(payload["error"]))
    result = payload.get("result", {})
    candle_key = next((k for k in result if k != "last"), None)
    if not candle_key or not result[candle_key]:
        return None
    df = pd.DataFrame(result[candle_key], columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["time"] = pd.to_datetime(pd.to_numeric(df["ts"], errors="coerce"), unit="s")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    df = df.dropna(subset=["time", "close"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if tf_label in {"1month": "1ME", "quarterly": "QE", "annually": "YE"}:
        df = _resample_ohlcv(df, {"1month": "1ME", "quarterly": "QE", "annually": "YE"}[tf_label])
    return df[["open", "high", "low", "close", "volume"]]


@st.cache_data(ttl=180, max_entries=8, show_spinner=False)
def load_btc_data(tf_label, file_url):
    notes = []
    df_live = None
    try:
        df_live = _fetch_kraken_ohlc(tf_label)
        if df_live is not None and not df_live.empty:
            notes.append(f"Kraken ({len(df_live)} bars)")
    except Exception as exc:
        notes.append(f"Kraken note: {exc}")
    if file_url.strip():
        try:
            df_file = _get_resampled_archive(file_url.strip(), tf_label)
            if df_file is not None and not df_file.empty:
                notes.append(f"Archive ({len(df_file)} bars)")
                if df_live is None or df_live.empty:
                    return df_file, "Source: " + " | ".join(notes)
                older = df_file[df_file.index < df_live.index.min()]
                if not older.empty:
                    merged = pd.concat([older, df_live]).sort_index()
                    merged = merged[~merged.index.duplicated(keep="last")]
                    return merged, f"Source: Archive + Kraken ({len(merged)} bars)"
                return df_live, "Source: " + " | ".join(notes)
        except Exception as exc:
            notes.append(f"Archive error: {exc}")
    return df_live, ("Source: " + " | ".join(notes) if notes else "")


def compute_rolling_tf_volatility_stats(df_stat_tf, roll_bars=24, round_step=0.05):
    if df_stat_tf is None or df_stat_tf.empty or "close" not in df_stat_tf.columns:
        return pd.DataFrame()
    w = max(2, int(roll_bars))
    vol_pct = (df_stat_tf["close"].astype(np.float64).pct_change().abs() * 100.0).fillna(0.0)
    step = max(float(round_step), 1e-4)
    binned = (np.round(vol_pct / step) * step).round(4).to_numpy(dtype=np.float64)
    n = len(binned)
    mode_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        vals, counts = np.unique(binned[max(0, i - w + 1) : i + 1], return_counts=True)
        mode_arr[i] = vals[int(np.argmax(counts))]
    return pd.DataFrame({
        "Bar_Volatility_Pct": vol_pct,
        "Roll_Mean_Vol": vol_pct.rolling(w, min_periods=1).mean(),
        "Roll_Median_Vol": vol_pct.rolling(w, min_periods=1).median(),
        "Roll_Mode_Vol": pd.Series(mode_arr, index=df_stat_tf.index),
    }, index=df_stat_tf.index)


def normalize_series_0_to_1(series, method="Rolling Min-Max", lookback=200):
    s = pd.Series(series, dtype=np.float64).replace([np.inf, -np.inf], np.nan)
    w = max(10, int(lookback))
    if method == "Rolling Min-Max":
        r_min, r_max = s.rolling(w, min_periods=max(5, w // 4)).min(), s.rolling(w, min_periods=max(5, w // 4)).max()
        norm = (s - r_min) / (r_max - r_min).replace(0.0, np.nan)
    elif method == "Rolling Z-Score Sigmoid":
        r_mean, r_std = s.rolling(w, min_periods=max(5, w // 4)).mean(), s.rolling(w, min_periods=max(5, w // 4)).std().replace(0.0, np.nan)
        norm = 1.0 / (1.0 + np.exp(-((s - r_mean) / r_std).clip(-10.0, 10.0)))
    else:
        s_min, s_max = s.min(), s.max()
        norm = (s - s_min) / ((s_max - s_min) if (s_max - s_min) != 0 else np.nan)
    return norm.clip(0.0, 1.0)


def compute_statistical_risk_series(df, norm_method="Rolling Min-Max", lookback=200, roll_w=14, streak_n=5, fwd_horizon=7, clock_hour=21, price_level=60000.0, tol_pct=0.5):
    work = df.dropna(subset=["open", "high", "low", "close"]).copy()
    idx, n = work.index, len(work)
    opens, closes = work["open"].to_numpy(dtype=np.float64), work["close"].to_numpy(dtype=np.float64)
    ret_pct = pd.Series(closes, index=idx).pct_change() * 100.0
    roll_ret_mean = ret_pct.rolling(max(2, int(roll_w)), min_periods=1).mean()
    roll_ret_vol = ret_pct.rolling(max(2, int(roll_w)), min_periods=1).std().replace(0.0, np.nan)
    ret_z = ((ret_pct - roll_ret_mean) / roll_ret_vol).clip(-5.0, 5.0)
    dirs = np.where(closes > opens, 1, np.where(closes < opens, -1, 0))
    signed_streak = np.zeros(n, dtype=np.float64)
    for i in range(n):
        signed_streak[i] = float(dirs[i]) if (i == 0 or dirs[i] == 0 or dirs[i] != dirs[i - 1]) else signed_streak[i - 1] + float(dirs[i])
    streak_pressure = pd.Series(np.clip(signed_streak / max(1.0, float(streak_n)), -2.0, 2.0), index=idx)
    dd_pct = pd.Series(calculate_hrf_path_drawdown(closes) * 100.0, index=idx)
    lvl = float(price_level)
    band = max(lvl * (float(tol_pct) / 100.0), 1e-6)
    dist_magnet_pct = pd.Series((closes - lvl) / band, index=idx).clip(-10.0, 10.0)
    raw_c = pd.DataFrame({"Return_Z": ret_z, "Rolling_Return": roll_ret_mean, "Streak_Pressure": streak_pressure, "Drawdown_Position": dd_pct, "Magnet_Distance": dist_magnet_pct}, index=idx)
    norm_df = pd.DataFrame({c: normalize_series_0_to_1(raw_c[c], method=norm_method, lookback=int(lookback)) for c in raw_c.columns}, index=idx)
    instant_risk = norm_df.mean(axis=1)
    return {"instant_risk": instant_risk, "rolling_risk": instant_risk.rolling(max(2, int(roll_w)), min_periods=1).mean(), "median_risk": norm_df.median(axis=1)}


def classify_market_bias(risk_val):
    if np.isnan(risk_val):
        return "Insufficient Data"
    if risk_val >= 0.80:
        return "Overheated / High Risk (Bearish Reversal Watch)"
    if risk_val >= 0.60:
        return "Bullish Momentum / Elevated Risk Zone"
    if risk_val >= 0.40:
        return "Neutral / Balanced Regime"
    if risk_val >= 0.20:
        return "Cool / Accumulation Bias Zone"
    return "Deep Oversold / Low Risk (Bullish Reversal Watch)"


df_btc, src_note = load_btc_data(tf_choice, active_data_url)
if src_note:
    status_slot.caption(src_note)
if df_btc is None or df_btc.empty:
    st.error("Unable to load BTC OHLCV data.")
    st.stop()

close_btc = df_btc["close"].dropna()

st.subheader("Rolling Custom-Timeframe Volatility & Change (Mean, Median, Mode)")
vt1, vt2, vt3 = st.columns(3)
with vt1:
    stat_custom_tf = st.selectbox("Volatility Timeframe", TF_OPTIONS, index=TF_OPTIONS.index(tf_choice))
with vt2:
    stat_vol_roll_w = st.number_input("Rolling Window (Bars)", min_value=2, max_value=500, value=24, step=1)
with vt3:
    stat_vol_mode_step = st.number_input("Mode Bin Step (%)", min_value=0.01, max_value=5.0, value=0.05, step=0.01)

df_stat_tf_data, _ = load_btc_data(stat_custom_tf, active_data_url)
vol_stats_df = compute_rolling_tf_volatility_stats(df_stat_tf_data, roll_bars=int(stat_vol_roll_w), round_step=float(stat_vol_mode_step))

if not vol_stats_df.empty:
    vm1, vm2, vm3, vm4 = st.columns(4)
    vm1.metric(f"Latest {stat_custom_tf} Volatility", f"{float(vol_stats_df['Bar_Volatility_Pct'].iloc[-1]):.3f}%")
    vm2.metric(f"Rolling Mean ({int(stat_vol_roll_w)}b)", f"{float(vol_stats_df['Roll_Mean_Vol'].iloc[-1]):.3f}%")
    vm3.metric(f"Rolling Median ({int(stat_vol_roll_w)}b)", f"{float(vol_stats_df['Roll_Median_Vol'].iloc[-1]):.3f}%")
    vm4.metric(f"Rolling Mode ({int(stat_vol_roll_w)}b)", f"{float(vol_stats_df['Roll_Mode_Vol'].iloc[-1]):.3f}%")

    vol_w = _slice_window(vol_stats_df, chart_window_bars, use_all_bars)
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Scatter(x=vol_w.index, y=vol_w["Bar_Volatility_Pct"], name=f"{stat_custom_tf} Bar Vol (%)", line=dict(color="#64748b", width=1.1)))
    fig_vol.add_trace(go.Scatter(x=vol_w.index, y=vol_w["Roll_Mean_Vol"], name=f"Rolling Mean ({int(stat_vol_roll_w)}b)", line=dict(color="#38bdf8", width=2.0)))
    fig_vol.add_trace(go.Scatter(x=vol_w.index, y=vol_w["Roll_Median_Vol"], name=f"Rolling Median ({int(stat_vol_roll_w)}b)", line=dict(color="#fbbf24", width=2.0)))
    fig_vol.add_trace(go.Scatter(x=vol_w.index, y=vol_w["Roll_Mode_Vol"], name=f"Rolling Mode ({int(stat_vol_roll_w)}b)", line=dict(color="#f472b6", width=2.0)))
    fig_vol.update_layout(title=f"Rolling Volatility Stats — {stat_custom_tf}", template="plotly_dark", height=380, hovermode="x unified", paper_bgcolor="rgba(11,15,23,0.0)", plot_bgcolor="rgba(15,23,42,0.78)")
    st.plotly_chart(fig_vol, use_container_width=True, key="stats_vol_fig")

st.subheader("Statistical Risk Score [0–1]")
sr_pack = compute_statistical_risk_series(df_btc, price_level=float(close_btc.iloc[-1]) if not close_btc.empty else 60000.0)
latest_sr = float(sr_pack["rolling_risk"].iloc[-1]) if pd.notna(sr_pack["rolling_risk"].iloc[-1]) else np.nan
st.metric("Stat Risk Roll [0–1]", f"{latest_sr:.3f}" if pd.notna(latest_sr) else "N/A")
st.info(f"**Statistical Risk Regime:** {classify_market_bias(latest_sr)}")

fig_sr, ax_sr = plt.subplots(figsize=(13.5, 3.6))
sr_rw = _slice_window(sr_pack["rolling_risk"], chart_window_bars, use_all_bars)
ax_sr.plot(sr_rw.index, sr_rw.to_numpy(dtype=np.float64), color="#fbbf24", linewidth=2.2, label="Rolling Statistical Risk [0–1]")
ax_sr.axhline(0.80, color="#f87171", linestyle="--", linewidth=1.0)
ax_sr.axhline(0.20, color="#34d399", linestyle="--", linewidth=1.0)
ax_sr.set_ylim(-0.02, 1.02)
ax_sr.grid(True, color="#1e293b", alpha=0.6)
ax_sr.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155")
plt.tight_layout()
st.pyplot(fig_sr)
plt.close(fig_sr)

gc.collect()
