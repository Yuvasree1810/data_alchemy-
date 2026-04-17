"""
app.py
------
Streamlit Frontend for the AI-Powered Smart ETL Pipeline.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import time
import sys
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent))

st.set_page_config(
    page_title="Smart ETL Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
.main { background-color: #f0f2f6; }
.metric-card {
    background: white; border-radius: 12px;
    padding: 20px 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    border-left: 5px solid #3498db; margin-bottom: 16px;
}
.metric-card.green  { border-left-color: #2ecc71; }
.metric-card.red    { border-left-color: #e74c3c; }
.metric-card.orange { border-left-color: #f39c12; }
.metric-card.purple { border-left-color: #9b59b6; }
.metric-value { font-size:32px; font-weight:700; color:#2c3e50; line-height:1.2; }
.metric-label { font-size:12px; color:#7f8c8d; text-transform:uppercase;
                letter-spacing:0.8px; margin-top:4px; }
.section-header { font-size:20px; font-weight:700; color:#2c3e50;
                  padding:8px 0; border-bottom:2px solid #3498db;
                  margin-bottom:20px; }
.info-box    { background:#eaf4fb; border-left:4px solid #3498db;
               border-radius:6px; padding:12px 16px; margin:8px 0; font-size:14px; }
.warning-box { background:#fef9e7; border-left:4px solid #f39c12;
               border-radius:6px; padding:12px 16px; margin:8px 0; font-size:14px; }
.danger-box  { background:#fde8e8; border-left:4px solid #e74c3c;
               border-radius:6px; padding:12px 16px; margin:8px 0; font-size:14px; }
.success-box { background:#e8f8f0; border-left:4px solid #2ecc71;
               border-radius:6px; padding:12px 16px; margin:8px 0; font-size:14px; }
.log-container { background:#1e1e1e; color:#00ff41;
                 font-family:'Courier New',monospace; font-size:12px;
                 padding:16px; border-radius:8px; max-height:300px;
                 overflow-y:auto; line-height:1.8; }
.api-card { background:white; border-radius:12px; padding:20px;
            box-shadow:0 2px 8px rgba(0,0,0,0.08);
            border-top:4px solid #3498db; margin-bottom:16px; }
.sidebar-logo { text-align:center; padding:10px 0 20px 0;
                font-size:22px; font-weight:800; color:#2c3e50; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════
def init_session():
    defaults = {
        "raw_df"           : None,
        "clean_df"         : None,
        "enriched_df"      : None,
        "transform_report" : None,
        "chart_paths"      : {},
        "load_results"     : {},
        "report_results"   : {},
        "pipeline_ran"     : False,
        "pipeline_logs"    : [],
        "data_source"      : "Uploaded File",
        "upload_name"      : "",
        "schema_suggestion": None,
        "active_page"      : "🏠 Home",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ══════════════════════════════════════════════════════════════════
# SAFE DATAFRAME GETTER  ← fixes the ValueError
# ══════════════════════════════════════════════════════════════════
def get_best_df():
    """
    Returns the most enriched available DataFrame.
    Uses explicit 'is not None' checks to avoid pandas
    ValueError: truth value of DataFrame is ambiguous.
    """
    if st.session_state.get("enriched_df") is not None:
        return st.session_state["enriched_df"]
    if st.session_state.get("clean_df") is not None:
        return st.session_state["clean_df"]
    if st.session_state.get("raw_df") is not None:
        return st.session_state["raw_df"]
    return None


# ══════════════════════════════════════════════════════════════════
# AUTO CONFIG
# ══════════════════════════════════════════════════════════════════
def build_auto_config(df: pd.DataFrame) -> dict:
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    required     = numeric_cols[:6] if len(numeric_cols) > 6 else numeric_cols

    valid_ranges = {}
    for col in numeric_cols:
        data = df[col].dropna()
        if len(data) < 2:
            continue
        q1, q99  = float(data.quantile(0.01)), float(data.quantile(0.99))
        spread   = q99 - q1
        valid_ranges[col] = {
            "min": round(q1  - spread * 3, 4),
            "max": round(q99 + spread * 3, 4)
        }

    fill_strategy = {col: "median" for col in numeric_cols}

    db_url = "sqlite:///etl_output.db"
    try:
        from utils import get_db_url
        db_url = get_db_url()
    except Exception:
        pass

    return {
        "transform": {
            "required_columns": required,
            "valid_ranges"     : valid_ranges,
            "fill_strategy"    : fill_strategy,
        },
        "anomaly" : {"z_score_threshold": 3.0, "iqr_multiplier": 1.5},
        "pipeline": {"output_csv_path": "data/processed_output.csv"},
        "database": {"url": db_url, "table_name": "etl_data"},
        "logging" : {"level": "INFO"},
    }


def get_smart_config(df: pd.DataFrame) -> dict:
    try:
        from utils import load_config
        config       = load_config()
        numeric_cols = list(df.select_dtypes(include=np.number).columns)

        matched = [
            c for c in config["transform"].get("required_columns", [])
            if c in df.columns
        ]
        if not matched:
            matched = numeric_cols[:6] if len(numeric_cols) > 6 else numeric_cols
        config["transform"]["required_columns"] = matched

        fills = config["transform"].get("fill_strategy", {})
        for col in numeric_cols:
            if col not in fills:
                fills[col] = "median"
        config["transform"]["fill_strategy"] = fills

        ranges = config["transform"].get("valid_ranges", {})
        for col in numeric_cols:
            if col not in ranges:
                data = df[col].dropna()
                if len(data) < 2:
                    continue
                q1, q99 = float(data.quantile(0.01)), float(data.quantile(0.99))
                spread  = q99 - q1
                ranges[col] = {
                    "min": round(q1  - spread * 3, 4),
                    "max": round(q99 + spread * 3, 4)
                }
        config["transform"]["valid_ranges"] = ranges
        return config

    except Exception:
        return build_auto_config(df)


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════
def log_msg(msg: str, level: str = "INFO"):
    ts  = datetime.now().strftime("%H:%M:%S")
    tag = {"INFO":"✅","WARN":"⚠️","ERROR":"❌","RUN":"🔄"}.get(level,"•")
    st.session_state["pipeline_logs"].append(f"[{ts}] {tag} {msg}")


def render_metric_card(value, label, color="blue"):
    st.markdown(f"""
    <div class="metric-card {color}">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)


def load_dataframe(uploaded_file):
    name = uploaded_file.name.lower()
    if   name.endswith(".csv"):              return pd.read_csv(uploaded_file)
    elif name.endswith((".xlsx", ".xls")):   return pd.read_excel(uploaded_file)
    elif name.endswith(".json"):             return pd.read_json(uploaded_file)
    else:
        st.error("Unsupported format. Use CSV, Excel, or JSON.")
        return None


def infer_schema_suggestions(df: pd.DataFrame) -> dict:
    out = {
        "has_time": False, "time_col": None,
        "numeric_cols": [], "categorical_cols": [],
        "suggestions": [], "pipeline_type": "general"
    }
    for col in df.columns:
        if any(k in col.lower() for k in ["time","date","ts","timestamp"]):
            out["has_time"] = True
            out["time_col"] = col
            break
    if not out["has_time"]:
        for col in df.select_dtypes(include="object").columns:
            try:
                pd.to_datetime(df[col], errors="raise")
                out["has_time"] = True
                out["time_col"] = col
                break
            except Exception:
                pass

    out["numeric_cols"]     = list(df.select_dtypes(include=np.number).columns)
    out["categorical_cols"] = list(df.select_dtypes(include="object").columns)

    if out["has_time"]:
        out["suggestions"].append("⏱️ Time column detected — Time Series Analysis recommended")
        out["pipeline_type"] = "time_series"
    if len(out["numeric_cols"]) >= 2:
        out["suggestions"].append("🔍 Multiple numeric columns — Anomaly Detection will run")
    if len(out["numeric_cols"]) >= 3:
        out["suggestions"].append("📊 Rich numeric data — Correlation Heatmap will be generated")
    if out["categorical_cols"]:
        out["suggestions"].append("🏷️ Categorical columns detected — Distribution analysis included")

    miss_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100
    if miss_pct > 0:
        out["suggestions"].append(
            f"⚠️ {miss_pct:.1f}% missing values — Auto-fill will be applied"
        )
    return out


def get_dataset_suggestion(query: str) -> dict:
    q = query.lower()
    templates = {
        "weather" : {"columns":["timestamp","temperature","humidity","wind_speed","pressure"],
                     "tip":"Weather data — sensor anomalies are common.","pipeline":"time_series"},
        "sales"   : {"columns":["date","product","region","quantity","revenue","cost"],
                     "tip":"Sales data — detect revenue spikes/dips.","pipeline":"time_series"},
        "stock"   : {"columns":["date","open","high","low","close","volume"],
                     "tip":"Stock data — Z-score on volume works well.","pipeline":"time_series"},
        "health"  : {"columns":["patient_id","age","bmi","blood_pressure","glucose"],
                     "tip":"Health data — strict validation needed.","pipeline":"anomaly"},
        "sensor"  : {"columns":["timestamp","sensor_id","value","unit","location"],
                     "tip":"IoT data — IQR detects dropouts well.","pipeline":"time_series"},
        "customer": {"columns":["customer_id","age","purchase_amount","frequency","churn"],
                     "tip":"Customer data — purchase outliers common.","pipeline":"general"},
        "crypto"  : {"columns":["timestamp","symbol","price","volume","market_cap"],
                     "tip":"Crypto data — highly volatile, expect many anomalies.","pipeline":"time_series"},
        "energy"  : {"columns":["timestamp","consumption_kwh","voltage","current","temperature"],
                     "tip":"Energy data — spikes indicate equipment faults.","pipeline":"time_series"},
        "traffic" : {"columns":["timestamp","location","vehicle_count","speed","occupancy"],
                     "tip":"Traffic data — detect congestion anomalies.","pipeline":"time_series"},
    }
    for key, val in templates.items():
        if key in q:
            return val
    return {"columns":["id","value","category","timestamp"],
            "tip":"General dataset — full ETL applied.","pipeline":"general"}


def generate_sample_df(query: str, suggestion: dict) -> pd.DataFrame:
    rows   = 50
    sample = {}
    cols   = suggestion["columns"]

    time_col = next((c for c in cols if c in ["timestamp","date"]), None)
    if time_col:
        sample[time_col] = pd.date_range("2024-01-01", periods=rows, freq="h")

    id_keys = ["patient_id","customer_id","sensor_id","id"]
    for col in cols:
        if col in id_keys:
            sample[col] = range(1, rows+1)

    cat_map = {
        "product":["A","B","C"], "region":["North","South","East","West"],
        "category":["X","Y","Z"], "unit":["celsius","Pa","m/s"],
        "location":["Zone1","Zone2"], "diagnosis":["pos","neg"],
        "churn":[0,1], "symbol":["BTC","ETH","BNB"],
    }
    for col in cols:
        if col in cat_map:
            sample[col] = np.random.choice(cat_map[col], rows)

    skip    = set(["timestamp","date"]+id_keys+list(cat_map.keys()))
    ranges  = {
        "temperature":(20,40),"humidity":(30,90),"wind_speed":(0,50),
        "pressure":(990,1020),"open":(100,200),"high":(105,210),
        "low":(95,195),"close":(100,205),"volume":(1000,50000),
        "quantity":(1,500),"revenue":(100,10000),"cost":(50,5000),
        "age":(18,80),"bmi":(15,40),"blood_pressure":(60,140),
        "glucose":(70,200),"purchase_amount":(10,1000),"frequency":(1,30),
        "value":(0,100),"price":(100,60000),"market_cap":(1e6,1e12),
        "consumption_kwh":(10,500),"voltage":(210,240),"current":(0,100),
        "vehicle_count":(0,200),"speed":(0,120),"occupancy":(0,100),
    }

    anom_planted = missing_planted = False
    for col in cols:
        if col in sample or col in skip:
            continue
        lo, hi = ranges.get(col, (0, 100))
        vals   = np.random.uniform(lo, hi, rows).round(2)
        if not anom_planted:
            vals[np.random.randint(5, rows-5)] = 999.0
            anom_planted = True
        if not missing_planted:
            vals[np.random.randint(5, rows-5)] = np.nan
            missing_planted = True
        sample[col] = vals

    return pd.DataFrame(sample)


# ══════════════════════════════════════════════════════════════════
# LIVE API FETCHERS  (multiple sources)
# ══════════════════════════════════════════════════════════════════
def fetch_weather_api(lat, lon, city, days) -> pd.DataFrame:
    url    = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": ("temperature_2m,relative_humidity_2m,"
                   "wind_speed_10m,precipitation,surface_pressure"),
        "forecast_days": days
    }
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({
        "timestamp"           : pd.to_datetime(h["time"]),
        "temperature_2m"      : h["temperature_2m"],
        "relative_humidity_2m": h["relative_humidity_2m"],
        "wind_speed_10m"      : h["wind_speed_10m"],
        "precipitation"       : h["precipitation"],
        "surface_pressure"    : h["surface_pressure"],
        "city"                : city,
    })


def fetch_crypto_api(coins: list, vs: str = "usd") -> pd.DataFrame:
    """CoinGecko public API — no key needed."""
    ids = ",".join(coins)
    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        "vs_currency"           : vs,
        "ids"                   : ids,
        "order"                 : "market_cap_desc",
        "per_page"              : len(coins),
        "page"                  : 1,
        "sparkline"             : False,
        "price_change_percentage": "1h,24h,7d",
    }
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    rows = []
    for c in data:
        rows.append({
            "timestamp"      : datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
            "symbol"         : c.get("symbol","").upper(),
            "name"           : c.get("name",""),
            "price_usd"      : c.get("current_price", np.nan),
            "market_cap_usd" : c.get("market_cap", np.nan),
            "volume_24h"     : c.get("total_volume", np.nan),
            "change_1h_pct"  : c.get("price_change_percentage_1h_in_currency", np.nan),
            "change_24h_pct" : c.get("price_change_percentage_24h_in_currency", np.nan),
            "change_7d_pct"  : c.get("price_change_percentage_7d_in_currency", np.nan),
            "high_24h"       : c.get("high_24h", np.nan),
            "low_24h"        : c.get("low_24h", np.nan),
            "circulating_supply": c.get("circulating_supply", np.nan),
        })
    return pd.DataFrame(rows)


def fetch_air_quality_api(lat, lon, city) -> pd.DataFrame:
    """Open-Meteo Air Quality API — no key needed."""
    url    = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude" : lat,
        "longitude": lon,
        "hourly"   : ("pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,"
                      "sulphur_dioxide,ozone,us_aqi"),
        "forecast_days": 1,
    }
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({
        "timestamp"       : pd.to_datetime(h["time"]),
        "pm10"            : h["pm10"],
        "pm2_5"           : h["pm2_5"],
        "carbon_monoxide" : h["carbon_monoxide"],
        "nitrogen_dioxide": h["nitrogen_dioxide"],
        "sulphur_dioxide" : h["sulphur_dioxide"],
        "ozone"           : h["ozone"],
        "us_aqi"          : h["us_aqi"],
        "city"            : city,
    })
    return df


def fetch_earthquake_api(min_mag: float, days: int) -> pd.DataFrame:
    """USGS Earthquake API — no key needed."""
    from datetime import timedelta
    end   = datetime.utcnow()
    start = end - timedelta(days=days)
    url   = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    params = {
        "format"    : "geojson",
        "starttime" : start.strftime("%Y-%m-%d"),
        "endtime"   : end.strftime("%Y-%m-%d"),
        "minmagnitude": min_mag,
        "orderby"   : "time",
        "limit"     : 200,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    features = r.json()["features"]
    rows = []
    for f in features:
        p = f["properties"]
        g = f["geometry"]["coordinates"]
        rows.append({
            "timestamp"  : pd.to_datetime(p["time"], unit="ms"),
            "magnitude"  : p.get("mag", np.nan),
            "depth_km"   : g[2] if len(g) > 2 else np.nan,
            "longitude"  : g[0],
            "latitude"   : g[1],
            "place"      : p.get("place", ""),
            "alert"      : p.get("alert", "none") or "none",
            "tsunami"    : int(p.get("tsunami", 0)),
            "felt_reports": p.get("felt", 0) or 0,
            "significance": p.get("sig", 0),
        })
    return pd.DataFrame(rows)


def fetch_covid_api(country: str) -> pd.DataFrame:
    """disease.sh — no key needed."""
    url = f"https://disease.sh/v3/covid-19/historical/{country}?lastdays=90"
    r   = requests.get(url, timeout=15)
    r.raise_for_status()
    data   = r.json()
    timeline = data.get("timeline", data)
    cases    = timeline.get("cases", {})
    deaths   = timeline.get("deaths", {})
    recovered= timeline.get("recovered", {})

    dates = sorted(cases.keys())
    rows  = []
    prev_cases = prev_deaths = prev_rec = 0
    for d in dates:
        c = cases.get(d, 0)
        de= deaths.get(d, 0)
        re= recovered.get(d, 0)
        rows.append({
            "timestamp"       : pd.to_datetime(d),
            "total_cases"     : c,
            "total_deaths"    : de,
            "total_recovered" : re,
            "new_cases"       : max(0, c  - prev_cases),
            "new_deaths"      : max(0, de - prev_deaths),
            "new_recovered"   : max(0, re - prev_rec),
            "country"         : country,
        })
        prev_cases = c; prev_deaths = de; prev_rec = re
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# PIPELINE RUNNER
# ══════════════════════════════════════════════════════════════════
def run_pipeline_streamlit(df: pd.DataFrame, config: dict):
    st.session_state["pipeline_logs"] = []
    progress = st.progress(0, text="Initializing pipeline...")
    log_box  = st.empty()

    def refresh():
        txt = "<br>".join(st.session_state["pipeline_logs"][-20:])
        log_box.markdown(
            f'<div class="log-container">{txt}</div>',
            unsafe_allow_html=True
        )

    try:
        # Stage 1 — Transform
        progress.progress(15, text="🔄 Stage 1/5 — Transforming...")
        log_msg("Starting transformation", "RUN")
        log_msg(f"Input: {df.shape[0]} rows × {df.shape[1]} cols")
        refresh(); time.sleep(0.3)

        from transform import run_transformation
        clean_df, transform_report = run_transformation(df, config)
        st.session_state["clean_df"]         = clean_df
        st.session_state["transform_report"] = transform_report

        valid   = int(clean_df["is_valid"].sum())
        invalid = len(clean_df) - valid
        log_msg(f"Transform done — {len(clean_df)} rows, {valid} valid, {invalid} flagged")
        refresh()

        # Stage 2 — Anomaly Detection
        progress.progress(38, text="🤖 Stage 2/5 — Anomaly detection...")
        log_msg("Running Z-score + IQR ensemble", "RUN")
        refresh(); time.sleep(0.3)

        from anomaly import run_anomaly_detection
        enriched_df, _ = run_anomaly_detection(clean_df, config)
        st.session_state["enriched_df"] = enriched_df

        anom = int(enriched_df["is_anomaly"].sum())
        rate = round(anom / len(enriched_df) * 100, 2)
        log_msg(f"Anomaly detection done — {anom} anomalies ({rate}%)")
        if anom > 0:
            log_msg(f"Max score: {enriched_df['anomaly_score'].max():.3f}", "WARN")
        refresh()

        # Stage 3 — Load
        progress.progress(58, text="💾 Stage 3/5 — Saving data...")
        log_msg("Saving to CSV + Database", "RUN")
        refresh(); time.sleep(0.3)

        from load import run_load
        load_results = run_load(enriched_df, config)
        st.session_state["load_results"] = load_results
        log_msg(f"Saved → {load_results.get('csv_path','N/A')}")
        refresh()

        # Stage 4 — Visualize
        progress.progress(76, text="📊 Stage 4/5 — Generating charts...")
        log_msg("Generating visualizations", "RUN")
        refresh(); time.sleep(0.3)

        from visualize import run_visualization
        chart_paths = run_visualization(enriched_df, config)
        st.session_state["chart_paths"] = chart_paths
        log_msg(f"Generated {sum(1 for p in chart_paths.values() if p)} charts")
        refresh()

        # Stage 5 — Report
        progress.progress(90, text="📄 Stage 5/5 — Building report...")
        log_msg("Generating HTML report", "RUN")
        refresh(); time.sleep(0.3)

        from report import run_report
        report_results = run_report(
            enriched_df      = enriched_df,
            transform_report = transform_report,
            chart_paths      = chart_paths,
            load_results     = load_results,
            config           = config,
            data_source      = st.session_state.get("data_source","Upload")
        )
        st.session_state["report_results"] = report_results
        log_msg(f"Report → {report_results.get('html_path','N/A')}")
        refresh()

        progress.progress(100, text="✅ Pipeline complete!")
        log_msg("━"*38)
        log_msg("PIPELINE COMPLETED SUCCESSFULLY ✅")
        log_msg("━"*38)
        refresh()

        st.session_state["pipeline_ran"] = True
        time.sleep(0.5)
        st.rerun()

    except Exception as e:
        progress.progress(100, text="❌ Pipeline failed")
        log_msg(f"PIPELINE ERROR: {str(e)}", "ERROR")
        refresh()
        st.error(f"Pipeline failed: {e}")
        raise


# ══════════════════════════════════════════════════════════════════
# PLOTLY BUILDERS
# ══════════════════════════════════════════════════════════════════
def _num_cols(df):
    excl = {"anomaly_score","is_valid","is_anomaly","pipeline_version"}
    return [c for c in df.select_dtypes(include=np.number).columns if c not in excl]

def _time_col(df):
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
    for c in df.columns:
        if any(k in c.lower() for k in ["time","date","ts"]):
            return c
    return None

def build_time_series_plotly(df):
    cols = _num_cols(df); tc = _time_col(df)
    if not cols: return go.Figure()
    n   = len(cols)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        subplot_titles=cols, vertical_spacing=0.06)
    palette = ["#3498db","#2ecc71","#e67e22","#9b59b6","#e74c3c","#1abc9c"]
    xv = df[tc] if tc else df.index
    for i, col in enumerate(cols, 1):
        fig.add_trace(go.Scatter(x=xv, y=df[col], mode="lines",
            name=col, line=dict(color=palette[(i-1)%len(palette)], width=2),
            showlegend=True), row=i, col=1)
        if "is_anomaly" in df.columns:
            an = df[df["is_anomaly"]==True]
            if not an.empty:
                ax = an[tc] if tc else an.index
                fig.add_trace(go.Scatter(x=ax, y=an[col], mode="markers",
                    name="Anomaly", marker=dict(color="red",size=12,symbol="x",
                    line=dict(width=2)), showlegend=(i==1),
                    hovertemplate=f"<b>ANOMALY</b><br>{col}: %{{y}}<br>"
                                  "Score: %{customdata:.3f}<extra></extra>",
                    customdata=an["anomaly_score"]), row=i, col=1)
    fig.update_layout(height=max(300,280*n),
        title="Time Series — All Metrics with Anomaly Overlay",
        plot_bgcolor="white", paper_bgcolor="white",
        hovermode="x unified",
        legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1))
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig

def build_distribution_plotly(df):
    cols = _num_cols(df)
    if not cols: return go.Figure()
    nc = min(2, len(cols)); nr = (len(cols)+nc-1)//nc
    fig = make_subplots(rows=nr, cols=nc, subplot_titles=cols)
    pal = ["#3498db","#2ecc71","#e67e22","#9b59b6","#e74c3c","#1abc9c"]
    for i, col in enumerate(cols):
        r, c = i//nc+1, i%nc+1
        fig.add_trace(go.Histogram(x=df[col].dropna(), name=col,
            marker_color=pal[i%len(pal)], opacity=0.75, nbinsx=25,
            showlegend=False,
            hovertemplate=f"{col}: %{{x}}<br>Count: %{{y}}<extra></extra>"),
            row=r, col=c)
        if "is_anomaly" in df.columns:
            for v in df.loc[df["is_anomaly"]==True, col].dropna():
                fig.add_vline(x=v, line_dash="dash",
                              line_color="red", line_width=2, row=r, col=c)
    fig.update_layout(height=max(350,320*nr),
        title="Feature Distributions with Anomaly Markers",
        plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    return fig

def build_heatmap_plotly(df):
    cols = _num_cols(df)
    if len(cols) < 2: return go.Figure()
    corr = df[cols].corr().round(3)
    fig  = go.Figure(go.Heatmap(z=corr.values,
        x=corr.columns.tolist(), y=corr.index.tolist(),
        colorscale="RdBu", zmid=0,
        text=corr.values.round(2), texttemplate="%{text}",
        textfont=dict(size=11), hoverongaps=False,
        hovertemplate="Row:%{y}<br>Col:%{x}<br>Corr:%{z:.3f}<extra></extra>"))
    fig.update_layout(title="Correlation Heatmap",
                      height=500, plot_bgcolor="white", paper_bgcolor="white")
    return fig

def build_anomaly_score_plotly(df):
    if "anomaly_score" not in df.columns: return go.Figure()
    tc   = _time_col(df)
    xv   = df[tc].astype(str) if tc else df.index.astype(str)
    clrs = df["anomaly_score"].apply(
        lambda s: "#e74c3c" if s>=0.5 else "#f39c12" if s>0 else "#2ecc71")
    rsn  = (df["anomaly_reason"] if "anomaly_reason" in df.columns
            else pd.Series([""]*len(df)))
    fig  = go.Figure(go.Bar(x=xv, y=df["anomaly_score"],
        marker_color=clrs, text=rsn,
        hovertemplate="<b>%{x}</b><br>Score:%{y:.3f}<br>%{text}<extra></extra>"))
    fig.add_hline(y=0.5, line_dash="dash", line_color="red",
                  annotation_text="Anomaly threshold")
    fig.update_layout(title="Anomaly Score per Record",
        xaxis_title="Record", yaxis_title="Score",
        yaxis=dict(range=[0,1.15]), height=420,
        plot_bgcolor="white", paper_bgcolor="white")
    return fig

def build_scatter_plotly(df):
    cols = _num_cols(df)[:4]
    if len(cols) < 2: return go.Figure()
    pf  = df.copy()
    col = "is_anomaly" if "is_anomaly" in pf.columns else None
    if col: pf[col] = pf[col].astype(str)
    fig = px.scatter_matrix(pf, dimensions=cols, color=col,
        color_discrete_map={"True":"#e74c3c","False":"#3498db"},
        title="Scatter Matrix — Feature Relationships", opacity=0.6)
    fig.update_traces(diagonal_visible=False)
    fig.update_layout(height=600, plot_bgcolor="white", paper_bgcolor="white")
    return fig

def build_box_plotly(df):
    cols = _num_cols(df)
    if not cols: return go.Figure()
    pal  = ["#3498db","#2ecc71","#e67e22","#9b59b6","#e74c3c","#1abc9c"]
    fig  = go.Figure()
    for i, col in enumerate(cols):
        fig.add_trace(go.Box(y=df[col].dropna(), name=col,
            marker_color=pal[i%len(pal)], boxmean="sd",
            hovertemplate=f"<b>{col}</b><br>Value:%{{y}}<extra></extra>"))
    fig.update_layout(title="Box Plots — Spread & Outliers",
        height=450, plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    return fig


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-logo">⚡ Smart ETL<br>
        <span style="font-size:13px;font-weight:400;color:#7f8c8d;">
        AI-Powered Pipeline</span></div>""", unsafe_allow_html=True)
        st.divider()

        pages = ["🏠 Home","📥 Data Input","⚙️ Pipeline Control",
                 "📊 Data Overview","🔍 Anomaly Analysis",
                 "📈 Visualization Hub","📄 Reports"]

        for page in pages:
            active = st.session_state["active_page"] == page
            if st.button(page, use_container_width=True,
                         type="primary" if active else "secondary"):
                st.session_state["active_page"] = page
                st.rerun()

        st.divider()
        st.markdown("**Pipeline Status**")
        if st.session_state["pipeline_ran"]:
            df = st.session_state.get("enriched_df")
            if df is not None:
                st.success("✅ Pipeline Complete")
                anom = int(df["is_anomaly"].sum()) \
                       if "is_anomaly" in df.columns else 0
                st.caption(f"📦 Rows      : {len(df)}")
                st.caption(f"✅ Clean     : {len(df)-anom}")
                st.caption(f"🚨 Anomalies : {anom}")
                st.caption(f"📁 {st.session_state.get('upload_name','—')}")
        else:
            st.info("⏳ Not yet run")
            if st.session_state["raw_df"] is not None:
                st.caption(
                    f"Loaded: {st.session_state['raw_df'].shape[0]} rows"
                )
        st.divider()
        st.caption("🎓 B.Tech AI & DS Student Project")
        st.caption("v1.0.0 | Smart ETL Pipeline")


# ══════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div style="background:linear-gradient(135deg,#2C3E50,#3498db);
                color:white;padding:40px;border-radius:16px;margin-bottom:28px;">
        <h1 style="margin:0;font-size:32px;">⚡ AI-Powered Smart ETL Dashboard</h1>
        <p style="margin:10px 0 0;opacity:0.85;font-size:16px;">
        Upload any dataset → Auto-clean → Detect anomalies → Visualize → Report
        </p>
    </div>""", unsafe_allow_html=True)

    features = [
        ("📥","Smart Ingestion","CSV, Excel, JSON or 5 live APIs. Auto-detects schema."),
        ("🤖","AI Anomaly Detection","Z-score + IQR ensemble with confidence scores."),
        ("📊","Interactive Charts","Time series, heatmap, distributions — all Plotly."),
        ("🔧","Auto Transform","Missing values, duplicates, type conversion."),
        ("📄","Report Generation","Professional HTML report with insights and charts."),
        ("💾","Data Loading","Clean data → CSV + DB. Bad rows → quarantine."),
    ]
    cols = st.columns(3)
    for i,(icon,title,desc) in enumerate(features):
        with cols[i%3]:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:28px;margin-bottom:8px">{icon}</div>
                <div style="font-weight:700;font-size:15px;margin-bottom:6px">{title}</div>
                <div style="font-size:13px;color:#7f8c8d">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">🌐 Available Live APIs</div>',
                unsafe_allow_html=True)
    apis = [
        ("🌤️","Weather API","Open-Meteo — Temperature, Humidity, Wind, Pressure","Free, no key"),
        ("💰","Crypto API","CoinGecko — Prices, Market Cap, Volume, Changes","Free, no key"),
        ("🌫️","Air Quality API","Open-Meteo AQ — PM2.5, PM10, CO, NO2, Ozone","Free, no key"),
        ("🌍","Earthquake API","USGS — Magnitude, Depth, Location, Alert","Free, no key"),
        ("🦠","COVID-19 API","disease.sh — Cases, Deaths, Recovered (90 days)","Free, no key"),
    ]
    ac = st.columns(3)
    for i,(icon,name,desc,badge) in enumerate(apis):
        with ac[i%3]:
            st.markdown(f"""
            <div class="api-card">
                <div style="font-size:24px">{icon}</div>
                <div style="font-weight:700;margin:6px 0">{name}</div>
                <div style="font-size:12px;color:#7f8c8d;margin-bottom:8px">{desc}</div>
                <span style="background:#e8f8f0;color:#1e8449;padding:2px 10px;
                             border-radius:20px;font-size:11px;font-weight:700">
                    {badge}</span>
            </div>""", unsafe_allow_html=True)

    if st.session_state["pipeline_ran"]:
        st.markdown("---")
        st.markdown('<div class="section-header">📊 Last Pipeline Run</div>',
                    unsafe_allow_html=True)
        df = st.session_state.get("enriched_df")
        if df is not None:
            anom  = int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else 0
            valid = int(df["is_valid"].sum())   if "is_valid"   in df.columns else len(df)
            c1,c2,c3,c4,c5 = st.columns(5)
            with c1: render_metric_card(len(df),"Total Rows","blue")
            with c2: render_metric_card(valid,"Valid Rows","green")
            with c3: render_metric_card(anom,"Anomalies","red")
            with c4: render_metric_card(f"{round(anom/len(df)*100,1)}%","Anomaly Rate","orange")
            with c5: render_metric_card(len(df.columns),"Columns","purple")


# ══════════════════════════════════════════════════════════════════
# PAGE: DATA INPUT
# ══════════════════════════════════════════════════════════════════
def page_data_input():
    st.markdown('<div class="section-header">📥 Data Input</div>',
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        ["📁 Upload File", "🔍 Search Dataset", "🌐 Live APIs"]
    )

    # ── TAB 1: Upload ──────────────────────────────────────────────
    with tab1:
        st.markdown("#### Drag & Drop Your Dataset")
        st.markdown("Supported: **CSV**, **Excel (.xlsx/.xls)**, **JSON**")
        uploaded = st.file_uploader("Choose file",
            type=["csv","xlsx","xls","json"], label_visibility="collapsed")
        if uploaded:
            with st.spinner("Loading..."):
                df = load_dataframe(uploaded)
            if df is not None:
                st.session_state.update({
                    "raw_df": df, "upload_name": uploaded.name,
                    "pipeline_ran": False, "data_source": "Uploaded File"
                })
                sugg = infer_schema_suggestions(df)
                st.session_state["schema_suggestion"] = sugg
                st.success(f"✅ Loaded **{uploaded.name}** — "
                           f"{df.shape[0]} rows × {df.shape[1]} cols")
                for s in sugg["suggestions"]:
                    st.markdown(f'<div class="info-box">{s}</div>',
                                unsafe_allow_html=True)
                st.markdown("#### 👁️ Preview")
                st.dataframe(df.head(10), use_container_width=True)
                st.markdown("#### 🏷️ Column Info")
                st.dataframe(pd.DataFrame({
                    "Column": df.columns, "Type": df.dtypes.astype(str).values,
                    "Non-Null": df.count().values,
                    "Null": df.isnull().sum().values,
                    "Unique": df.nunique().values,
                }), use_container_width=True)

    # ── TAB 2: Search ──────────────────────────────────────────────
    with tab2:
        st.markdown("#### 🔍 Search for Dataset Type")
        query = st.text_input("Describe your dataset",
            placeholder="e.g. weather, sales, stock, crypto, health...")
        if query:
            sugg = get_dataset_suggestion(query)
            st.markdown(f'<div class="info-box">💡 {sugg["tip"]}</div>',
                        unsafe_allow_html=True)
            st.markdown("**Expected columns:** " +
                        " → ".join(f"`{c}`" for c in sugg["columns"]))
            st.markdown(f"**Pipeline type:** `{sugg['pipeline']}`")

            if st.button("📋 Generate Sample Dataset", type="primary"):
                sdf  = generate_sample_df(query, sugg)
                s    = infer_schema_suggestions(sdf)
                st.session_state.update({
                    "raw_df": sdf,
                    "upload_name": f"sample_{query.replace(' ','_')}.csv",
                    "pipeline_ran": False,
                    "data_source": f"Sample: {query}",
                    "schema_suggestion": s,
                })
                st.success(f"✅ Generated sample **{query}** — {len(sdf)} rows")
                for sg in s["suggestions"]:
                    st.markdown(f'<div class="info-box">{sg}</div>',
                                unsafe_allow_html=True)
                st.dataframe(sdf.head(10), use_container_width=True)

    # ── TAB 3: Live APIs ───────────────────────────────────────────
    with tab3:
        st.markdown("#### 🌐 Fetch Live Data from Public APIs")
        st.markdown("All APIs are **free** and require **no API key**.")

        api_choice = st.selectbox("Choose Data Source", [
            "🌤️ Weather (Open-Meteo)",
            "💰 Cryptocurrency (CoinGecko)",
            "🌫️ Air Quality (Open-Meteo)",
            "🌍 Earthquakes (USGS)",
            "🦠 COVID-19 (disease.sh)",
        ])

        st.divider()

        # ── Weather ──────────────────────────────────────────────
        if "Weather" in api_choice:
            st.markdown("##### 🌤️ Live Weather Data")
            c1, c2 = st.columns(2)
            with c1:
                lat   = st.number_input("Latitude",  value=13.08)
                city  = st.text_input("City Name", value="Chennai")
            with c2:
                lon   = st.number_input("Longitude", value=80.27)
                days  = st.slider("Forecast Days", 1, 7, 3)

            st.markdown("**Quick City Select:**")
            qc = st.columns(5)
            cities = {"Chennai":(13.08,80.27),"Mumbai":(19.08,72.88),
                      "Delhi":(28.61,77.21),"Bangalore":(12.97,77.59),
                      "Kolkata":(22.57,88.36)}
            for btn_col,(cname,(clat,clon)) in zip(qc, cities.items()):
                with btn_col:
                    if st.button(cname, key=f"w_{cname}",
                                 use_container_width=True):
                        st.session_state["_wlat"]  = clat
                        st.session_state["_wlon"]  = clon
                        st.session_state["_wcity"] = cname
                        st.rerun()
            if "_wlat" in st.session_state:
                lat  = st.session_state.pop("_wlat")
                lon  = st.session_state.pop("_wlon")
                city = st.session_state.pop("_wcity")

            if st.button("🌤️ Fetch Weather Data", type="primary",
                         use_container_width=True):
                with st.spinner(f"Fetching weather for {city}..."):
                    try:
                        df = fetch_weather_api(lat, lon, city, days)
                        _store_api_data(df, f"weather_{city}", city)
                        st.success(f"✅ {len(df)} rows fetched for {city}")
                        c1,c2,c3,c4 = st.columns(4)
                        with c1: st.metric("🌡️ Avg Temp",
                            f"{df['temperature_2m'].mean():.1f}°C")
                        with c2: st.metric("💧 Avg Humidity",
                            f"{df['relative_humidity_2m'].mean():.1f}%")
                        with c3: st.metric("💨 Max Wind",
                            f"{df['wind_speed_10m'].max():.1f} km/h")
                        with c4: st.metric("🌧️ Total Rain",
                            f"{df['precipitation'].sum():.1f} mm")
                        st.dataframe(df.head(10), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ {e}")

        # ── Crypto ───────────────────────────────────────────────
        elif "Crypto" in api_choice:
            st.markdown("##### 💰 Live Cryptocurrency Data")
            coin_options = {
                "Bitcoin":"bitcoin","Ethereum":"ethereum",
                "BNB":"binancecoin","Solana":"solana",
                "XRP":"ripple","Cardano":"cardano",
                "Dogecoin":"dogecoin","Polygon":"matic-network",
            }
            selected_coins = st.multiselect(
                "Select Coins", list(coin_options.keys()),
                default=["Bitcoin","Ethereum","BNB","Solana"]
            )
            currency = st.selectbox("vs Currency", ["usd","eur","inr","gbp"])

            if st.button("💰 Fetch Crypto Data", type="primary",
                         use_container_width=True):
                if not selected_coins:
                    st.warning("Select at least one coin.")
                else:
                    with st.spinner("Fetching from CoinGecko..."):
                        try:
                            ids = [coin_options[c] for c in selected_coins]
                            df  = fetch_crypto_api(ids, currency)
                            _store_api_data(df, "crypto_live", "CoinGecko")
                            st.success(f"✅ {len(df)} coins fetched")
                            c1,c2,c3 = st.columns(3)
                            with c1: st.metric("💰 Top Price",
                                f"{currency.upper()} "
                                f"{df['price_usd'].max():,.2f}")
                            with c2: st.metric("📈 Best 24h",
                                f"{df['change_24h_pct'].max():.2f}%")
                            with c3: st.metric("📉 Worst 24h",
                                f"{df['change_24h_pct'].min():.2f}%")
                            st.dataframe(df, use_container_width=True)
                        except Exception as e:
                            st.error(f"❌ {e}")

        # ── Air Quality ───────────────────────────────────────────
        elif "Air Quality" in api_choice:
            st.markdown("##### 🌫️ Live Air Quality Data")
            c1, c2 = st.columns(2)
            with c1:
                lat  = st.number_input("Latitude",  value=13.08, key="aqlat")
                city = st.text_input("City Name", value="Chennai", key="aqcity")
            with c2:
                lon  = st.number_input("Longitude", value=80.27,  key="aqlon")

            if st.button("🌫️ Fetch Air Quality Data", type="primary",
                         use_container_width=True):
                with st.spinner(f"Fetching air quality for {city}..."):
                    try:
                        df = fetch_air_quality_api(lat, lon, city)
                        _store_api_data(df, f"air_{city}", city)
                        st.success(f"✅ {len(df)} rows fetched for {city}")
                        c1,c2,c3,c4 = st.columns(4)
                        with c1: st.metric("🌫️ Avg PM2.5",
                            f"{df['pm2_5'].mean():.1f}")
                        with c2: st.metric("💨 Avg PM10",
                            f"{df['pm10'].mean():.1f}")
                        with c3: st.metric("🔴 Max AQI",
                            f"{df['us_aqi'].max():.0f}")
                        with c4: st.metric("🟡 Avg Ozone",
                            f"{df['ozone'].mean():.1f}")
                        st.dataframe(df.head(10), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ {e}")

        # ── Earthquake ────────────────────────────────────────────
        elif "Earthquake" in api_choice:
            st.markdown("##### 🌍 Live Earthquake Data (USGS)")
            c1, c2 = st.columns(2)
            with c1:
                min_mag = st.slider("Minimum Magnitude", 1.0, 8.0, 3.0, 0.5)
            with c2:
                eq_days = st.slider("Past Days", 1, 30, 7)

            if st.button("🌍 Fetch Earthquake Data", type="primary",
                         use_container_width=True):
                with st.spinner("Fetching from USGS..."):
                    try:
                        df = fetch_earthquake_api(min_mag, eq_days)
                        _store_api_data(df, "earthquake_usgs", "USGS")
                        st.success(f"✅ {len(df)} earthquakes fetched "
                                   f"(M≥{min_mag}, last {eq_days} days)")
                        c1,c2,c3,c4 = st.columns(4)
                        with c1: st.metric("🔴 Max Magnitude",
                            f"{df['magnitude'].max():.1f}")
                        with c2: st.metric("📊 Avg Magnitude",
                            f"{df['magnitude'].mean():.2f}")
                        with c3: st.metric("⬇️ Avg Depth",
                            f"{df['depth_km'].mean():.1f} km")
                        with c4: st.metric("🌊 Tsunami Alerts",
                            int(df['tsunami'].sum()))
                        st.dataframe(df.head(15), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ {e}")

        # ── COVID-19 ──────────────────────────────────────────────
        elif "COVID" in api_choice:
            st.markdown("##### 🦠 COVID-19 Historical Data (90 days)")
            countries = {
                "India":"india","USA":"usa","Brazil":"brazil",
                "Germany":"germany","UK":"uk","France":"france",
                "Italy":"italy","Russia":"russia","Japan":"japan",
            }
            country_name = st.selectbox("Select Country",
                                        list(countries.keys()))

            if st.button("🦠 Fetch COVID Data", type="primary",
                         use_container_width=True):
                with st.spinner(f"Fetching COVID data for {country_name}..."):
                    try:
                        df = fetch_covid_api(countries[country_name])
                        _store_api_data(
                            df, f"covid_{country_name}", country_name
                        )
                        st.success(
                            f"✅ {len(df)} days of data for {country_name}"
                        )
                        c1,c2,c3 = st.columns(3)
                        with c1: st.metric("📈 Total Cases",
                            f"{df['total_cases'].iloc[-1]:,}")
                        with c2: st.metric("💀 Total Deaths",
                            f"{df['total_deaths'].iloc[-1]:,}")
                        with c3: st.metric("📅 Peak New Cases",
                            f"{df['new_cases'].max():,}")
                        st.dataframe(df.tail(10), use_container_width=True)
                    except Exception as e:
                        st.error(f"❌ {e}")


def _store_api_data(df: pd.DataFrame, name: str, source: str):
    """Helper to store fetched API data into session state."""
    sugg = infer_schema_suggestions(df)
    st.session_state.update({
        "raw_df"           : df,
        "upload_name"      : f"{name}.csv",
        "pipeline_ran"     : False,
        "data_source"      : f"Live API — {source}",
        "schema_suggestion": sugg,
    })


# ══════════════════════════════════════════════════════════════════
# PAGE: PIPELINE CONTROL
# ══════════════════════════════════════════════════════════════════
def page_pipeline_control():
    st.markdown('<div class="section-header">⚙️ Pipeline Control</div>',
                unsafe_allow_html=True)

    if st.session_state["raw_df"] is None:
        st.warning("⚠️ No data loaded. Go to **📥 Data Input** first.")
        return

    df = st.session_state["raw_df"]
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### ⚙️ Configuration")
        source = st.selectbox("Data Source Label",
            ["Uploaded File","Live API","Sample Dataset","Both"])
        st.session_state["data_source"] = source

        st.markdown("#### 📋 Dataset Summary")
        num_cols = list(df.select_dtypes(include=np.number).columns)
        d1,d2,d3 = st.columns(3)
        with d1: st.metric("Rows",    df.shape[0])
        with d2: st.metric("Columns", df.shape[1])
        with d3: st.metric("Numeric", len(num_cols))
        st.metric("Missing", int(df.isnull().sum().sum()))
        st.markdown("**Columns to analyze:**")
        for col in num_cols:
            st.caption(f"  • {col}")

    with c2:
        st.markdown("#### 🤖 Smart Suggestions")
        sugg = st.session_state.get("schema_suggestion") \
               or infer_schema_suggestions(df)
        for s in sugg["suggestions"]:
            st.markdown(f'<div class="info-box">{s}</div>',
                        unsafe_allow_html=True)
        if not sugg["suggestions"]:
            st.markdown('<div class="info-box">'
                        '✅ Standard ETL pipeline will be applied'
                        '</div>', unsafe_allow_html=True)

        st.markdown("#### 🔄 Pipeline Stages")
        for s in ["1️⃣  Schema Detection & Column Matching",
                   "2️⃣  Data Type Conversion",
                   "3️⃣  Missing Value Imputation (median/mean)",
                   "4️⃣  Duplicate Removal",
                   "5️⃣  Range Validation (auto-bounds)",
                   "6️⃣  Anomaly Detection (Z-score + IQR)",
                   "7️⃣  Save CSV + Database",
                   "8️⃣  Generate 6 Visualizations",
                   "9️⃣  Build HTML Report"]:
            st.caption(s)

    st.divider()
    rb1, rb2 = st.columns([1, 3])
    with rb1:
        run = st.button("🚀 Run Smart Pipeline", type="primary",
                        use_container_width=True)
    with rb2:
        st.markdown('<div class="info-box">⚡ Auto-builds config from '
                    'your actual column names — works on ANY dataset.</div>',
                    unsafe_allow_html=True)

    if run:
        config = get_smart_config(df)
        st.markdown("---")
        st.markdown("#### 📋 Pipeline Execution Log")
        run_pipeline_streamlit(df, config)


# ══════════════════════════════════════════════════════════════════
# PAGE: DATA OVERVIEW   ← ValueError fixed here
# ══════════════════════════════════════════════════════════════════
def page_data_overview():
    st.markdown('<div class="section-header">📊 Data Overview</div>',
                unsafe_allow_html=True)

    # ── FIX: explicit is not None checks ──────────────────────────
    df = get_best_df()
    if df is None:
        st.warning("⚠️ No data available. Run the pipeline first.")
        return

    label = ("enriched (post-pipeline)"
             if st.session_state.get("enriched_df") is not None
             else "raw (pipeline not run yet)")
    st.caption(f"Showing: **{label}** — "
               f"{df.shape[0]} rows × {df.shape[1]} cols")

    anom  = (int(df["is_anomaly"].sum())
             if "is_anomaly" in df.columns else 0)
    valid = (int(df["is_valid"].sum())
             if "is_valid"   in df.columns else len(df))

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: render_metric_card(len(df),          "Total Rows",  "blue")
    with c2: render_metric_card(valid,             "Valid Rows",  "green")
    with c3: render_metric_card(anom,              "Anomalies",   "red")
    with c4: render_metric_card(len(df.columns),   "Columns",     "purple")
    with c5: render_metric_card(
        int(df.isnull().sum().sum()), "Remaining Nulls", "orange")

    st.divider()
    tab1, tab2, tab3 = st.tabs(["👁️ Preview","📐 Statistics","🏷️ Column Info"])

    with tab1:
        rows      = st.slider("Rows to preview", 5, min(200,len(df)), 10)
        all_cols  = df.columns.tolist()
        show_cols = st.multiselect("Select columns", all_cols,
                                   default=all_cols[:min(8,len(all_cols))])
        if show_cols:
            st.dataframe(df[show_cols].head(rows), use_container_width=True)
        st.download_button("⬇️ Download Processed CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="processed_data.csv", mime="text/csv")

    with tab2:
        num_df = df.select_dtypes(include=np.number)
        if not num_df.empty:
            st.dataframe(num_df.describe().round(4), use_container_width=True)
        else:
            st.info("No numeric columns.")

    with tab3:
        st.dataframe(pd.DataFrame([{
            "Column": col, "Type": str(df[col].dtype),
            "Non-Null": int(df[col].count()),
            "Null Count": int(df[col].isnull().sum()),
            "Null %": f"{df[col].isnull().mean()*100:.1f}%",
            "Unique": int(df[col].nunique()),
        } for col in df.columns]), use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# PAGE: ANOMALY ANALYSIS
# ══════════════════════════════════════════════════════════════════
def page_anomaly_analysis():
    st.markdown('<div class="section-header">🔍 Anomaly Analysis</div>',
                unsafe_allow_html=True)

    df = st.session_state.get("enriched_df")
    if df is None:
        st.warning("⚠️ Run the pipeline first.")
        return
    if "is_anomaly" not in df.columns:
        st.info("No anomaly detection results found.")
        return

    total = len(df)
    anom  = int(df["is_anomaly"].sum())
    rate  = round(anom/total*100, 2)

    c1,c2,c3,c4 = st.columns(4)
    with c1: render_metric_card(total,        "Total Records","blue")
    with c2: render_metric_card(total-anom,   "Clean Records","green")
    with c3: render_metric_card(anom,         "Anomalies",    "red")
    with c4: render_metric_card(f"{rate}%",   "Anomaly Rate", "orange")

    st.divider()
    tab1,tab2,tab3 = st.tabs(["🚨 Anomalous","✅ Clean","📊 Score Chart"])

    with tab1:
        adf = df[df["is_anomaly"]==True].copy()
        if adf.empty:
            st.markdown('<div class="success-box">'
                        '✅ No anomalies — data is clean!</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="danger-box">'
                        f'🚨 {len(adf)} anomalous records</div>',
                        unsafe_allow_html=True)
            mn = st.slider("Min anomaly score", 0.0, 1.0, 0.0, 0.05)
            flt = adf[adf["anomaly_score"]>=mn]
            dcols = [c for c in flt.columns
                     if c not in {"pipeline_version","processed_at"}]
            try:
                st.dataframe(
                    flt[dcols].style.background_gradient(
                        subset=["anomaly_score"], cmap="Reds"),
                    use_container_width=True)
            except Exception:
                st.dataframe(flt[dcols], use_container_width=True)
            st.download_button("⬇️ Download Anomalies CSV",
                adf.to_csv(index=False).encode("utf-8"),
                file_name="anomalies.csv", mime="text/csv")

    with tab2:
        cdf   = df[df["is_anomaly"]==False]
        dcols = [c for c in cdf.columns
                 if c not in {"pipeline_version","processed_at"}]
        st.caption(f"{len(cdf)} clean records")
        st.dataframe(cdf[dcols].head(100), use_container_width=True)

    with tab3:
        st.plotly_chart(build_anomaly_score_plotly(df),
                        use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# PAGE: VISUALIZATION HUB   ← ValueError fixed here
# ══════════════════════════════════════════════════════════════════
def page_visualization_hub():
    st.markdown('<div class="section-header">📈 Visualization Hub</div>',
                unsafe_allow_html=True)

    # ── FIX: explicit is not None checks ──────────────────────────
    df = None
    if st.session_state.get("enriched_df") is not None:
        df = st.session_state["enriched_df"]
    elif st.session_state.get("clean_df") is not None:
        df = st.session_state["clean_df"]

    if df is None:
        st.warning("⚠️ Run the pipeline first to see visualizations.")
        return

    chart_options = {
        "📉 Time Series"        : "time_series",
        "📊 Distributions"      : "distributions",
        "🌡️ Correlation Heatmap": "heatmap",
        "🎯 Anomaly Scores"     : "anomaly_scores",
        "🔵 Scatter Matrix"     : "scatter",
        "📦 Box Plots"          : "boxplot",
    }

    selected = st.multiselect("Charts to display",
        list(chart_options.keys()),
        default=list(chart_options.keys()),
        label_visibility="collapsed")

    if not selected:
        st.info("Select at least one chart.")
        return

    st.divider()

    builders = {
        "time_series"  : build_time_series_plotly,
        "distributions": build_distribution_plotly,
        "heatmap"      : build_heatmap_plotly,
        "anomaly_scores": build_anomaly_score_plotly,
        "scatter"      : build_scatter_plotly,
        "boxplot"      : build_box_plotly,
    }

    for i in range(0, len(selected), 2):
        gcols = st.columns(2)
        for j in range(2):
            idx = i+j
            if idx >= len(selected): break
            name = selected[idx]
            key  = chart_options[name]
            with gcols[j]:
                st.markdown(f"**{name}**")
                fig = builders[key](df)
                if fig.data:
                    compact = go.Figure(fig)
                    compact.update_layout(height=360)
                    st.plotly_chart(compact, use_container_width=True,
                                    key=f"g_{key}_{i}_{j}")
                    with st.expander("🔍 Expand full interactive view"):
                        st.plotly_chart(fig, use_container_width=True,
                                        key=f"e_{key}_{i}_{j}")
                else:
                    st.info(f"Not enough data for {name}")


# ══════════════════════════════════════════════════════════════════
# PAGE: REPORTS
# ══════════════════════════════════════════════════════════════════
def page_reports():
    st.markdown('<div class="section-header">📄 Reports</div>',
                unsafe_allow_html=True)

    rdir       = Path("reports")
    html_files = sorted(rdir.glob("*.html"),
        key=lambda f: f.stat().st_mtime, reverse=True) \
        if rdir.exists() else []

    if not html_files:
        st.warning("⚠️ No reports yet. Run the pipeline first.")
        return

    latest   = html_files[0]
    mod_time = datetime.fromtimestamp(
        latest.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")

    c1,c2,c3 = st.columns(3)
    with c1: render_metric_card(latest.name,                      "Latest Report","blue")
    with c2: render_metric_card(mod_time,                         "Generated At", "green")
    with c3: render_metric_card(f"{latest.stat().st_size//1024} KB","File Size",  "purple")

    st.divider()
    st.markdown("#### ⬇️ Download")
    d1,d2,d3 = st.columns(3)

    with d1:
        with open(latest,"rb") as f:
            st.download_button("📄 Download HTML", f.read(),
                file_name=latest.name, mime="text/html",
                type="primary", use_container_width=True)

    pdf_files = sorted(rdir.glob("*.pdf"),
        key=lambda f: f.stat().st_mtime, reverse=True) if rdir.exists() else []
    with d2:
        if pdf_files:
            with open(pdf_files[0],"rb") as f:
                st.download_button("📕 Download PDF", f.read(),
                    file_name=pdf_files[0].name,
                    mime="application/pdf", use_container_width=True)
        else:
            st.button("📕 PDF Not Available", disabled=True,
                      use_container_width=True)

    with d3:
        cp = Path(st.session_state.get("load_results",{})
                  .get("csv_path","data/processed_output.csv"))
        if cp.exists():
            with open(cp,"rb") as f:
                st.download_button("📊 Download CSV", f.read(),
                    file_name="processed_data.csv", mime="text/csv",
                    use_container_width=True)

    st.divider()
    st.markdown("#### 📂 All Reports")
    for f in html_files[:10]:
        ra,rb,rc = st.columns([4,2,1])
        with ra: st.text(f.name)
        with rb: st.caption(datetime.fromtimestamp(
            f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"))
        with rc:
            with open(f,"rb") as fh:
                st.download_button("⬇️", fh.read(),
                    file_name=f.name, mime="text/html",
                    key=f"dl_{f.name}")

    logs = st.session_state.get("pipeline_logs",[])
    if logs:
        st.divider()
        st.markdown("#### 📋 Last Pipeline Logs")
        st.markdown(
            f'<div class="log-container">{"<br>".join(logs)}</div>',
            unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# MAIN ROUTER
# ══════════════════════════════════════════════════════════════════
def main():
    render_sidebar()
    page = st.session_state["active_page"]
    if   page == "🏠 Home":              page_home()
    elif page == "📥 Data Input":        page_data_input()
    elif page == "⚙️ Pipeline Control":  page_pipeline_control()
    elif page == "📊 Data Overview":     page_data_overview()
    elif page == "🔍 Anomaly Analysis":  page_anomaly_analysis()
    elif page == "📈 Visualization Hub": page_visualization_hub()
    elif page == "📄 Reports":           page_reports()

if __name__ == "__main__":
    main()