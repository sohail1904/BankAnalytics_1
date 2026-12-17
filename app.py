from pathlib import Path
import pandas as pd
import streamlit as st
import altair as alt

from models import frontier, equity_curve
from extra_pages import render, interpretation
from advanced_pages import render_advanced, PAGES
from course_pages import render_course, COURSE_PAGES
from enhancement_pages import render_enhancement, ENHANCEMENT_PAGES
from algo_trading_pages import render_algo_lab
from sixbank_pages import BANK_CODES, BANK_LABELS as SIX_BANK_LABELS, render_sixbank_eda, render_sixbank_ml, render_sixbank_portfolio, render_sixbank_entropy, render_sixbank_lag, render_sixbank_decision
from market_data import (
    build_session_frames, fetch_yahoo_ohlcv, yahoo_public_display_authorized,
)

ROOT = Path(__file__).parent
DATA = ROOT / "data"
BANK_LABELS = SIX_BANK_LABELS

st.set_page_config(page_title="BankAnalytics | Group 6", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
    .block-container {padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1500px;}
    [data-testid="stSidebar"] {min-width: 260px; max-width: 285px;}
    [data-testid="stSidebar"] .block-container {padding-top: 1.1rem;}
    h1 {letter-spacing: -0.035em;}
    h2, h3 {letter-spacing: -0.02em;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.14); padding: .65rem .8rem; border-radius: .7rem;}
    div[data-testid="stDataFrame"] {border-radius: .65rem; overflow: hidden;}
    .small-muted {font-size: .82rem; opacity: .72;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_base(name: str) -> pd.DataFrame:
    path = DATA / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Required project dataset not found: {path.name}")
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        # Empty optional research artefacts must not crash unrelated modules.
        return pd.DataFrame()

@st.cache_data(ttl=3600, show_spinner="Fetching licensed Yahoo Finance data…")
def fetch_yahoo_cached(period: str) -> dict[str, pd.DataFrame]:
    raw = fetch_yahoo_ohlcv(period=period, secrets=st.secrets)
    return build_session_frames(raw)

# Group the full module catalogue into a compact navigation. No analytical page is removed.
PAGE_GROUPS = {
    "Overview": ["Executive Investment Dashboard", "Financial overview"],
    "Bank & Market Research": [
        "Stock performance", "Economic events & limitations", "Exploratory data analysis",
        "Data Quality & Reliability", "CAPM & Market Attribution", "Advanced Event Study",
    ],
    "Machine Learning & Econometrics": [
        "Machine learning & evaluation", "Logistic regression diagnostics",
        "Entropy & CHAID tree comparison", "Decision tree & explainable AI",
        "Ensemble & walk-forward validation", "Distributed lag model", "Markov chain",
        "Model Calibration & Monitoring",
    ],
    "Portfolio & Risk": [
        "Portfolio optimization", "Goal programming", "Classroom portfolio simulation",
        "Risk & Monte Carlo", "Dynamic portfolio rebalancing", "Portfolio Risk Contribution",
        "Bank stability & anomaly detection", "Investment decision engine",
    ],
    "Trading & Backtesting": [
        "Algorithmic trading", "Advanced Algorithmic Trading Lab", "Integrated trading lab",
        "Combined trading & mean reversion", "GARCH & market regimes",
    ],
    "Reports & Data": ["Research Report Generator"],
}

# Sidebar: compact navigation, shared settings, and an optional session-only data upload.
st.sidebar.markdown("## BankAnalytics")
st.sidebar.caption("Group 6 · Financial Analytics")
section = st.sidebar.selectbox("Workspace", list(PAGE_GROUPS), index=0, key="workspace_section")
page = st.sidebar.selectbox("Module", PAGE_GROUPS[section], key="workspace_page")

with st.sidebar.expander("Analysis settings", expanded=False):
    bank = st.selectbox("Individual bank", BANK_CODES,
                        format_func=lambda x: BANK_LABELS[x], key="selected_bank")
    rf = st.slider("Annual risk-free rate (%)", 0.0, 12.0, 6.0, 0.25,
                   key="risk_free_rate") / 100

# The app is public, but no market-data redistribution licence has been supplied.
yahoo_authorized = yahoo_public_display_authorized(st.secrets)
with st.sidebar.expander("Market data source", expanded=False):
    st.caption("Public mode defaults to synthetic demonstration data. It is not actual NSE or Yahoo Finance data.")
    source_options = ["Synthetic public demo", "Upload my authorized OHLCV CSV"]
    if yahoo_authorized:
        source_options.insert(1, "Yahoo Finance (licensed public display)")
    source = st.selectbox("Data source", source_options, key="market_source")
    uploaded = None
    if source == "Upload my authorized OHLCV CSV":
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="market_upload")
        st.download_button("Download CSV template",
                           (ROOT / "market_data_upload_template.csv").read_bytes(),
                           file_name="market_data_upload_template.csv", mime="text/csv")
        st.caption("Required columns: Date, Bank, Open, High, Low, Close, Volume. Include all six bank codes and NIFTY for portfolio and market attribution. File is held in this browser session only and is not saved to the repository.")
    elif source == "Yahoo Finance (licensed public display)":
        period = st.selectbox("Historical period", ["1y", "2y", "5y", "max"], index=2)
    else:
        st.caption("Yahoo Finance fetching is disabled because public-display permission has not been configured.")

session_frames = None
source_label = "Synthetic public demo"
if source == "Upload my authorized OHLCV CSV" and uploaded is not None:
    try:
        session_frames = build_session_frames(pd.read_csv(uploaded))
        source_label = "Session-only authorized CSV upload"
    except Exception as exc:
        st.sidebar.error(f"Upload not accepted: {exc}")
elif source == "Yahoo Finance (licensed public display)" and yahoo_authorized:
    try:
        session_frames = fetch_yahoo_cached(period)
        source_label = "Yahoo Finance · licensed mode"
    except Exception as exc:
        st.sidebar.error(f"Yahoo data refresh failed: {exc}")

# Session-uploaded/Yahoo frames override only the live market and trading input tables.
# Precomputed ML/econometric result tables remain the clearly-labelled synthetic demo baseline.
OVERRIDABLE = {"daily_prices", "common_returns", "ohlcv", "dhanbank_signals", "cub_signals",
               "mahabank_signals", "southbank_signals", "karurvysya_signals", "ktkbank_signals"}
def load(name: str) -> pd.DataFrame:
    if session_frames is not None and name in OVERRIDABLE and name in session_frames:
        return session_frames[name].copy()
    return load_base(name)

def dated(name: str) -> pd.DataFrame:
    d = load(name)
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    return d.dropna(subset=["Date"]).set_index("Date").sort_index()

def download(frame: pd.DataFrame, name: str):
    st.download_button("Download results (CSV)", frame.to_csv(index=False).encode("utf-8"),
                       file_name=f"{name}.csv", mime="text/csv", key=f"download_{name}")

# Compact header and transparent data-source status.
head_left, head_right = st.columns([4, 1])
with head_left:
    st.title("BankAnalytics")
    st.caption("Group 6 · Financial Analytics Research Platform")
with head_right:
    st.metric("Selected bank", BANK_LABELS[bank] if 'bank' in locals() else "Choose in settings")
if source_label == "Synthetic public demo":
    st.info("PUBLIC DEMO MODE · Daily stock and index prices for all six banks and the Nifty proxy are synthetic demonstration data, not actual market quotations. The six-bank ML and portfolio modules are trained/calculated from these same synthetic series.")
else:
    st.warning(f"DATA SOURCE: {source_label}. Session inputs update stock performance, six-bank portfolio and risk calculations, CAPM/event analysis, six-bank Logistic Regression / Decision Tree / Random Forest training, and all six-bank trading input views. Some specialist precomputed econometric, Markov and GARCH outputs remain based on the synthetic demonstration sample.")

if page == "Exploratory data analysis":
    render_sixbank_eda(bank, load("ohlcv"), load("daily_prices"))

elif page in ["Machine learning & evaluation", "Logistic regression diagnostics",
            "Decision tree & explainable AI", "Ensemble & walk-forward validation",
            "Model Calibration & Monitoring"]:
    render_sixbank_ml(page, bank, load("ohlcv"), load("daily_prices"))

elif page in ["Portfolio optimization", "Goal programming", "Classroom portfolio simulation",
              "Risk & Monte Carlo", "Dynamic portfolio rebalancing", "Portfolio Risk Contribution"]:
    render_sixbank_portfolio(page, load("common_returns"), rf)

elif page == "Entropy & CHAID tree comparison":
    render_sixbank_entropy(bank, load("ohlcv"), load("daily_prices"))

elif page == "Distributed lag model":
    render_sixbank_lag(bank, load("daily_prices"))

elif page == "Investment decision engine":
    render_sixbank_decision(load("daily_prices"), rf)

elif page in ENHANCEMENT_PAGES:
    render_enhancement(page, bank, load, dated, rf)

elif page == "Financial overview":
    st.header("Six-bank financial comparison")
    d = load("as-is_summary")
    st.caption("Supplied annual fundamentals; monetary units and source provenance should be checked against the original filings/workbook.")
    pct_cols = [c for c in ["ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "Cost income", "Asset CAGR", "Deposit CAGR", "Advance CAGR", "FY26 return", "FY26 volatility"] if c in d]
    st.dataframe(d.style.format({c: "{:.2%}" for c in pct_cols}, na_rep="—"), hide_index=True, use_container_width=True)
    metric = st.selectbox("Compare ratio", ["ROA", "ROE", "GNPA", "NNPA", "NIM", "CRAR"])
    st.bar_chart(d.set_index("Bank")[metric] * 100, y_label="Percent")
    interpretation(f"{d.loc[d[metric].idxmax(),'Bank']} has the highest {metric} ({d[metric].max():.2%}); {d.loc[d[metric].idxmin(),'Bank']} has the lowest ({d[metric].min():.2%}). Lower NPA ratios generally indicate better asset quality; higher profitability ratios generally indicate stronger earnings. Compare definitions and reporting units.")
    st.subheader("ROA historical trend")
    trend = load("roa_trend").set_index("Fiscal year")
    st.line_chart(trend * 100, y_label="ROA (%)")
    interpretation(f"Latest supplied ROA is highest for {trend.iloc[-1].idxmax()} ({trend.iloc[-1].max():.2%}).")
    download(d, "financial_comparison")

elif page == "Stock performance":
    st.header("Historical stock performance")
    p = dated("daily_prices")
    if bank not in p.columns:
        st.warning("No selected-bank price series is available in this data source.")
    else:
        q = p[[bank]].copy()
        if len(q):
            st.caption("Synthetic price units in public demo mode; uploaded/licensed source values retain their original units.")
            st.line_chart(q, y_label="Price level")
            obs = q[bank].dropna()
            if len(obs):
                interpretation(f"The selected series spans {len(obs):,} observations. First-to-last percentage change is {(obs.iloc[-1] / obs.iloc[0] - 1):.1%}; this is a simple price change, not a dividend-adjusted total return.")
        common = dated("common_returns")
        cols = [c for c in BANK_CODES + ["NIFTY"] if c in common.columns]
        common = common[cols].dropna(how="all")
        if not common.empty:
            st.subheader("Growth of 100 — all six banks and Nifty")
            st.line_chart((1 + common.fillna(0)).cumprod() * 100)
            interpretation("Growth of 100 compounds observed returns. Missing observations are not interpolated; the synthetic public demo is not an exchange return history.")
        download(q.reset_index(), "stock_performance_series")

elif page == "Portfolio optimization":
    st.header("Interactive six-bank portfolio optimization")
    r = dated("common_returns")
    f = frontier(r, rf)
    w = st.slider("Dhanlaxmi weight (%)", 0, 100, 30)
    row = f.iloc[w]
    a, b, c = st.columns(3)
    a.metric("Annualized return", f"{row['Annual return']:.2%}")
    b.metric("Annualized volatility", f"{row.Volatility:.2%}")
    c.metric("Sharpe", f"{row.Sharpe:.3f}")
    st.write(f"City Union weight: {100-w}%")
    st.scatter_chart(f, x="Volatility", y="Annual return")
    interpretation(f"At the selected allocation, estimated return is {row['Annual return']:.2%}, volatility {row.Volatility:.2%}. These are in-sample synthetic-demo estimates unless an authorized session upload is selected.")
    best = pd.DataFrame([f.loc[f.Volatility.idxmin()], f.loc[f['Annual return'].idxmax()], f.loc[f.Sharpe.idxmax()]],
                        index=["Minimum variance", "Maximum return", "Maximum Sharpe"])
    st.dataframe(best.style.format("{:.4f}"), use_container_width=True)
    st.subheader("Correlation")
    st.dataframe(r[[c for c in ["DHANBANK", "CUB", "NIFTY"] if c in r]].corr().style.format("{:.3f}"))
    interpretation(f"Bank return correlation is {r.DHANBANK.corr(r.CUB):.3f}. Correlation is sample-dependent and does not remove market risk.")
    st.caption("Long-only 1% allocation grid; arithmetic annualization; common observed daily returns; in-sample.")
    download(best.reset_index(names="Portfolio case"), "optimal_portfolios")
    st.subheader("Provisional six-bank annual portfolio")
    st.dataframe(load("annual_portfolios"), use_container_width=True)
    st.caption("Separate annual-frequency supplied analysis; not a six-bank daily optimization.")

elif page == "Distributed lag model":
    st.header("Distributed lag model")
    d = load("lag_comparison").loc[lambda x: x.Bank.eq(bank)]
    if d.empty:
        st.info("The six-bank daily price and ML/portfolio analysis is available for this bank. The legacy distributed-lag coefficient study remains limited to the original Dhanlaxmi and City Union research sample.")
        st.stop()
    st.dataframe(d, hide_index=True, use_container_width=True)
    best = d.loc[d.AIC.idxmin()]
    a, b = st.columns(2)
    a.metric("Selected market lag", int(best["Market lags"]))
    b.metric("Conditional test RMSE", f"{best['Test RMSE']:.5f}")
    c = load("lag_coefficients").loc[lambda x: x.Bank.eq(bank)]
    st.dataframe(c, hide_index=True, use_container_width=True)
    st.bar_chart(c.set_index("Term").Coefficient)
    interpretation(f"Lag {int(best['Market lags'])} minimizes AIC; training R² {best.R2:.2%}, conditional test RMSE {best['Test RMSE']:.4f}. Coefficients describe associations, not causation. These saved outputs use the synthetic public-demo sample.")
    ext = load("lag_extension").loc[lambda x: x.Bank.eq(bank)]
    st.dataframe(ext, hide_index=True)
    st.latex(r"r_t=\alpha+\phi r_{t-1}+\sum_{j=0}^{q}\beta_j m_{t-j}+\epsilon_t")
    st.caption("70/30 chronological split, HAC standard errors, synthetic Nifty proxy. Contemporaneous market return is not an advance forecast.")
    download(c, "lag_coefficients")

elif page == "Algorithmic trading":
    st.header("Trading strategies & backtesting")
    d = load("strategy_comparison").loc[lambda x: x.Bank.eq(bank)]
    st.dataframe(d.style.format({k: "{:.2%}" for k in ["Cumulative return", "Annual mean", "Volatility", "Max drawdown"]}), hide_index=True, use_container_width=True)
    st.bar_chart(d.set_index("Strategy")["Cumulative return"] * 100, y_label="Cumulative return (%)")
    active = d[d.Strategy != "Buy hold"]
    if not active.empty:
        best = active.sort_values("Sharpe", ascending=False).iloc[0]
        interpretation(f"{best.Strategy} has the highest active-rule Sharpe in this sample ({best.Sharpe:.3f}); cumulative return {best['Cumulative return']:.1%}. This is an ex-post synthetic demonstration, not a trading recommendation.")
    s = st.selectbox("Strategy", ["MA26", "RSI", "MACD", "Volume", "Buy hold"])
    initial = st.number_input("Initial virtual capital (INR)", min_value=1000, value=100000, step=1000)
    q = dated(bank.lower() + "_signals").loc["2024-01-01":]
    if q.empty:
        st.warning("No observations are available for this strategy and bank.")
    else:
        e = equity_curve(q[s + " net"], initial)
        st.metric("Ending simulated capital", f"₹{e.iloc[-1]:,.0f}")
        st.line_chart(e, y_label="Virtual capital (INR)")
        interpretation(f"Simulated capital changes from ₹{initial:,.0f} to ₹{e.iloc[-1]:,.0f} after the stated simplified costs.")
        st.line_chart(q[["Close", "MA26"]], y_label="Price level")
        # Reconstruct the strategy's exposure state to mark signal transitions on the price chart.
        if s == "MA26":
            exposure = (q.Close > q.MA26).astype(float).shift(1).fillna(0)
        elif s == "MACD":
            exposure = (q.MACD > q["Signal line"]).astype(float).shift(1).fillna(0)
        elif s == "Volume":
            exposure = ((q.Close > q.MA26) & (q.Volume > q["Volume MA20"])).astype(float).shift(1).fillna(0)
        elif s == "RSI":
            state, states = 0.0, []
            for value in q.RSI14:
                if value < 30: state = 1.0
                elif value > 55: state = 0.0
                states.append(state)
            exposure = pd.Series(states, index=q.index).shift(1).fillna(0)
        else:
            exposure = pd.Series(1.0, index=q.index)
        changes = exposure.diff().fillna(exposure)
        price_points = q[["Close"]].copy().reset_index(names="Date")
        entries = price_points.loc[changes.to_numpy() > 0].copy()
        exits = price_points.loc[changes.to_numpy() < 0].copy()
        base_price = alt.Chart(price_points).mark_line(color="#62A9E8").encode(
            x="Date:T", y=alt.Y("Close:Q", title="Price"), tooltip=["Date:T", "Close:Q"])
        entry_marks = alt.Chart(entries).mark_point(shape="triangle-up", filled=True, color="#21A179", size=100).encode(
            x="Date:T", y="Close:Q", tooltip=["Date:T", "Close:Q"])
        exit_marks = alt.Chart(exits).mark_point(shape="triangle-down", filled=True, color="#E05A5A", size=100).encode(
            x="Date:T", y="Close:Q", tooltip=["Date:T", "Close:Q"])
        st.subheader("Entry and exit signal points")
        st.altair_chart((base_price + entry_marks + exit_marks).interactive(), use_container_width=True)
        st.caption("Green triangles mark a transition into a long signal; red triangles mark a transition to cash. These are signal-state markers on historical closes, not guaranteed execution prices.")
        interpretation(f"The selected {s} rule produced {len(entries)} entry signal(s) and {len(exits)} exit signal(s) in the displayed sample. Signal changes can occur in choppy markets and do not guarantee profitable trades.")
        interpretation("Price above the 26-session average indicates a positive trend filter; moving-average rules can produce whipsaws.")
        st.line_chart(q.RSI14, y_label="RSI")
        interpretation(f"Latest observed RSI is {q.RSI14.dropna().iloc[-1]:.1f}; conventional overbought/oversold levels do not guarantee reversal.")
    st.caption("Close-to-close educational proxy; 0.10% per position change; no live execution. Public demo inputs are synthetic.")
    download(d, "strategy_results")

elif page in ["Advanced Algorithmic Trading Lab", "Integrated trading lab"]:
    render_algo_lab(bank, load, rf)

elif page == "Economic events & limitations":
    st.header("Annual market comparison & limitations")
    d = load("year_comparison")
    long = d.melt("Date", var_name="Security", value_name="Return")
    long["Return"] *= 100
    st.altair_chart(alt.Chart(long).mark_bar().encode(x="Date:O", xOffset="Security:N", y="Return:Q", color="Security:N"), use_container_width=True)
    interpretation("Grouped annual returns are generated from synthetic daily demo prices in this public release. They do not represent actual exchange performance or causal event effects.")
    ev = load("event_windows")
    st.subheader("Illustrative event windows")
    st.dataframe(ev, hide_index=True, use_container_width=True)
    interpretation("The event-window calculations are run on synthetic observations aligned to the named calendar dates. They are a demonstration of event-study methodology, not evidence of actual bank responses to those events.")
    st.info("Actual raw NSE/Yahoo market prices are not redistributed in this public build. Obtain the necessary data rights before switching to real public price display.")
    st.markdown("""
    - Daily price, volume, return, signal and trading-model data in this public build are synthetic.
    - Six-bank annual fundamentals are supplied group research data; validate provenance, definitions and monetary units.
    - Six-bank daily market data supports the expanded ML, portfolio, risk and trading modules; selected legacy specialist econometric pages retain two-bank fitted outputs.
    - Synthetic event windows are instructional only and must not be interpreted as historical event results.
    - No live order routing, investment recommendations or guaranteed execution is provided.
    """)
    download(d, "annual_market_comparison")

elif page in COURSE_PAGES:
    render_course(page, bank, load, download)

elif page in PAGES:
    render_advanced(page, bank, load, dated, download, rf)

else:
    render(page, bank, load, dated, download, rf)

st.divider()
st.caption(f"Academic research demonstration · Data source: {source_label} · Historical simulation only · Not investment advice")
