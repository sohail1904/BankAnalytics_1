"""Additional executive, data-quality, market-risk, model-monitoring and reporting pages.

The public release uses synthetic demonstration market data for daily market calculations.
It does not publish actual exchange/vendor price history or claim live market coverage.
"""
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import linregress
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from extra_pages import interpretation
from sixbank_pages import _train_all_models

BANK_LABELS = {
    "DHANBANK": "Dhanlaxmi Bank", "CUB": "City Union Bank",
    "MAHABANK": "Bank of Maharashtra", "SOUTHBANK": "South Indian Bank",
    "KARURVYSYA": "Karur Vysya Bank", "KTKBANK": "Karnataka Bank",
}
ENHANCEMENT_PAGES = [
    "Executive Investment Dashboard",
    "Data Quality & Reliability",
    "CAPM & Market Attribution",
    "Model Calibration & Monitoring",
    "Portfolio Risk Contribution",
    "Advanced Event Study",
    "Research Report Generator",
]


def _returns(dated):
    d = dated("common_returns").copy()
    cols = [c for c in ["DHANBANK", "CUB", "MAHABANK", "SOUTHBANK", "KARURVYSYA", "KTKBANK", "NIFTY"] if c in d.columns]
    return d[cols].dropna(subset=[c for c in ["DHANBANK", "CUB", "MAHABANK", "SOUTHBANK", "KARURVYSYA", "KTKBANK", "NIFTY"] if c in cols])


def _bank_market_returns(load, bank):
    prices = load("daily_prices").copy()
    prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce")
    prices = prices.sort_values("Date").set_index("Date")
    returns = prices[[bank, "NIFTY"]].apply(pd.to_numeric, errors="coerce").pct_change(fill_method=None)
    return returns.dropna()


def _capm_stats(r, bank):
    q = r[[bank, "NIFTY"]].dropna()
    if len(q) < 30 or q.NIFTY.var() == 0:
        return None
    fit = linregress(q.NIFTY.to_numpy(), q[bank].to_numpy())
    return {
        "Observations": len(q),
        "Daily alpha": fit.intercept,
        "Annualized alpha": fit.intercept * 252,
        "Beta": fit.slope,
        "R-squared": fit.rvalue ** 2,
        "p-value (beta)": fit.pvalue,
        "Beta standard error": fit.stderr,
    }


def _event_study(returns, event_date, bank):
    """Market-model event study; offset zero is first available return date on/after event."""
    q = returns[[bank, "NIFTY"]].dropna().sort_index()
    target = pd.Timestamp(event_date)
    pos = int(q.index.searchsorted(target))
    if pos >= len(q) or pos < 121:
        return None
    # Do not silently map an event across a prolonged missing-data gap.
    if (q.index[pos] - target).days > 5:
        return None
    est = q.iloc[pos - 120:pos - 20]
    if len(est) < 60 or est.NIFTY.nunique() < 2:
        return None
    fit = linregress(est.NIFTY.to_numpy(), est[bank].to_numpy())
    lo, hi = max(0, pos - 10), min(len(q), pos + 11)
    window = q.iloc[lo:hi].copy()
    window["Offset"] = np.arange(lo - pos, hi - pos)
    window["Abnormal return"] = window[bank] - (fit.intercept + fit.slope * window.NIFTY)
    window["Cumulative abnormal return"] = window["Abnormal return"].cumsum()
    window["Event session"] = q.index[pos]
    window["Estimation beta"] = fit.slope
    return window.reset_index(names="Date")


def _build_pdf(bank, rf, fundamentals, scores, predictions, metrics, strategies, capm, data_quality):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

    out = BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Subtle", parent=styles["Normal"], textColor=colors.HexColor("#555555"), fontSize=8.5, leading=12))
    styles.add(ParagraphStyle(name="CenteredTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#17365D")))
    story = [Paragraph("BankAnalytics | Group 6", styles["CenteredTitle"]),
             Paragraph(f"Historical Financial Analytics Research Report — {BANK_LABELS[bank]}", styles["Heading2"]),
             Paragraph("Prepared from supplied annual fundamentals and synthetic daily demonstration data. This is an academic software demonstration, not live market research or investment advice.", styles["Subtle"]), Spacer(1, 8)]

    frow = fundamentals.loc[fundamentals.Bank.eq(BANK_LABELS[bank])]
    srow = scores.loc[scores.Bank.eq(BANK_LABELS[bank])]
    if not frow.empty:
        f = frow.iloc[0]
        rows = [["Indicator", "Supplied value"], ["ROA", f"{f.ROA:.2%}"], ["ROE", f"{f.ROE:.2%}"],
                ["NIM", f"{f.NIM:.2%}"], ["GNPA", f"{f.GNPA:.2%}"], ["NNPA", f"{f.NNPA:.2%}"],
                ["CRAR", f"{f.CRAR:.2%}"], ["Cost-to-income", f"{f['Cost income']:.2%}"]]
        story += [Paragraph("1. Fundamental snapshot", styles["Heading2"]), _pdf_table(rows), Spacer(1, 7)]
    if not srow.empty:
        story += [Paragraph(f"Relative financial strength score: {srow.iloc[0]['Score']:.1f}/100. This is a relative score based on supplied annual fundamentals, not a regulatory rating or default probability.", styles["Normal"]), Spacer(1, 7)]

    story.append(Paragraph("2. CAPM and market attribution", styles["Heading2"]))
    if capm:
        rows = [["Measure", "Estimate"], ["Observations", str(capm["Observations"])], ["Beta", f"{capm['Beta']:.3f}"],
                ["R-squared", f"{capm['R-squared']:.3f}"], ["Annualized alpha (arithmetic)", f"{capm['Annualized alpha']:.2%}"],
                ["Beta p-value", f"{capm['p-value (beta)']:.4g}"]]
        story += [_pdf_table(rows), Paragraph("CAPM is estimated by regressing daily bank returns on daily Nifty 50 returns. Alpha is the regression intercept; beta measures historical market sensitivity. These estimates are sample-dependent and do not establish causation.", styles["Subtle"]), Spacer(1, 7)]
    else:
        story.append(Paragraph("Insufficient common daily observations for CAPM estimation.", styles["Normal"]))

    story.append(Paragraph("3. Machine-learning evaluation", styles["Heading2"]))
    if not metrics.empty:
        m = metrics[["Model", "Validation AUC", "AUC", "Accuracy", "Sensitivity", "Specificity", "F1"]].copy()
        rows = [list(m.columns)] + [[str(x) if isinstance(x, str) else (f"{x:.3f}" if pd.notna(x) else "—") for x in row] for row in m.to_numpy()]
        story += [_pdf_table(rows), Paragraph("Predictions target next-session positive returns. AUC near 0.50 indicates weak discrimination. Test results are held-out historical observations and should not be treated as guaranteed future performance.", styles["Subtle"]), Spacer(1, 7)]
    else:
        story.append(Paragraph("No classifier evaluation rows were found for this bank.", styles["Normal"]))

    story.append(Paragraph("4. Trading strategy comparison", styles["Heading2"]))
    if not strategies.empty:
        d = strategies[["Strategy", "Days", "Cumulative return", "Volatility", "Sharpe", "Max drawdown"]]
        rows = [list(d.columns)] + [[str(x) if isinstance(x, str) else (str(int(x)) if c == "Days" else f"{x:.2%}" if c in ["Cumulative return", "Volatility", "Max drawdown"] else f"{x:.3f}") for c, x in zip(d.columns, row)] for row in d.to_numpy()]
        story += [_pdf_table(rows), Paragraph("Backtests use synthetic demonstration OHLCV and documented execution proxies/cost assumptions. Results are not actual market performance or evidence of future profitability.", styles["Subtle"]), Spacer(1, 7)]

    story.append(Paragraph("5. Data quality and limitations", styles["Heading2"]))
    story += [_pdf_table([["Check", "Result"]] + [[str(k), str(v)] for k, v in data_quality.items()]), Spacer(1, 5)]
    caveats = [
        "Daily portfolio, risk, machine-learning and trading demonstrations cover six synthetic bank series plus a synthetic Nifty proxy.",
        "Synthetic public demo data is generated for software testing; it does not reproduce actual exchange missingness or trading sessions.",
        "Synthetic closes do not represent corporate actions, dividends, liquidity, slippage or market impact in actual trading.",
        "Annual monetary units and data provenance require confirmation. The dataset is not live and is not independently verified.",
        f"Risk-free rate selected in the dashboard: {rf:.2%} per annum. It is an assumption, not a current quoted rate.",
    ]
    story += [Paragraph("Key limitations", styles["Heading3"])] + [Paragraph("• " + x, styles["Subtle"]) for x in caveats]
    story += [Spacer(1, 8), Paragraph("Methodology note: all outputs are descriptive or historical model estimates. They are intended for academic demonstration and further validation, not personalized investment decisions.", styles["Subtle"])]

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(17*mm, 9*mm, "BankAnalytics | Group 6 — Academic research only")
        canvas.drawRightString(A4[0]-17*mm, 9*mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()


def _pdf_table(rows):
    from reportlab.lib import colors
    from reportlab.platypus import Table, TableStyle
    t = Table(rows, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#D5DCE5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FA")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def render_enhancement(page, bank, load, dated, rf):
    st.caption("Integrated research enhancements | synthetic public market-data demo | no live execution")
    r = _returns(dated)
    label = BANK_LABELS[bank]

    if page == "Executive Investment Dashboard":
        st.header("Executive investment dashboard")
        fundamentals = load("as-is_summary")
        scores = load("bank_scores").sort_values("Score", ascending=False)
        frow = fundamentals.loc[fundamentals.Bank.eq(label)].iloc[0]
        ret = r[bank]
        growth = (1 + ret).cumprod() * 100
        vol = ret.std() * np.sqrt(252)
        dd = growth / growth.cummax() - 1
        score = scores.loc[scores.Bank.eq(label), "Score"].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Relative fundamentals score", f"{score:.1f}/100")
        c2.metric("ROA", f"{frow.ROA:.2%}")
        c3.metric("Daily observations", f"{len(ret):,}")
        c4.metric("Annualized daily volatility", f"{vol:.2%}")
        st.subheader("Six-bank relative financial score")
        st.bar_chart(scores.set_index("Bank")["Score"], y_label="Relative score / 100")
        leader = scores.iloc[0]
        interpretation(f"{leader.Bank} leads the supplied six-bank relative score at {leader.Score:.1f}/100. {label} scores {score:.1f}/100. This is a weighted/relative fundamental comparison, not a credit rating, solvency probability or buy/sell signal.")
        st.subheader("Daily market performance — all six banks")
        market_returns = load("common_returns").copy()
        bank_cols = [c for c in BANK_LABELS if c in market_returns.columns]
        growth_all = (1 + market_returns[bank_cols].fillna(0)).cumprod() * 100
        growth_all.columns = [BANK_LABELS[c] for c in bank_cols]
        st.line_chart(growth_all, y_label="Growth of ₹100 (common observed sessions)")
        interpretation(f"Over {len(r)} common observed return sessions, {label} compounded to a growth index of {growth.iloc[-1]:.1f} from 100; its observed maximum drawdown was {dd.min():.1%}. These are synthetic close-to-close demonstration returns and do not represent actual exchange performance.")
        st.subheader("Selected bank snapshot")
        st.dataframe(fundamentals.loc[fundamentals.Bank.eq(label)].T.rename(columns={fundamentals.loc[fundamentals.Bank.eq(label)].index[0]: "Supplied value"}), use_container_width=True)
        st.subheader("Research coverage at a glance")
        st.write("Six banks: annual fundamentals, synthetic daily OHLCV, portfolio and risk calculations, machine-learning evaluation and algorithmic-trading simulations.")
        st.info("Public deployment uses synthetic daily prices for all six banks. Upload authorized six-bank OHLCV data to recalculate the session's live market and trading views.")

    elif page == "Data Quality & Reliability":
        st.header("Data quality and reliability centre")
        prices = load("daily_prices").copy()
        prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce")
        prices = prices.sort_values("Date")
        date_count = prices.Date.nunique()
        rows = []
        for col in ["DHANBANK", "CUB", "MAHABANK", "SOUTHBANK", "KARURVYSYA", "KTKBANK", "NIFTY"]:
            if col not in prices:
                continue
            series = pd.to_numeric(prices[col], errors="coerce")
            observed = series.notna().sum()
            daily_ret = series.pct_change(fill_method=None)
            rows.append({
                "Series": col,
                "Rows in date file": len(prices),
                "Observed values": int(observed),
                "Missing values": int(series.isna().sum()),
                "Completeness": observed / len(prices) if len(prices) else np.nan,
                "Zero/negative prices": int((series.dropna() <= 0).sum()),
                "Daily moves above ±15% (review)": int((daily_ret.abs() > .15).sum()),
                "First observed date": prices.loc[series.notna(), "Date"].min().date() if observed else "—",
                "Last observed date": prices.loc[series.notna(), "Date"].max().date() if observed else "—",
            })
        q = pd.DataFrame(rows)
        c1, c2, c3 = st.columns(3)
        c1.metric("Price-file rows", f"{len(prices):,}")
        c2.metric("Unique dates", f"{date_count:,}")
        c3.metric("Duplicate dates", f"{int(prices.Date.duplicated().sum()):,}")
        st.subheader("Daily series completeness")
        st.dataframe(q.style.format({"Completeness": "{:.2%}"}), hide_index=True, use_container_width=True)
        st.bar_chart(q.set_index("Series")["Completeness"] * 100, y_label="Non-missing observations (%)")
        worst = q.sort_values("Completeness").iloc[0]
        interpretation(f"{worst.Series} has the lowest completeness at {worst.Completeness:.2%}; it contains {int(worst['Missing values'])} missing observations. Large daily moves are flagged for review only and are not automatically treated as errors or corrected.")
        st.subheader("Annual fundamentals completeness")
        annual = load("as-is_summary")
        completeness = pd.DataFrame({"Bank": annual.Bank, "Non-missing fields": annual.notna().sum(axis=1), "Total fields": len(annual.columns), "Completeness": annual.notna().mean(axis=1)})
        st.dataframe(completeness.style.format({"Completeness": "{:.1%}"}), hide_index=True)
        interpretation("Completeness measures whether a value is present, not whether its source, accounting definition, unit or accuracy has been independently verified.")
        st.markdown("**Known limitations**\n- Public daily price and index series are synthetic demonstration data, not actual exchange observations.\n- No real-time market feed or order execution is enabled.\n- Six bank series and Nifty are aligned on common dates for daily portfolio and supervised-learning models.\n- Annual financial figures are supplied project inputs; units and provenance still require confirmation.\n- Actual public display of vendor/exchange prices requires appropriate written data rights.")
        st.download_button("Download data quality checks (CSV)", q.to_csv(index=False).encode(), "bankanalytics_data_quality.csv", "text/csv")

    elif page == "CAPM & Market Attribution":
        st.header("CAPM and market risk attribution")
        market_returns = _bank_market_returns(load, bank)
        stats = _capm_stats(market_returns, bank)
        if stats is None:
            st.warning("Not enough paired daily observations to estimate CAPM.")
            return
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Market beta", f"{stats['Beta']:.3f}")
        c2.metric("R-squared", f"{stats['R-squared']:.3f}")
        c3.metric("Annualized alpha", f"{stats['Annualized alpha']:.2%}")
        c4.metric("Beta p-value", f"{stats['p-value (beta)']:.4g}")
        st.caption("Regression: bank daily return = alpha + beta × Nifty 50 daily return + residual. Alpha is annualized arithmetically by multiplying the daily intercept by 252.")
        st.subheader("Bank return versus market return")
        st.scatter_chart(market_returns, x="NIFTY", y=bank, x_label="Nifty 50 daily return", y_label=f"{label} daily return")
        interpretation(f"Estimated beta is {stats['Beta']:.3f}: historically, a 1 percentage-point Nifty return was associated with approximately {stats['Beta']:.3f} percentage points of {label} return on average in this sample. R-squared is {stats['R-squared']:.3f}; beta p-value is {stats['p-value (beta)']:.4g}. Association is not causation and estimates are sample-dependent.")
        rolling = market_returns[bank].rolling(60).cov(market_returns.NIFTY) / market_returns.NIFTY.rolling(60).var()
        st.subheader("60-session rolling beta")
        st.line_chart(rolling.rename("Rolling beta"), y_label="Beta")
        valid = rolling.dropna()
        interpretation(f"The 60-session beta ranges from {valid.min():.3f} to {valid.max():.3f}; changes indicate that estimated market sensitivity has not been constant across the sample. A 60-session estimate is noisier than a full-sample estimate.")
        st.dataframe(pd.DataFrame([stats]).style.format({"Daily alpha": "{:.5f}", "Annualized alpha": "{:.2%}", "Beta": "{:.3f}", "R-squared": "{:.3f}", "p-value (beta)": "{:.4g}", "Beta standard error": "{:.4f}"}), hide_index=True)
        st.latex(r"R_{i,t}=\alpha_i+\beta_i R_{m,t}+\epsilon_{i,t}")

    elif page == "Model Calibration & Monitoring":
        st.header("Model reliability, calibration and monitoring")
        preds = load("ml_predictions")
        preds = preds.loc[preds.Bank.eq(bank)].copy()
        if preds.empty:
            st.warning("No held-out probability predictions are available for this bank.")
            return
        models = sorted(preds.Model.unique().tolist())
        model = st.selectbox("Classifier", models, key="calibration_model")
        q = preds.loc[preds.Model.eq(model)].copy()
        y = q.Actual.astype(int).to_numpy()
        p = q.Probability.astype(float).clip(1e-6, 1 - 1e-6).to_numpy()
        brier = brier_score_loss(y, p)
        ll = log_loss(y, p, labels=[0, 1])
        auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
        bins = pd.cut(p, bins=np.linspace(0, 1, 9), include_lowest=True, duplicates="drop")
        cal = pd.DataFrame({"Probability": p, "Actual": y, "Bin": bins}).groupby("Bin", observed=True).agg(
            Count=("Actual", "size"), Mean_predicted_probability=("Probability", "mean"), Observed_positive_rate=("Actual", "mean")
        ).reset_index()
        cal["Absolute calibration gap"] = (cal.Mean_predicted_probability - cal.Observed_positive_rate).abs()
        ece = np.average(cal["Absolute calibration gap"], weights=cal.Count) if len(cal) else np.nan
        a, b, c, d = st.columns(4)
        a.metric("Held-out AUC", f"{auc:.3f}")
        b.metric("Brier score", f"{brier:.3f}")
        c.metric("Log loss", f"{ll:.3f}")
        d.metric("Expected calibration error", f"{ece:.3f}")
        st.subheader("Predicted probability versus observed frequency")
        cal["Probability bin"] = cal["Bin"].astype(str)
        plot = cal.set_index("Probability bin")[["Mean_predicted_probability", "Observed_positive_rate"]]
        st.line_chart(plot, y_label="Probability / observed frequency")
        interpretation(f"For {model}, the held-out Brier score is {brier:.3f} (lower is better), log loss {ll:.3f}, and weighted absolute calibration gap {ece:.3f}. Points/bins near the 45-degree relationship are better calibrated. Calibration is estimated from the held-out prediction sample and may be noisy.")
        st.dataframe(cal, hide_index=True, use_container_width=True)
        st.subheader("Chronological walk-forward AUC")
        wf = load("walk_forward")
        wf = wf.loc[(wf.Bank.eq(bank)) & (wf.Model.eq(model))].copy()
        if not wf.empty:
            wf["Test start"] = pd.to_datetime(wf["Test start"])
            st.line_chart(wf.set_index("Test start")["AUC"], y_label="Walk-forward AUC")
            interpretation(f"Across {len(wf)} chronological test blocks, AUC ranges from {wf.AUC.min():.3f} to {wf.AUC.max():.3f}. Variation across blocks is a warning that model performance can change over time; these blocks are a stability check, not independent guarantees.")
            st.dataframe(wf, hide_index=True)
        else:
            st.info("No walk-forward blocks were found for this classifier.")
        st.caption("The target is next-session positive return. AUC measures ranking/discrimination; calibration measures whether predicted probabilities match observed frequencies. Neither guarantees profitable trading.")
        st.download_button("Download calibration bins (CSV)", cal.to_csv(index=False).encode(), f"{bank.lower()}_{model.lower().replace(' ', '_')}_calibration.csv", "text/csv")

    elif page == "Portfolio Risk Contribution":
        st.header("Portfolio risk contribution and diversification")
        weight = st.slider("Dhanlaxmi allocation (%)", 0, 100, 30, key="risk_contribution_weight") / 100
        w = np.array([weight, 1 - weight], dtype=float)
        cols = ["DHANBANK", "CUB"]
        x = r[cols].dropna()
        cov = x.cov().to_numpy() * 252
        vols = np.sqrt(np.diag(cov))
        port_vol = float(np.sqrt(max(w @ cov @ w, 0)))
        marginal = (cov @ w) / port_vol if port_vol > 0 else np.zeros(2)
        component = w * marginal
        contribution_pct = component / port_vol if port_vol > 0 else np.zeros(2)
        annual_ret = float((x @ w).mean() * 252)
        sharpe = (annual_ret - rf) / port_vol if port_vol > 0 else np.nan
        weighted_standalone = float(w @ vols)
        div_ratio = weighted_standalone / port_vol if port_vol > 0 else np.nan
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Annualized portfolio volatility", f"{port_vol:.2%}")
        c2.metric("Annualized arithmetic return", f"{annual_ret:.2%}")
        c3.metric("Sharpe ratio", f"{sharpe:.3f}" if np.isfinite(sharpe) else "—")
        c4.metric("Diversification ratio", f"{div_ratio:.3f}" if np.isfinite(div_ratio) else "—")
        risk = pd.DataFrame({"Bank": [BANK_LABELS[c] for c in cols], "Weight": w, "Standalone annual volatility": vols,
                             "Component risk contribution": component, "Share of portfolio risk": contribution_pct})
        st.subheader("Who contributes portfolio risk?")
        st.bar_chart(risk.set_index("Bank")["Share of portfolio risk"] * 100, y_label="Share of total portfolio volatility (%)")
        interpretation(f"At the selected weights, {risk.loc[risk['Share of portfolio risk'].idxmax(), 'Bank']} contributes the larger share of modeled portfolio volatility ({risk['Share of portfolio risk'].max():.1%}). Component contributions sum to portfolio volatility under the covariance-based calculation. The allocation is historical and in-sample.")
        st.dataframe(risk.style.format({"Weight": "{:.1%}", "Standalone annual volatility": "{:.2%}", "Component risk contribution": "{:.2%}", "Share of portfolio risk": "{:.1%}"}), hide_index=True)
        st.subheader("Rolling 60-session correlation")
        corr = x.DHANBANK.rolling(60).corr(x.CUB)
        st.line_chart(corr.rename("Rolling correlation"), y_label="Correlation")
        valid = corr.dropna()
        interpretation(f"Rolling 60-session correlation ranges from {valid.min():.3f} to {valid.max():.3f}. Lower or changing correlation can improve diversification at times, but correlations can rise during market stress.")
        st.caption("Daily sample covers only Dhanlaxmi Bank and City Union Bank on common observed sessions. Covariance is annualized by 252; weights are long-only and held constant. No six-bank daily portfolio is implied.")
        st.download_button("Download risk contributions (CSV)", risk.to_csv(index=False).encode(), "portfolio_risk_contribution.csv", "text/csv")

    elif page == "Advanced Event Study":
        st.header("Market-model event study")
        event_source = load("event_windows")[["Event", "Date"]].drop_duplicates().copy()
        event_source["Date"] = pd.to_datetime(event_source.Date)
        event_name = st.selectbox("Historical event", event_source.Event.tolist(), key="event_study_name")
        event_date = event_source.loc[event_source.Event.eq(event_name), "Date"].iloc[0]
        event_returns = _bank_market_returns(load, bank)
        result = _event_study(event_returns, event_date, bank)
        if result is None:
            st.warning("Not enough pre-event estimation observations for the selected event.")
            return
        event_session = pd.Timestamp(result["Event session"].iloc[0])
        st.caption(f"Event date in source: {event_date.date()} | offset 0 mapped to first available paired return session: {event_session.date()} | estimation window: 120 to 21 sessions before event.")
        st.subheader("Abnormal return around the event")
        ar = result.set_index("Offset")["Abnormal return"]
        st.bar_chart(ar * 100, y_label="Abnormal return (%)")
        car = result.set_index("Offset")["Cumulative abnormal return"]
        interpretation(f"For {label}, the market-model abnormal return is the observed daily return minus the return predicted by a pre-event regression on Nifty 50. The plotted path covers {result.Offset.min()} to +{result.Offset.max()} observed sessions. It is descriptive and does not isolate the event from other news.")
        st.subheader("Cumulative abnormal return")
        st.line_chart((car * 100).rename("CAR"), y_label="Cumulative abnormal return (%)")
        def car_range(lo, hi):
            z = result.loc[result.Offset.between(lo, hi), "Abnormal return"]
            return z.sum() if len(z) else np.nan
        summary = pd.DataFrame([{"Event": event_name, "Bank": label, "Mapped event session": event_session.date(),
                                 "Estimation beta": result["Estimation beta"].iloc[0], "CAR (-1,+1)": car_range(-1, 1),
                                 "CAR (-5,+5)": car_range(-5, 5), "CAR (0,+5)": car_range(0, 5)}])
        interpretation(f"CAR(-1,+1) is {summary['CAR (-1,+1)'].iloc[0]:.2%}; CAR(-5,+5) is {summary['CAR (-5,+5)'].iloc[0]:.2%}. These sums depend on the selected event window and market-model estimation period; they are not causal estimates.")
        st.dataframe(summary.style.format({"Estimation beta": "{:.3f}", "CAR (-1,+1)": "{:.2%}", "CAR (-5,+5)": "{:.2%}", "CAR (0,+5)": "{:.2%}"}), hide_index=True)
        st.caption("Method: OLS market model estimated over 100 paired sessions from event −120 through −21; event window −10 through +10. Offset zero is first available paired return session on/after the stated date. Event study is descriptive, not causal.")
        st.download_button("Download event-study window (CSV)", result.to_csv(index=False).encode(), f"{bank.lower()}_event_study.csv", "text/csv")

    elif page == "Research Report Generator":
        st.header("Automated research report generator")
        fundamentals = load("as-is_summary")
        scores = load("bank_scores")
        all_ml, _, _, all_predictions = _train_all_models(load("ohlcv"), load("daily_prices"))
        ml = all_ml.loc[all_ml.Bank.eq(bank)].rename(columns={
            "Test AUC": "AUC", "Recall / sensitivity": "Sensitivity"
        }).copy()
        strat = load("strategy_comparison").loc[lambda d: d.Bank.eq(bank)].copy()
        capm = _capm_stats(_bank_market_returns(load, bank), bank)
        prices = load("daily_prices")
        data_quality = {
            "Price file date rows": len(prices),
            "Daily price series": "Six banks plus Nifty 50 proxy",
            "Missing observations across bank prices": int(prices[[c for c in BANK_LABELS if c in prices]].isna().sum().sum()),
            "Daily model coverage": "Six synthetic demonstration banks",
            "Price adjustment": "Synthetic demo prices; not actual exchange observations",
        }
        st.write("Generate a PDF containing the selected bank's supplied annual fundamental snapshot, synthetic-demo CAPM estimates, six-bank held-out classifier results, strategy comparison and data limitations.")
        pdf = _build_pdf(bank, rf, fundamentals, scores, all_predictions.loc[lambda d: d.Bank.eq(bank)], ml, strat, capm, data_quality)
        st.download_button("Download project research report (PDF)", pdf, f"BankAnalytics_{bank}_Research_Report.pdf", "application/pdf", type="primary")
        st.success("The report is generated from the current project CSV files. Daily market-derived results are synthetic demonstration outputs; no external/live prices are added.")
        st.info("The PDF is a selected-bank research snapshot. The full project report and course methodology remain separate documents.")

