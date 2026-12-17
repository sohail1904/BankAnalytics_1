"""Six-bank portfolio, risk and supervised-learning analytics.

All daily prices in the public release are synthetic demonstration data. Models
are trained independently for each bank using chronological train/validation/test
splits. Portfolio outputs are long-only historical research estimates.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)

BANK_CODES = ["DHANBANK", "CUB", "MAHABANK", "SOUTHBANK", "KARURVYSYA", "KTKBANK"]
BANK_LABELS = {
    "DHANBANK": "Dhanlaxmi Bank", "CUB": "City Union Bank",
    "MAHABANK": "Bank of Maharashtra", "SOUTHBANK": "South Indian Bank",
    "KARURVYSYA": "Karur Vysya Bank", "KTKBANK": "Karnataka Bank",
}
FEATURES = ["Return 1d", "Return 5d", "Return 20d", "Volatility 20d",
            "MA gap", "RSI 14", "MACD / price", "Volume ratio",
            "Market return 1d", "Market return 5d"]


def _feature_frame(ohlcv: pd.DataFrame, prices: pd.DataFrame, bank: str) -> pd.DataFrame:
    q = ohlcv.loc[ohlcv.Bank.eq(bank)].copy()
    q["Date"] = pd.to_datetime(q["Date"], errors="coerce")
    q = q.sort_values("Date").drop_duplicates("Date").set_index("Date")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        q[c] = pd.to_numeric(q[c], errors="coerce")
    close = q.Close
    ret = close.pct_change(fill_method=None)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    q["Return 1d"] = ret
    q["Return 5d"] = close.pct_change(5)
    q["Return 20d"] = close.pct_change(20)
    q["Volatility 20d"] = ret.rolling(20).std()
    q["MA gap"] = close / close.rolling(20).mean() - 1
    q["RSI 14"] = 100 - 100 / (1 + rs)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    q["MACD / price"] = (ema12 - ema26) / close
    q["Volume ratio"] = q.Volume / q.Volume.rolling(20).mean()
    m = prices.copy()
    m["Date"] = pd.to_datetime(m["Date"], errors="coerce")
    m = m.dropna(subset=["Date"]).set_index("Date").sort_index()
    if "NIFTY" not in m:
        raise ValueError("NIFTY benchmark series is required for six-bank model features.")
    market_ret = pd.to_numeric(m.NIFTY, errors="coerce").pct_change(fill_method=None)
    q["Market return 1d"] = market_ret.reindex(q.index)
    q["Market return 5d"] = pd.to_numeric(m.NIFTY, errors="coerce").pct_change(5).reindex(q.index)
    # Label is the NEXT session's return; no future value is included in predictors.
    q["Target"] = (ret.shift(-1) > 0).astype(float)
    q["Target date"] = pd.Series(q.index, index=q.index).shift(-1)
    q = q.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["Target", "Target date"])
    q["Target"] = q["Target"].astype(int)
    return q.reset_index(names="Date")


@st.cache_data(show_spinner="Training six-bank machine-learning models…")
def _train_all_models(ohlcv: pd.DataFrame, prices: pd.DataFrame):
    metrics, roc_rows, importance_rows, predictions = [], [], [], []
    for bank in BANK_CODES:
        d = _feature_frame(ohlcv, prices, bank)
        n = len(d)
        if n < 250:
            continue
        i_train = int(n * .60)
        i_val = int(n * .80)
        train = d.iloc[:i_train-1].copy()
        valid = d.iloc[i_train:i_val-1].copy()
        test = d.iloc[i_val:].copy()
        if min(len(train), len(valid), len(test)) < 30:
            continue
        Xtr, ytr = train[FEATURES], train.Target
        Xv, yv = valid[FEATURES], valid.Target
        Xt, yt = test[FEATURES], test.Target
        models = {
            "Logistic Regression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
            ),
            "Decision Tree": DecisionTreeClassifier(
                criterion="gini", max_depth=4, min_samples_leaf=20,
                class_weight="balanced", random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=250, max_depth=5, min_samples_leaf=15,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            ),
        }
        for model_name, model in models.items():
            model.fit(Xtr, ytr)
            pv = model.predict_proba(Xv)[:, 1]
            pt = model.predict_proba(Xt)[:, 1]
            if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
                continue
            fpr_v, tpr_v, thresholds = roc_curve(yv, pv)
            valid_j = np.where(np.isfinite(thresholds), tpr_v - fpr_v, -np.inf)
            cutoff = float(thresholds[int(np.argmax(valid_j))])
            pred = (pt >= cutoff).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
            auc = float(roc_auc_score(yt, pt))
            metrics.append({
                "Bank": bank, "Bank name": BANK_LABELS[bank], "Model": model_name,
                "Train observations": len(train), "Validation observations": len(valid),
                "Test observations": len(test), "Validation AUC": float(roc_auc_score(yv, pv)),
                "Test AUC": auc, "Accuracy": float(accuracy_score(yt, pred)),
                "Precision": float(precision_score(yt, pred, zero_division=0)),
                "Recall / sensitivity": float(recall_score(yt, pred, zero_division=0)),
                "Specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
                "F1": float(f1_score(yt, pred, zero_division=0)),
                "Threshold from validation": cutoff, "TN": int(tn), "FP": int(fp),
                "FN": int(fn), "TP": int(tp),
            })
            fpr, tpr, _ = roc_curve(yt, pt)
            roc_rows.extend({"Bank": bank, "Model": model_name, "FPR": float(x), "TPR": float(y)}
                            for x, y in zip(fpr, tpr))
            predictions.extend({
                "Bank": bank, "Model": model_name, "Date": date,
                "Actual": int(actual), "Probability": float(probability),
                "Predicted": int(predicted), "Threshold": cutoff,
            } for date, actual, probability, predicted in zip(test["Target date"], yt, pt, pred))
            if model_name == "Random Forest":
                importance = model.feature_importances_
                importance_rows.extend({"Bank": bank, "Feature": feature, "Importance": float(value)}
                                       for feature, value in zip(FEATURES, importance))
            elif model_name == "Decision Tree":
                importance = model.feature_importances_
                importance_rows.extend({"Bank": bank, "Feature": feature, "Importance": float(value)}
                                       for feature, value in zip(FEATURES, importance))
            elif model_name == "Logistic Regression":
                coef = model.named_steps["logisticregression"].coef_[0]
                importance_rows.extend({"Bank": bank, "Feature": feature, "Importance": float(abs(value))}
                                       for feature, value in zip(FEATURES, coef))
    return pd.DataFrame(metrics), pd.DataFrame(roc_rows), pd.DataFrame(importance_rows), pd.DataFrame(predictions)



def render_sixbank_eda(bank: str, ohlcv: pd.DataFrame, prices: pd.DataFrame):
    st.header("Six-bank exploratory data analysis")
    try:
        d = _feature_frame(ohlcv, prices, bank)
    except Exception as exc:
        st.error(f"Could not prepare the selected bank's feature data: {exc}")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Usable observations", f"{len(d):,}")
    c2.metric("Positive next-session share", f"{d.Target.mean():.1%}")
    c3.metric("Features", f"{len(FEATURES)}")
    st.subheader("Feature distribution")
    feature = st.selectbox("Select a feature", FEATURES, key="sixbank_eda_feature")
    chart_data = d[[feature]].dropna()
    hist = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=35), title=feature),
        y=alt.Y("count():Q", title="Observation count"),
        tooltip=[alt.Tooltip("count():Q", title="Count")]
    ).properties(height=300)
    st.altair_chart(hist, use_container_width=True)
    st.markdown(
        f"**Interpretation:** {feature} has mean {d[feature].mean():.4f}, median {d[feature].median():.4f} "
        f"and standard deviation {d[feature].std():.4f}. The distribution describes the scale and dispersion "
        "of the input; it does not establish that the feature predicts future returns."
    )
    st.subheader("Feature correlation matrix")
    corr = d[FEATURES + ["Target"]].corr()
    st.dataframe(corr.style.format("{:.2f}").background_gradient(cmap="RdBu_r", axis=None),
                 use_container_width=True)
    target_corr = corr["Target"].drop("Target")
    strongest = target_corr.abs().idxmax()
    st.markdown(
        f"**Interpretation:** {strongest} has the largest absolute sample correlation with the next-session "
        f"direction target ({target_corr[strongest]:.3f}). Correlation is descriptive, may be unstable and "
        "does not demonstrate causal or out-of-sample predictive power."
    )
    st.subheader("Sample coverage")
    st.write(f"Observation window: {pd.to_datetime(d.Date.min()).date()} to {pd.to_datetime(d.Date.max()).date()}.")
    st.caption("Features are calculated from historical observations available at each session close. The target is the following session's return direction. Public data is synthetic.")
    st.download_button("Download selected-bank feature dataset (CSV)", d.to_csv(index=False).encode(),
                       f"{bank.lower()}_feature_dataset.csv", "text/csv")


def render_sixbank_ml(page: str, bank: str, ohlcv: pd.DataFrame, prices: pd.DataFrame):
    heading = {
        "Logistic regression diagnostics": "Six-bank Logistic Regression diagnostics",
        "Decision tree & explainable AI": "Six-bank Decision Tree and Random Forest evaluation",
        "Ensemble & walk-forward validation": "Six-bank model comparison and held-out validation",
        "Entropy & CHAID tree comparison": "Six-bank classifier evaluation (Logistic / Decision Tree / Random Forest)",
        "Model Calibration & Monitoring": "Six-bank model evaluation and monitoring",
    }.get(page, "Six-bank machine learning & evaluation")
    st.header(heading)
    st.caption("Each bank is modelled independently. Target: next-session positive return. Chronological 60% train / 20% validation / 20% test split with a one-observation purge between partitions.")
    try:
        metrics, roc_data, importance, predictions = _train_all_models(ohlcv, prices)
    except Exception as exc:
        st.error(f"Could not train the six-bank models: {exc}")
        return
    if metrics.empty:
        st.warning("Insufficient observations to train and evaluate all six banks.")
        return
    # All-six comparison is the core course deliverable.
    st.subheader("Held-out model performance across all six banks")
    auc_table = metrics.pivot(index="Bank name", columns="Model", values="Test AUC").reset_index()
    st.dataframe(auc_table.style.format({c: "{:.3f}" for c in auc_table.columns if c != "Bank name"}),
                 hide_index=True, use_container_width=True)
    comparison = metrics[["Bank name", "Model", "Test AUC"]].copy()
    chart = alt.Chart(comparison).mark_bar().encode(
        x=alt.X("Bank name:N", sort=list(BANK_LABELS.values()), title="Bank"),
        xOffset="Model:N", y=alt.Y("Test AUC:Q", scale=alt.Scale(domain=[0, 1])),
        color="Model:N", tooltip=["Bank name", "Model", alt.Tooltip("Test AUC:Q", format=".3f")]
    ).properties(height=300)
    st.altair_chart(chart, use_container_width=True)
    best_global = metrics.loc[metrics["Test AUC"].idxmax()]
    st.markdown(
        f"**Interpretation:** {best_global['Model']} for {best_global['Bank name']} has the highest held-out AUC "
        f"({best_global['Test AUC']:.3f}) in this synthetic demonstration. AUC near 0.50 indicates weak ranking ability; "
        "a higher AUC does not by itself establish a profitable strategy."
    )
    st.subheader(f"Selected bank: {BANK_LABELS.get(bank, bank)}")
    selected = metrics.loc[metrics.Bank.eq(bank)].copy()
    if selected.empty:
        st.warning("No model results are available for this bank.")
        return
    st.dataframe(selected.drop(columns=["Bank", "Bank name"]), hide_index=True, use_container_width=True)
    preferred_model = {
        "Logistic regression diagnostics": "Logistic Regression",
        "Decision tree & explainable AI": "Decision Tree",
        "Ensemble & walk-forward validation": "Random Forest",
        "Model Calibration & Monitoring": "Random Forest",
    }.get(page)
    preferred_index = selected.Model.tolist().index(preferred_model) if preferred_model in selected.Model.tolist() else (2 if "Random Forest" in selected.Model.tolist() else 0)
    if page in ["Logistic regression diagnostics", "Decision tree & explainable AI"]:
        model_name = preferred_model
        st.info(f"This module is focused on {model_name}; the six-bank comparison above remains available for context.")
    else:
        model_name = st.selectbox("Model diagnostics", selected.Model.tolist(), index=preferred_index,
                                  key=f"sixbank_ml_model_{page}")
    if page == "Ensemble & walk-forward validation":
        st.subheader("Cross-model comparison for the selected bank")
        st.bar_chart(selected.set_index("Model")[["Validation AUC", "Test AUC", "Accuracy", "F1"]])
        st.caption("Validation AUC is used for model selection; final test AUC is reported only after selection.")
    elif page == "Model Calibration & Monitoring":
        st.subheader("Probability calibration and monitoring")
        st.caption("Calibration compares predicted probabilities with observed positive-return frequency on the held-out test sample.")
    roc = roc_data.loc[(roc_data.Bank.eq(bank)) & (roc_data.Model.eq(model_name))]
    if not roc.empty:
        st.subheader(f"ROC curve — {model_name}")
        diagonal = pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1], "Series": ["Random baseline", "Random baseline"]})
        curve = roc.assign(Series=model_name)
        plot_data = pd.concat([curve[["FPR", "TPR", "Series"]], diagonal], ignore_index=True)
        roc_chart = alt.Chart(plot_data).mark_line().encode(
            x=alt.X("FPR:Q", scale=alt.Scale(domain=[0, 1]), title="False positive rate"),
            y=alt.Y("TPR:Q", scale=alt.Scale(domain=[0, 1]), title="True positive rate"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=[model_name, "Random baseline"],
                                                        range=["#55A7E8", "#999999"])),
            tooltip=["Series", "FPR", "TPR"]
        ).properties(height=320)
        st.altair_chart(roc_chart, use_container_width=True)
        row = selected.loc[selected.Model.eq(model_name)].iloc[0]
        st.markdown(
            f"**Interpretation:** Test AUC is {row['Test AUC']:.3f}. The curve closer to the upper-left corner "
            "has stronger ability to rank positive-return sessions above non-positive sessions. The dashed diagonal "
            "represents random ranking; performance below it is no better than chance and may be directionally inverted."
        )
    if page == "Decision tree & explainable AI":
        st.subheader("Interpretable decision-tree structure")
        try:
            import matplotlib.pyplot as plt
            from sklearn.tree import plot_tree
            training_frame = _feature_frame(ohlcv, prices, bank)
            cutoff = int(len(training_frame) * .60)
            training = training_frame.iloc[:max(cutoff-1, 1)]
            explain_tree = DecisionTreeClassifier(
                criterion="gini", max_depth=3, min_samples_leaf=20,
                class_weight="balanced", random_state=42
            )
            explain_tree.fit(training[FEATURES], training["Target"])
            fig, ax = plt.subplots(figsize=(18, 8))
            plot_tree(explain_tree, feature_names=FEATURES,
                      class_names=["Non-positive", "Positive"],
                      filled=True, rounded=True, proportion=True,
                      impurity=True, ax=ax, fontsize=7)
            ax.set_title(f"{BANK_LABELS[bank]} — shallow explanatory tree (training sample)")
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            st.caption("This shallow tree is an explanatory view fitted on the chronological training partition; it is not the separately evaluated deeper model or a live decision rule.")
        except Exception as exc:
            st.warning(f"Tree diagram could not be rendered: {exc}")
    pred = predictions.loc[(predictions.Bank.eq(bank)) & (predictions.Model.eq(model_name))]
    if page == "Model Calibration & Monitoring" and not pred.empty:
        cal = pred.copy()
        cal["Probability bucket"] = pd.cut(cal["Probability"], bins=np.linspace(0, 1, 11), include_lowest=True, duplicates="drop")
        calibration = cal.groupby("Probability bucket", observed=False).agg(
            **{"Mean predicted probability": ("Probability", "mean"),
               "Observed positive rate": ("Actual", "mean"),
               "Observations": ("Actual", "size")}
        ).dropna().reset_index()
        if not calibration.empty:
            st.dataframe(calibration, hide_index=True, use_container_width=True)
            cal_long = calibration.melt("Probability bucket", var_name="Measure", value_name="Rate")
            st.altair_chart(alt.Chart(cal_long).mark_line(point=True).encode(
                x=alt.X("Probability bucket:N", title="Predicted-probability decile"),
                y=alt.Y("Rate:Q", scale=alt.Scale(domain=[0, 1])), color="Measure:N",
                tooltip=["Probability bucket", "Measure", "Rate"]
            ).properties(height=260), use_container_width=True)
        brier = float(np.mean((pred["Probability"] - pred["Actual"]) ** 2))
        st.metric("Brier score (lower is better)", f"{brier:.4f}")
        st.caption("Calibration uses the held-out test predictions for reporting only; no model or threshold is tuned on this sample.")
    if not pred.empty:
        row = selected.loc[selected.Model.eq(model_name)].iloc[0]
        cm = pd.DataFrame([[row.TN, row.FP], [row.FN, row.TP]],
                          index=["Actual non-positive", "Actual positive"],
                          columns=["Predicted non-positive", "Predicted positive"])
        st.subheader("Confusion matrix")
        st.dataframe(cm, use_container_width=True)
        st.markdown(
            f"**Interpretation:** The model correctly identifies {int(row.TP)} positive and {int(row.TN)} non-positive "
            f"test sessions. It produces {int(row.FP)} false positives and {int(row.FN)} false negatives. "
            f"Sensitivity is {row['Recall / sensitivity']:.1%}; specificity is {row.Specificity:.1%}."
        )
    imp = importance.loc[(importance.Bank.eq(bank))]
    if not imp.empty:
        imp = imp.loc[imp.Feature.isin(FEATURES)].sort_values("Importance", ascending=False)
        st.subheader("Model feature importance / coefficient magnitude")
        st.bar_chart(imp.set_index("Feature").Importance)
        st.markdown(
            "**Interpretation:** Larger values indicate stronger contribution under the selected model's importance "
            "definition. Random-forest/tree importance is split-based; logistic values are absolute standardized "
            "coefficient magnitudes. Neither measure proves causation."
        )
    st.caption("The model uses historical synthetic OHLCV and Nifty proxy inputs. Validation data selects the probability threshold; the final test sample is kept separate. No live prediction or investment recommendation is generated.")
    st.download_button("Download six-bank model metrics (CSV)", metrics.to_csv(index=False).encode(), "six_bank_ml_metrics.csv", "text/csv")
    st.download_button("Download selected-bank held-out predictions (CSV)", pred.to_csv(index=False).encode(), f"{bank.lower()}_ml_predictions.csv", "text/csv")


def _portfolio_stats(returns: pd.DataFrame, weights: np.ndarray, rf: float):
    port = returns.to_numpy() @ weights
    equity = np.cumprod(1 + port)
    vol = float(np.std(port, ddof=1) * np.sqrt(252))
    ann_return = float(np.mean(port) * 252)
    sharpe = (ann_return - rf) / vol if vol > 0 else np.nan
    drawdown = equity / np.maximum.accumulate(equity) - 1
    q05 = float(np.quantile(port, .05))
    cvar = float(-port[port <= q05].mean()) if np.any(port <= q05) else np.nan
    return {
        "Daily return": port, "Annualized arithmetic return": ann_return,
        "Annualized volatility": vol, "Sharpe": sharpe,
        "Maximum drawdown": float(np.min(drawdown)),
        "Historical daily VaR 95%": -q05, "Historical daily CVaR 95%": cvar,
    }


def _solve_weights(mu: np.ndarray, cov: np.ndarray, rf: float, objective: str):
    n = len(mu)
    x0 = np.repeat(1 / n, n)
    if objective == "Minimum variance":
        fun = lambda w: float(w @ cov @ w)
    elif objective == "Maximum Sharpe":
        fun = lambda w: -((w @ mu - rf) / np.sqrt(max(w @ cov @ w, 1e-12)))
    else:
        fun = lambda w: -float(w @ mu)
    result = minimize(fun, x0, method="SLSQP", bounds=[(0, 1)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
                      options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(result.x if result.success else x0, 0, 1)
    return w / w.sum()


def _rebalancing_demo(returns: pd.DataFrame, frequency: str):
    n = len(returns.columns)
    weights = np.repeat(1 / n, n)
    out = []
    previous_period = None
    for i in range(len(returns)):
        date = returns.index[i]
        period = {"Monthly": date.to_period("M"), "Quarterly": date.to_period("Q"),
                  "Annual": date.year}[frequency]
        if i >= 126 and period != previous_period:
            hist = returns.iloc[i-126:i]
            vol = hist.std().replace(0, np.nan).fillna(hist.std().median())
            inv = 1 / vol.clip(lower=1e-6)
            weights = (inv / inv.sum()).to_numpy()
        daily = float(returns.iloc[i].to_numpy() @ weights)
        out.append({"Date": date, "Portfolio return": daily,
                    **{f"{c} weight": float(w) for c, w in zip(returns.columns, weights)}})
        previous_period = period
    return pd.DataFrame(out)


def render_sixbank_portfolio(page: str, returns_frame: pd.DataFrame, rf: float):
    st.header("Six-bank portfolio optimization & risk")
    st.caption("Six-bank long-only research portfolio using common observed daily returns. Public demo inputs are synthetic, not actual NSE quotations.")
    r = returns_frame.copy()
    r["Date"] = pd.to_datetime(r["Date"], errors="coerce")
    r = r.dropna(subset=["Date"]).set_index("Date").sort_index()
    available = [c for c in BANK_CODES if c in r.columns]
    if len(available) != 6:
        st.error(f"Six-bank portfolio requires all six daily return series. Available: {', '.join(available)}.")
        return
    x = r[available].apply(pd.to_numeric, errors="coerce").dropna()
    if len(x) < 150:
        st.error("At least 150 common daily return observations are required.")
        return
    mu = x.mean().to_numpy() * 252
    cov = x.cov().to_numpy() * 252
    equal = np.repeat(1/6, 6)
    min_var = _solve_weights(mu, cov, rf, "Minimum variance")
    max_sharpe = _solve_weights(mu, cov, rf, "Maximum Sharpe")
    max_return = _solve_weights(mu, cov, rf, "Maximum return")
    profiles = {
        "Equal weight": equal, "Minimum variance": min_var,
        "Maximum Sharpe": max_sharpe, "Maximum return": max_return,
    }
    if page == "Goal programming":
        st.subheader("Set portfolio goals")
        g1, g2, g3 = st.columns(3)
        target_return = g1.number_input("Target annual return (%)", min_value=-20.0, max_value=100.0,
                                        value=15.0, step=1.0, key="gp_target_return") / 100
        max_risk = g2.number_input("Maximum annual volatility (%)", min_value=1.0, max_value=100.0,
                                   value=25.0, step=1.0, key="gp_max_risk") / 100
        min_weight_pct = g3.number_input("Minimum allocation per bank (%)", min_value=0.0, max_value=15.0,
                                         value=0.0, step=1.0, key="gp_min_weight")
        max_weight_pct = st.slider("Maximum allocation per bank (%)", min_value=20, max_value=100,
                                    value=40, step=5, key="gp_max_weight")
        min_w, max_w = min_weight_pct / 100, max_weight_pct / 100
        if min_w * len(available) > 1 or max_w * len(available) < 1 or min_w > max_w:
            st.error("Allocation limits are infeasible. Adjust the minimum or maximum allocation.")
            return
        def goal_objective(weights_vec):
            achieved_return = float(np.dot(mu, weights_vec))
            achieved_vol = float(np.sqrt(max(weights_vec @ cov @ weights_vec, 0)))
            return ((max(target_return - achieved_return, 0) / 0.10) ** 2
                    + (max(achieved_vol - max_risk, 0) / 0.10) ** 2
                    + 0.002 * (achieved_vol / 0.30) ** 2)
        result = minimize(goal_objective, equal, method="SLSQP",
                          bounds=[(min_w, max_w)] * len(available),
                          constraints=[{"type": "eq", "fun": lambda v: np.sum(v) - 1}],
                          options={"maxiter": 2000, "ftol": 1e-10})
        if not result.success or result.x is None or not np.all(np.isfinite(result.x)):
            st.error(f"Goal optimization failed: {result.message}. Try relaxing the constraints.")
            return
        w = np.clip(np.asarray(result.x, dtype=float), min_w, max_w)
        w = w / w.sum()
        profile = "Goal-programmed portfolio"
    else:
        profile = st.selectbox("Portfolio construction method", list(profiles), index=2, key="sixbank_portfolio_profile")
        w = profiles[profile]
    stats = _portfolio_stats(x, w, rf)
    weights = pd.DataFrame({"Bank": [BANK_LABELS[c] for c in available], "Ticker code": available,
                            "Portfolio weight": w, "Annualized standalone volatility": x.std().to_numpy()*np.sqrt(252)})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annualized return", f"{stats['Annualized arithmetic return']:.2%}")
    c2.metric("Annualized volatility", f"{stats['Annualized volatility']:.2%}")
    c3.metric("Sharpe ratio", f"{stats['Sharpe']:.3f}")
    c4.metric("Maximum drawdown", f"{stats['Maximum drawdown']:.2%}")
    st.subheader("Portfolio weights — all six banks")
    st.bar_chart(weights.set_index("Bank")["Portfolio weight"] * 100, y_label="Allocation (%)")
    st.markdown(
        f"**Interpretation:** The {profile.lower()} portfolio allocates capital across all six banks, with weights "
        f"constrained to 0–100% and summing to 100%. The highest allocation is {weights.loc[weights['Portfolio weight'].idxmax(),'Bank']} "
        f"at {weights['Portfolio weight'].max():.1%}. Estimates are based on the full historical sample and are in-sample."
    )
    st.dataframe(weights.style.format({"Portfolio weight": "{:.2%}", "Annualized standalone volatility": "{:.2%}"}),
                 hide_index=True, use_container_width=True)
    if page in ["Portfolio optimization", "Classroom portfolio simulation"]:
        st.subheader("Six-bank efficient opportunity set")
        rng = np.random.default_rng(20261217)
        sims = rng.dirichlet(np.ones(6), size=4000)
        sim_ret = sims @ mu
        sim_vol = np.sqrt(np.einsum("ij,jk,ik->i", sims, cov, sims))
        frontier = pd.DataFrame({"Annualized return": sim_ret, "Annualized volatility": sim_vol,
                                 "Sharpe": (sim_ret-rf)/np.maximum(sim_vol, 1e-12)})
        chart = alt.Chart(frontier).mark_circle(size=16, opacity=.28).encode(
            x=alt.X("Annualized volatility:Q", title="Annualized volatility"),
            y=alt.Y("Annualized return:Q", title="Annualized arithmetic return"),
            color=alt.Color("Sharpe:Q", scale=alt.Scale(scheme="viridis")),
            tooltip=["Annualized return", "Annualized volatility", "Sharpe"]
        ).properties(height=350)
        st.altair_chart(chart, use_container_width=True)
        st.markdown(
            "**Interpretation:** Each dot is a random long-only allocation across six banks. The cloud illustrates "
            "the return–risk trade-off; it is a sampled opportunity set, not a mathematically exact frontier or forecast."
        )
        corr = x.corr()
        st.subheader("Six-bank return correlation")
        st.dataframe(corr.style.format("{:.2f}").background_gradient(cmap="RdBu_r", axis=None), use_container_width=True)
        st.markdown(
            "**Interpretation:** Positive correlations mean banks tended to move in the same direction during this sample. "
            "Lower correlations can improve diversification, but relationships may rise during market stress."
        )
    if page in ["Risk & Monte Carlo", "Portfolio Risk Contribution", "Portfolio optimization", "Goal programming"]:
        st.subheader("Portfolio risk contribution")
        cov_daily = x.cov().to_numpy()
        port_vol_daily = float(np.sqrt(max(w @ cov_daily @ w, 0)))
        marginal = (cov_daily @ w) / port_vol_daily if port_vol_daily > 0 else np.zeros(6)
        component = w * marginal
        contribution = component / port_vol_daily if port_vol_daily > 0 else np.zeros(6)
        risk = pd.DataFrame({"Bank": [BANK_LABELS[c] for c in available], "Weight": w,
                             "Component volatility contribution": component*np.sqrt(252),
                             "Share of portfolio risk": contribution})
        st.bar_chart(risk.set_index("Bank")["Share of portfolio risk"]*100, y_label="Share of total portfolio volatility (%)")
        st.markdown(
            f"**Interpretation:** {risk.loc[risk['Share of portfolio risk'].idxmax(),'Bank']} contributes the largest "
            f"share of portfolio volatility ({risk['Share of portfolio risk'].max():.1%}). Component contributions "
            "sum to total portfolio volatility under the covariance-based method."
        )
        st.dataframe(risk.style.format({"Weight": "{:.2%}", "Component volatility contribution": "{:.2%}",
                                        "Share of portfolio risk": "{:.1%}"}), hide_index=True)
    if page in ["Risk & Monte Carlo", "Portfolio Risk Contribution"]:
        st.subheader("Downside risk measures")
        a, b, c = st.columns(3)
        a.metric("Historical daily VaR (95%)", f"{stats['Historical daily VaR 95%']:.2%}")
        b.metric("Historical daily CVaR (95%)", f"{stats['Historical daily CVaR 95%']:.2%}")
        c.metric("Historical maximum drawdown", f"{stats['Maximum drawdown']:.2%}")
        st.markdown(
            "**Interpretation:** Daily VaR is the 5th-percentile loss estimate; CVaR is the average loss on days at or "
            "beyond that tail threshold. Neither is a maximum possible loss, and both depend on the historical sample."
        )
        st.subheader("10,000-path empirical Monte Carlo simulation")
        capital = st.number_input("Initial portfolio value (₹)", min_value=10000, max_value=1000000000,
                                  value=1000000, step=50000, key="sixbank_mc_capital")
        horizon = st.slider("Simulation horizon (trading sessions)", 21, 252, 252, 21, key="sixbank_mc_horizon")
        port = stats["Daily return"]
        rng = np.random.default_rng(42)
        paths = capital * np.cumprod(1 + rng.choice(port, size=(10000, horizon), replace=True), axis=1)
        q = pd.DataFrame({"5th percentile": np.quantile(paths, .05, axis=0),
                          "Median": np.median(paths, axis=0),
                          "95th percentile": np.quantile(paths, .95, axis=0)},
                         index=np.arange(1, horizon+1))
        st.line_chart(q, y_label="Simulated portfolio value (₹)")
        terminal = paths[:, -1]
        st.markdown(
            f"**Interpretation:** After {horizon} sessions, the simulated median ending value is ₹{np.median(terminal):,.0f}; "
            f"the 5th–95th percentile range is ₹{np.quantile(terminal,.05):,.0f} to ₹{np.quantile(terminal,.95):,.0f}. "
            "Paths resample historical portfolio returns independently; serial dependence and regime shifts are not modelled."
        )
        st.subheader("Bank-specific stress scenarios")
        stress = []
        for shock in [-.10, -.20, -.30]:
            stress.append({"Scenario": f"All six banks fall {shock:.0%}", "Portfolio impact": shock})
        for code, weight in zip(available, w):
            shock_vector = np.zeros(6); shock_vector[available.index(code)] = -.20
            stress.append({"Scenario": f"{BANK_LABELS[code]} falls 20%; others unchanged",
                           "Portfolio impact": float(w @ shock_vector)})
        stress_df = pd.DataFrame(stress)
        st.dataframe(stress_df.style.format({"Portfolio impact": "{:.2%}"}), hide_index=True)
        st.markdown(
            "**Interpretation:** A single-bank shock is scaled by that bank's portfolio weight. These are deterministic "
            "sensitivity scenarios, not forecasts or probabilities."
        )
    if page == "Dynamic portfolio rebalancing":
        st.subheader("Dynamic six-bank rebalancing")
        freq = st.selectbox("Rebalance frequency", ["Monthly", "Quarterly", "Annual"], key="sixbank_rebalance_freq")
        curve = _rebalancing_demo(x, freq)
        curve["Equity index"] = (1 + curve["Portfolio return"]).cumprod() * 100
        st.line_chart(curve.set_index("Date")["Equity index"], y_label="Growth of 100")
        st.markdown(
            f"**Interpretation:** The {freq.lower()} strategy updates weights using inverse trailing 126-session "
            "volatility, then applies those weights to the next observed return. This is a simple risk-weighted "
            "rebalancing rule, not a guaranteed optimum."
        )
        final_weights = pd.DataFrame({"Bank": [BANK_LABELS[c] for c in available],
                                      "Latest weight": [curve[f"{c} weight"].iloc[-1] for c in available]})
        st.dataframe(final_weights.style.format({"Latest weight": "{:.2%}"}), hide_index=True)
        st.download_button("Download rebalancing history (CSV)", curve.to_csv(index=False).encode(),
                           "six_bank_rebalancing.csv", "text/csv")
    if page == "Goal programming":
        achieved_return = stats["Annualized arithmetic return"]
        achieved_vol = stats["Annualized volatility"]
        st.subheader("Goal achievement")
        g1, g2, g3 = st.columns(3)
        g1.metric("Return target", f"{target_return:.1%}", f"{achieved_return-target_return:+.1%} vs target")
        g2.metric("Risk ceiling", f"{max_risk:.1%}", f"{max_risk-achieved_vol:+.1%} headroom")
        g3.metric("Goal objective score", f"{goal_objective(w):.4f}")
        achieved = achieved_return >= target_return and achieved_vol <= max_risk
        if achieved:
            st.success("Both portfolio goals are achieved under the historical estimates.")
        else:
            unmet = []
            if achieved_return < target_return:
                unmet.append(f"return target short by {target_return-achieved_return:.2%}")
            if achieved_vol > max_risk:
                unmet.append(f"volatility exceeds the ceiling by {achieved_vol-max_risk:.2%}")
            st.warning("The optimizer found the closest feasible allocation, but " + " and ".join(unmet) + ".")
        st.markdown(
            "**Interpretation:** The optimizer minimizes shortfalls against the requested annual return and volatility "
            "goals, subject to long-only, fully invested weights and the selected per-bank allocation limits. "
            "If the targets cannot both be met, the page reports the closest feasible allocation instead of claiming success."
        )
    st.download_button("Download selected six-bank portfolio weights (CSV)", weights.to_csv(index=False).encode(),
                       "six_bank_portfolio_weights.csv", "text/csv")


def render_sixbank_entropy(bank: str, ohlcv: pd.DataFrame, prices: pd.DataFrame):
    """Live six-bank entropy/Gini tree and chi-square screening from selected bank data."""
    from sklearn.tree import export_text
    from scipy.stats import chi2_contingency
    st.header("Six-bank entropy and CHAID-style comparison")
    st.caption("Models are refitted for the selected bank from the same chronological synthetic/authorized OHLCV sample used by the six-bank ML workspace.")
    try:
        d = _feature_frame(ohlcv, prices, bank)
    except Exception as exc:
        st.error(f"Could not prepare features for {BANK_LABELS.get(bank, bank)}: {exc}")
        return
    if len(d) < 100 or d.Target.nunique() < 2:
        st.warning("Insufficient observations or target variation for a reliable tree comparison.")
        return
    cut = int(len(d) * .8)
    train, test = d.iloc[:cut], d.iloc[cut:]
    if len(test) < 20 or train.Target.nunique() < 2:
        st.warning("The selected bank does not have enough chronological observations for a train/test comparison.")
        return
    Xtr, Xte = train[FEATURES], test[FEATURES]
    ytr, yte = train.Target, test.Target
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.ensemble import RandomForestClassifier
    rows = []
    fitted = {}
    for criterion in ["gini", "entropy"]:
        model = DecisionTreeClassifier(criterion=criterion, max_depth=3, min_samples_leaf=15,
                                       class_weight="balanced", random_state=42)
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(yte, prob) if yte.nunique() > 1 else np.nan
        rows.append({"Model": f"Decision Tree ({criterion.title()})",
                     "Test accuracy": accuracy_score(yte, model.predict(Xte)),
                     "Test AUC": auc, "Depth": model.get_depth(), "Leaves": model.get_n_leaves()})
        fitted[criterion] = model
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=15,
                                class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)
    rp = rf.predict_proba(Xte)[:, 1]
    rows.append({"Model":"Random Forest (Gini)", "Test accuracy":accuracy_score(yte,rf.predict(Xte)),
                 "Test AUC":roc_auc_score(yte,rp) if yte.nunique()>1 else np.nan,
                 "Depth":max(t.get_depth() for t in rf.estimators_), "Leaves":sum(t.get_n_leaves() for t in rf.estimators_)})
    st.subheader("Held-out model comparison")
    comp = pd.DataFrame(rows)
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.bar_chart(comp.set_index("Model")[["Test accuracy", "Test AUC"]])
    ent = fitted["entropy"]
    st.subheader("Entropy decision tree")
    st.latex(r"H(Y)=-\\sum_i p_i\\log_2(p_i),\\quad IG=H(parent)-\\sum_k\\frac{n_k}{n}H(child_k)")
    st.write(f"Entropy tree depth: {ent.get_depth()} · leaves: {ent.get_n_leaves()}")
    st.code(export_text(ent, feature_names=FEATURES), language="text")
    importance = pd.DataFrame({"Feature":FEATURES,"Importance":ent.feature_importances_}).sort_values("Importance",ascending=False)
    st.bar_chart(importance.set_index("Feature"))
    st.subheader("Candidate chi-square tests (CHAID-style screening)")
    chi_rows=[]
    for feature in FEATURES:
        vals = train[feature]
        try:
            bins = pd.qcut(vals, q=min(4, vals.nunique()), duplicates="drop")
            tab = pd.crosstab(bins, ytr)
            if tab.shape[0] > 1 and tab.shape[1] > 1:
                stat, pv, dof, _ = chi2_contingency(tab)
                chi_rows.append({"Feature":feature,"Chi-square":float(stat),"df":int(dof),
                                 "p-value":float(pv),"Bins":int(tab.shape[0])})
        except Exception:
            continue
    tests = pd.DataFrame(chi_rows)
    if tests.empty:
        st.info("No feature produced a valid multi-bin contingency table for chi-square testing.")
    else:
        tests = tests.sort_values("p-value")
        st.dataframe(tests, hide_index=True)
        top = tests.iloc[0]
        st.caption(f"Smallest unadjusted p-value: {top.Feature} ({top['p-value']:.4g}). This is exploratory screening, not a full commercial CHAID implementation; serial dependence and multiple testing limit inference.")
    st.caption("Chronological 80/20 split. No random shuffling. Test metrics are descriptive and may be weak; they do not imply trading profitability.")


def render_sixbank_lag(bank: str, prices: pd.DataFrame):
    """Selected-bank distributed lag regression against the Nifty proxy."""
    st.header("Six-bank distributed lag model")
    st.caption("Selected-bank daily returns explained by own lagged returns and current/prior Nifty proxy returns. Public demo inputs are synthetic.")
    p = prices.copy()
    p["Date"] = pd.to_datetime(p["Date"], errors="coerce")
    p = p.dropna(subset=["Date"]).set_index("Date").sort_index()
    if bank not in p or "NIFTY" not in p:
        st.warning("Selected bank and NIFTY series are both required.")
        return
    ret = p[[bank, "NIFTY"]].apply(pd.to_numeric, errors="coerce").pct_change(fill_method=None)
    q = pd.DataFrame({"Bank return":ret[bank], "Nifty return":ret["NIFTY"]})
    maxlag = st.slider("Maximum Nifty lag", 0, 5, 3)
    for lag in range(maxlag + 1):
        q[f"Nifty lag {lag}"] = q["Nifty return"].shift(lag)
    q["Bank lag 1"] = q["Bank return"].shift(1)
    q = q.replace([np.inf,-np.inf],np.nan).dropna()
    if len(q) < 100:
        st.warning("Insufficient complete observations for the selected lag specification.")
        return
    features = ["Bank lag 1"] + [f"Nifty lag {i}" for i in range(maxlag+1)]
    split = int(len(q)*.7)
    train, test = q.iloc[:split], q.iloc[split:]
    Xtr = np.column_stack([np.ones(len(train)), train[features].to_numpy()])
    Xte = np.column_stack([np.ones(len(test)), test[features].to_numpy()])
    beta = np.linalg.lstsq(Xtr, train["Bank return"].to_numpy(), rcond=None)[0]
    fitted = Xtr @ beta
    pred = Xte @ beta
    ytr, yte = train["Bank return"].to_numpy(), test["Bank return"].to_numpy()
    sse = float(np.sum((ytr-fitted)**2)); sst=float(np.sum((ytr-ytr.mean())**2))
    r2 = 1-sse/sst if sst else np.nan
    rmse = float(np.sqrt(np.mean((yte-pred)**2)))
    coef = pd.DataFrame({"Term":["Intercept"]+features,"Coefficient":beta})
    c1,c2,c3=st.columns(3)
    c1.metric("Training R²",f"{r2:.3f}")
    c2.metric("Test RMSE",f"{rmse:.5f}")
    c3.metric("Observations",f"{len(q):,}")
    st.subheader("Estimated coefficients")
    st.dataframe(coef,hide_index=True)
    st.bar_chart(coef.set_index("Term").Coefficient)
    st.latex(r"r_{i,t}=\\alpha+\\phi r_{i,t-1}+\\sum_{j=0}^{q}\\beta_j r_{m,t-j}+\\epsilon_t")
    st.subheader("Held-out actual vs fitted")
    view=pd.DataFrame({"Actual":test["Bank return"],"Predicted":pred},index=test.index)
    st.line_chart(view)
    st.caption("70/30 chronological split. OLS coefficients are associations, not causal effects. The contemporaneous Nifty term is not an advance forecast; no HAC standard errors are reported in this interactive fallback.")


def render_sixbank_decision(prices: pd.DataFrame, risk_free_rate: float):
    """Six-bank descriptive investment decision support and long-only minimum-variance portfolio."""
    st.header("Six-bank investment decision support")
    st.caption("Descriptive historical comparison and illustrative long-only portfolio optimization; not personalized advice.")
    p=prices.copy()
    p["Date"]=pd.to_datetime(p["Date"],errors="coerce")
    p=p.dropna(subset=["Date"]).set_index("Date").sort_index()
    codes=[c for c in BANK_CODES if c in p.columns]
    returns=p[codes].apply(pd.to_numeric,errors="coerce").pct_change(fill_method=None).dropna(how="all")
    if len(codes)<2 or len(returns)<60:
        st.warning("At least two bank series and 60 return observations are required.")
        return
    ann_mean=returns.mean()*252
    ann_vol=returns.std()*np.sqrt(252)
    sharpe=(ann_mean-risk_free_rate)/ann_vol.replace(0,np.nan)
    wealth=(1+returns.fillna(0)).cumprod()
    drawdown=wealth/wealth.cummax()-1
    summary=pd.DataFrame({"Bank":[BANK_LABELS[c] for c in codes],"Code":codes,
                          "Annualized return":[ann_mean[c] for c in codes],
                          "Annualized volatility":[ann_vol[c] for c in codes],
                          "Sharpe":[sharpe[c] for c in codes],
                          "Maximum drawdown":[drawdown[c].min() for c in codes]})
    st.subheader("Historical bank scorecard")
    st.dataframe(summary.style.format({"Annualized return":"{:.2%}","Annualized volatility":"{:.2%}","Sharpe":"{:.3f}","Maximum drawdown":"{:.2%}"}),hide_index=True,use_container_width=True)
    st.bar_chart(summary.set_index("Bank")[["Annualized return","Annualized volatility"]])
    st.subheader("Illustrative portfolio")
    cov=returns[codes].cov().to_numpy()*252
    n=len(codes)
    result=minimize(lambda w: float(w@cov@w),np.ones(n)/n,bounds=[(0,1)]*n,
                    constraints=[{"type":"eq","fun":lambda w:np.sum(w)-1}],
                    method="SLSQP",options={"maxiter":1000,"ftol":1e-12})
    weights=result.x if result.success else np.ones(n)/n
    weights=np.maximum(weights,0);weights=weights/weights.sum()
    alloc=pd.DataFrame({"Bank":[BANK_LABELS[c] for c in codes],"Weight":weights})
    port_ret=float(weights@ann_mean[codes].to_numpy())
    port_vol=float(np.sqrt(max(weights@cov@weights,0)))
    a,b,c=st.columns(3)
    a.metric("Estimated annual return",f"{port_ret:.2%}")
    b.metric("Annualized volatility",f"{port_vol:.2%}")
    c.metric("Sharpe",f"{(port_ret-risk_free_rate)/port_vol:.3f}" if port_vol else "—")
    st.bar_chart(alloc.set_index("Bank").Weight)
    st.dataframe(alloc.style.format({"Weight":"{:.2%}"}),hide_index=True)
    st.caption("Minimum-variance weights are long-only and fully invested, estimated from the selected historical sample. Expected returns use arithmetic annualization. Results are sensitive to sample period and synthetic input assumptions.")
