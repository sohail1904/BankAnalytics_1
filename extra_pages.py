import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from upgrade_models import goal

def interpretation(text):
    st.markdown('**Interpretation:** '+text)
def plot(d,x,y,color=None,kind='line',**kwargs):
    chart=alt.Chart(d).mark_line() if kind=='line' else alt.Chart(d).mark_bar()
    enc={'x':x,'y':y};
    if color:enc['color']=color
    st.altair_chart(chart.encode(**enc,tooltip=list(d.columns)).interactive(),use_container_width=True)
def render(page,bank,load,dated,download,rf):
    def selected(name, **filters):
        d=load(name); d=d.loc[d.Bank.eq(bank)].copy()
        for col,value in filters.items(): d=d.loc[d[col].eq(value)].copy()
        return d
    if page=='Exploratory data analysis':
        st.header('Exploratory data analysis');f=load('ml_features');f=f[f.Bank==bank];d=load('eda');d=d[d.Bank==bank];st.dataframe(d,hide_index=True);col=st.selectbox('Feature',d.Feature.tolist());x=f[col];st.altair_chart(alt.Chart(f).mark_bar().encode(x=alt.X(col,bin=alt.Bin(maxbins=35)),y='count()'),use_container_width=True);interpretation(f'{col} has median {x.median():.4f} and standard deviation {x.std():.4f}; the distribution indicates the dispersion of inputs, not a causal relationship.');corr=f.select_dtypes('number').corr(); heat=corr.rename_axis('Feature').reset_index().melt('Feature',var_name='Other',value_name='Correlation');st.altair_chart(alt.Chart(heat).mark_rect().encode(x='Feature:N',y='Other:N',color=alt.Color('Correlation:Q',scale=alt.Scale(domain=[-1,1],scheme='redblue')),tooltip=['Feature','Other','Correlation']),use_container_width=True);v=corr.target.drop('target');k=v.abs().idxmax();interpretation(f'{k} has the largest absolute univariate correlation with the next-day direction ({v[k]:.3f}). This is descriptive and not proof of forecastability.');st.write(f'Positive target share: {f.target.mean():.1%}. No missing-value interpolation; features reset at gaps.');download(d,'eda')
    elif page=='Machine learning & evaluation':
        st.header('Supervised machine learning: next-day direction');st.caption('Target: positive next-session close-to-close return (1), otherwise 0.');d=load('ml_metrics');d=d[d.Bank==bank];best=d.loc[d['Validation AUC'].idxmax()];st.dataframe(d,hide_index=True);st.bar_chart(d.set_index('Model')[['Validation AUC','AUC','Accuracy','F1']]);interpretation(f'{best.Model} was selected by validation AUC ({best["Validation AUC"]:.3f}); its held-out AUC is {best.AUC:.3f}. AUC near 0.50 means little discrimination; accuracy must be compared with the majority-class baseline. No test-based model selection.');st.dataframe(selected('ml_tuning'),hide_index=True);model=st.selectbox('Model diagnostics',d.Model.tolist());a=d[d.Model==model].iloc[0];st.latex(r'P(Y=1\mid X)=\frac{1}{1+e^{-(\beta_0+\beta^T X)}}') if model=='Logistic' else st.write('Decision tree recursively splits features; random forest averages many bootstrapped trees with random feature subsets.');st.write('Confusion matrix — held-out test');cm=pd.DataFrame([[a.TN,a.FP],[a.FN,a.TP]],index=['Actual 0','Actual 1'],columns=['Predicted 0','Predicted 1']);st.dataframe(cm.astype(int));interpretation(f'{int(a.TP)} positive days and {int(a.TN)} non-positive days correctly identified; {int(a.FP)} false positives could trigger losing trades and {int(a.FN)} false negatives could miss gains. Sensitivity {a.Sensitivity:.1%}, specificity {a.Specificity:.1%}, precision {a.Precision:.1%}, F1 {a.F1:.3f}.');r=selected('ml_roc');ch=alt.Chart(r).mark_line().encode(x='FPR:Q',y='TPR:Q',color='Model:N');base=alt.Chart(pd.DataFrame({'FPR':[0,1],'TPR':[0,1]})).mark_line(strokeDash=[5,5],color='gray').encode(x='FPR:Q',y='TPR:Q');st.altair_chart(ch+base,use_container_width=True);interpretation(f'{model} test AUC is {a.AUC:.3f}; {"above" if a.AUC>.5 else "at or below"} the random baseline. Higher AUC is better, but not necessarily profitable after costs.');th=selected('ml_thresholds',Model=model).sort_values('Threshold');plot(th[['Threshold','Youden']],'Threshold:Q','Youden:Q');interpretation(f'Validation-only maximum Youden J = {a["Validation Youden"]:.3f}, selecting cutoff {a.Cutoff:.3f}; this balances sensitivity and specificity without using the final test set.');g=selected('ml_gain',Model=model);plot(g[['Fraction','Gain']],'Fraction:Q','Gain:Q');q=g.iloc[(g.Fraction-.2).abs().argmin()];interpretation(f'Top {q.Fraction:.1%} of scored test days captures {q.Gain:.1%} of positive days; random ranking would capture roughly the same fraction as selected. Ties are ordered deterministically.');plot(g[['Fraction','Lift']],'Fraction:Q','Lift:Q');interpretation(f'At the top {q.Fraction:.1%}, lift is {q.Lift:.2f}× random; values below one indicate weaker ranking than random.');imp=selected('ml_importance',Model=model).sort_values('Importance',ascending=False);st.bar_chart(imp.set_index('Feature').Importance);interpretation(f'{imp.iloc[0].Feature} has the largest test permutation importance ({imp.iloc[0].Importance:.4f} AUC change). Negative values indicate that shuffling can improve test performance; importance is not causality.');
        if model=='Decision tree':st.code(selected('ml_rules').Rules.iloc[0],language='text');st.caption('Leaves show class votes; features are computed from completed sessions only.')
        st.info(f'Training positive-class share: {a["Train positive rate"]:.1%}. No artificial resampling of chronological observations; synthetic temporal rows could distort market regimes. Chronological cross-validation with gap=1; training scaling inside pipeline.');download(d,'ml_evaluation')
    elif page=='Goal programming':
        st.header('Preemptive and non-preemptive goal programming');r=dated('common_returns');target=st.slider('Target annual return (%)',0,45,15)/100;risk=st.slider('Maximum annual volatility (%)',10,55,35)/100;mode=st.radio('Priority',['Risk first','Return first','Weighted']);weight=st.slider('Return deviation weight',0.,1.,.5);a,f=goal(r,target,risk,mode,weight);st.dataframe(pd.DataFrame([a]),hide_index=True);st.latex(r'\min\;w_r\max(R^*-R_p,0)+w_\sigma\max(\sigma_p-\sigma^*,0)');st.caption('Weighted mode uses percentage-point deviations; preemptive mode minimizes the first deviation before the second. 0.1% allocation grid, long-only; volatility is nonlinear.');st.line_chart(f.set_index('Dhanlaxmi')[['Return shortfall','Risk excess']]*100);interpretation(f'For {mode.lower()}, the selected allocation is {a.Dhanlaxmi:.1%} Dhanlaxmi and {a["City Union"]:.1%} City Union; return shortfall {a["Return shortfall"]:.2%}, risk excess {a["Risk excess"]:.2%}. Zero means the target is met. Historical estimates are not guarantees.');download(pd.DataFrame([a]),'goal_solution')
    elif page=='Markov chain':
        st.header('Market regimes and Markov transitions')
        st.caption('Bear: daily return below -1%; bull: above +1%; otherwise sideways. Adjacent observations only.')
        t = selected('markov')
        latest = selected('markov_latest')
        # The legacy precomputed table covers only the original two-bank sample.
        # Derive the same empirical transition matrix from the selected bank's daily prices for all six banks.
        if t.empty or latest.empty:
            prices = load('daily_prices').copy()
            if bank not in prices.columns:
                st.warning(f'No daily price series is available for {bank}.')
                return
            prices['Date'] = pd.to_datetime(prices['Date'], errors='coerce')
            series = pd.to_numeric(prices.set_index('Date')[bank], errors='coerce').sort_index().dropna()
            returns = series.pct_change(fill_method=None).dropna()
            states = pd.Series(np.select([returns < -0.01, returns > 0.01], ['Bear', 'Bull'], default='Sideways'), index=returns.index)
            transitions = pd.DataFrame({'From': states.iloc[:-1].to_numpy(), 'To': states.iloc[1:].to_numpy()})
            counts = transitions.groupby(['From','To']).size().rename('Count').reset_index()
            all_states = ['Bear','Sideways','Bull']
            grid = pd.MultiIndex.from_product([all_states,all_states], names=['From','To']).to_frame(index=False)
            t = grid.merge(counts, on=['From','To'], how='left').fillna({'Count':0})
            denom = t.groupby('From')['Count'].transform('sum')
            t['Probability'] = np.where(denom > 0, t['Count']/denom, 0.0)
            current = str(states.iloc[-1]) if len(states) else 'Sideways'
            latest_row = t.loc[t['From'].eq(current)].set_index('To')['Probability'].reindex(all_states, fill_value=0)
            latest = pd.DataFrame([{'Latest state':current, **latest_row.to_dict()}])
        if t.empty:
            st.info('Not enough adjacent daily observations to estimate regime transitions.')
            return
        matrix = t.pivot(index='From', columns='To', values='Probability').reindex(index=['Bear','Sideways','Bull'], columns=['Bear','Sideways','Bull']).fillna(0)
        st.dataframe(matrix.style.format('{:.1%}'), use_container_width=True)
        st.altair_chart(alt.Chart(t).mark_rect().encode(x=alt.X('To:N', sort=['Bear','Sideways','Bull']), y=alt.Y('From:N', sort=['Bear','Sideways','Bull']), color=alt.Color('Probability:Q',scale=alt.Scale(domain=[0,1],scheme='blues')),tooltip=['From','To','Count','Probability']),use_container_width=True)
        a = latest.iloc[0]
        state = a['Latest state']
        nextstate = max(['Bear','Sideways','Bull'],key=lambda k:float(a.get(k,0)))
        interpretation(f'Last observed state: {state}. Historically the most frequent next state from that state is {nextstate} ({float(a.get(nextstate,0)):.1%}). Transition probabilities are in-sample empirical frequencies, not certainty or a validated forecast.')
        download(t,'markov_transition')
    elif page=='Combined trading & mean reversion':
        st.header('Multi-indicator strategies and mean reversion')
        # Build indicators for every bank from the six-bank OHLCV input; legacy precomputed
        # strategy files only covered Dhanlaxmi and City Union and left the other four blank.
        raw = load('ohlcv').copy()
        raw = raw.loc[raw.Bank.eq(bank)].copy()
        raw['Date'] = pd.to_datetime(raw['Date'], errors='coerce')
        raw = raw.dropna(subset=['Date']).sort_values('Date').drop_duplicates('Date').set_index('Date')
        if len(raw) < 40:
            st.warning('At least 40 daily OHLCV observations are required for the indicator strategies.')
            return
        close = pd.to_numeric(raw.Close, errors='coerce')
        volume = pd.to_numeric(raw.Volume, errors='coerce')
        raw['MA12'] = close.rolling(12, min_periods=12).mean()
        raw['MA26'] = close.rolling(26, min_periods=26).mean()
        ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
        raw['MACD'] = ema12 - ema26
        raw['Signal line'] = raw.MACD.ewm(span=9, adjust=False).mean()
        delta = close.diff(); gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean(); loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        raw['RSI14'] = 100 - 100/(1 + gain/loss.replace(0,np.nan))
        raw['Volume MA20'] = volume.rolling(20, min_periods=20).mean()
        raw['Return'] = close.pct_change(fill_method=None)
        raw['Price26 confirmed'] = (close > raw.MA26).astype(int)
        raw['MA12/26'] = (raw.MA12 > raw.MA26).astype(int)
        raw['MACD crossover'] = (raw.MACD > raw['Signal line']).astype(int)
        raw['Mean reversion'] = ((close-close.rolling(20).mean())/close.rolling(20).std()).lt(-1).astype(int)
        strat_cols = ['Price26 confirmed','MA12/26','MACD crossover','Mean reversion']
        rows=[]
        for strategy in strat_cols:
            position=raw[strategy].shift(1).fillna(0)
            net=position*raw['Return'].fillna(0) - position.diff().abs().fillna(position)*0.001
            sample=net.loc[net.index >= '2024-01-01'].dropna()
            vol=float(sample.std()*np.sqrt(252)) if len(sample)>1 else 0.0
            ann=float(sample.mean()*252) if len(sample) else 0.0
            rows.append({'Strategy':strategy,'Sample':'2024 onward','Days':len(sample),'Return':float((1+sample).prod()-1) if len(sample) else 0.0,'Volatility':vol,'Sharpe':(ann-rf)/vol if vol>0 else 0.0,'Drawdown':float(((1+sample).cumprod()/((1+sample).cumprod().cummax())-1).min()) if len(sample) else 0.0})
        d=pd.DataFrame(rows)
        st.dataframe(d,hide_index=True,use_container_width=True)
        if d.empty or not (d.Days>0).any():
            st.info('No post-2024 observations are available for this bank.')
            return
        st.bar_chart(d.set_index('Strategy').Return*100)
        best=d.loc[d.Sharpe.idxmax()]
        interpretation(f'{best.Strategy} has the highest historical Sharpe among the four rule-based strategies ({best.Sharpe:.3f}); cumulative return {best.Return:.1%}. This is an ex-post educational backtest, not a trading recommendation.')
        s=st.selectbox('Technical strategy',strat_cols,key=f'combined_strategy_{bank}')
        q=raw.loc[raw.index >= '2024-01-01'].copy()
        q['Signal']=q[s].astype(int)
        q['Net']=q['Signal'].shift(1).fillna(0)*q['Return'].fillna(0)-q['Signal'].diff().abs().fillna(q['Signal'])*0.001
        q['MACD histogram']=q.MACD-q['Signal line']
        q=q.dropna(subset=['Close','MA12','MA26','RSI14','Volume MA20'])
        if q.empty:
            st.info('Indicators are not yet populated for the selected strategy.')
            return
        q=q.reset_index(names='Date')
        price=q[['Date','Close','MA12','MA26']].melt('Date',var_name='Series',value_name='Price')
        ch=alt.Chart(price).mark_line().encode(x='Date:T',y='Price:Q',color='Series:N')
        entries=q.loc[q.Signal.diff().fillna(q.Signal)>0]
        exits=q.loc[q.Signal.diff().fillna(q.Signal)<0]
        buy=alt.Chart(entries).mark_point(shape='triangle-up',color='green',size=100,filled=True).encode(x='Date:T',y='Close:Q',tooltip=['Date:T','Close:Q'])
        sell=alt.Chart(exits).mark_point(shape='triangle-down',color='red',size=100,filled=True).encode(x='Date:T',y='Close:Q',tooltip=['Date:T','Close:Q'])
        st.subheader('Entry and exit points')
        st.altair_chart((ch+buy+sell).interactive(),use_container_width=True)
        interpretation(f'{s}: {len(entries)} entry and {len(exits)} exit signal transitions in the displayed interval. Markers are signal dates, not guaranteed fills; position changes apply to the following return interval.')
        st.line_chart(q.set_index('Date')[['MACD','Signal line','MACD histogram']])
        last=q.iloc[-1]
        interpretation(f'Latest MACD histogram is {last["MACD histogram"]:.3f}; latest RSI is {last.RSI14:.1f}. Momentum and RSI are descriptive indicators, not guaranteed reversal or profit signals.')
        st.line_chart(q.set_index('Date')[['RSI14']].assign(Upper=70,Lower=30))
        st.line_chart(q.set_index('Date')[['Volume','Volume MA20']])
        st.line_chart((1+q.set_index('Date').Net).cumprod()*100)
        interpretation(f'Growth of 100 ends at {(1+q.Net).prod()*100:.2f}, after a simplified 0.10% cost per position change. No slippage, taxes, dividends or guaranteed executable fills are modelled.')
        ledger=pd.DataFrame({'Date':q.loc[(q.Signal.diff().fillna(q.Signal)!=0),'Date'],'Action':np.where(q.loc[(q.Signal.diff().fillna(q.Signal)!=0),'Signal']>0,'BUY','SELL')})
        st.subheader('Trade ledger');st.dataframe(ledger,hide_index=True)
        st.caption('All six-bank strategies are generated from the selected bank OHLCV series; synthetic demo inputs remain synthetic.')
        download(ledger,'combined_trading_ledger')
    else:raise ValueError(page)
