import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from polygon import RESTClient
from hmmlearn.hmm import GaussianHMM
import os

# --- Configuration ---
TICKER = "SPY"
DIP_THRESHOLD = -0.01
DIP_WINDOW = 20
HMM_COMPONENTS = 3
VIX_ROLLING_VOL_WINDOW = 20
ROLLING_SHARPE_WINDOW = 50
TRANSACTION_COST = 0.001
START_DATE = "2023-01-01"
END_DATE = "2026-04-06"

client = RESTClient(api_key=os.environ.get("POLYGON_API_KEY"))

#download stock data
def datadownload (ticker):
    aggs = []
    for a in client.list_aggs(
        ticker = ticker,
        multiplier=1,
        timespan="day",
        from_=START_DATE,
        to=END_DATE,
        limit=50000
    ):
        aggs.append(a)

    df = pd.DataFrame([{
        "timestamp": a.timestamp,
        "open": a.open,
        "high": a.high,
        "low": a.low,
        "close": a.close,
        "volume": a.volume
    } for a in aggs])

    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp")
    
    
    return df

spydat = datadownload(TICKER)
spydat.index = spydat.index.normalize() #align data from polygon and yf

spyclose = spydat["close"]
rolling_high2 = spyclose.rolling(window=DIP_WINDOW).max()
dip_pct = (spyclose - rolling_high2) / rolling_high2

VIX = yf.download("^VIX")
vix_close = VIX["Close"]["^VIX"]
vix_returns = vix_close.pct_change()
rolling_vol = vix_returns.rolling(window=VIX_ROLLING_VOL_WINDOW).std()

HMMDF = pd.DataFrame({"close": vix_close, "daily returns": vix_returns, "rolling vol": rolling_vol}).dropna()

months = HMMDF.index.to_period("M").unique()
months = months[months >= START_DATE[:7]]

signals = {}

for month in months:
    month_start = month.to_timestamp()
    train_data = HMMDF.loc[:month_start].iloc[:-1]  # everything before this month
    current_month = HMMDF.loc[HMMDF.index.to_period("M") == month]  # this month's data
    
    model = GaussianHMM(n_components=HMM_COMPONENTS)
    model.fit(train_data[["close", "daily returns", "rolling vol"]].to_numpy())
    meanvix = model.means_[:, 0]
    order = np.argsort(meanvix) 
    regime_map = {order[0]: 1, order[1]: 0.5, order[2]: 0}
    regime = model.predict(train_data.iloc[[-1]][["close", "daily returns", "rolling vol"]].to_numpy())
    
    monthly_signal = regime_map[regime[0]]
    for date in current_month.index:
        signals[date] = monthly_signal

regime_signal = pd.Series(signals)

signal = ((dip_pct <= DIP_THRESHOLD) & (regime_signal > 0)).astype(int)
signal = signal.shift(1)


daily_returns = spyclose.pct_change()
strategy_returns = daily_returns * signal
strategy_returns = strategy_returns - TRANSACTION_COST * (signal.diff() != 0)
strategy_returns = strategy_returns.dropna()
spy_cumu_ret = (1 + daily_returns).cumprod()

#calculators
cumulative_returns = (1 + strategy_returns).cumprod()
total_return = (cumulative_returns.iloc[-1] - 1) * 100
sharpe = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252)
running_max = cumulative_returns.cummax()
drawdown = (cumulative_returns - running_max) / running_max
max_drawdown = drawdown.min() * 100
rolling_sharpe = (strategy_returns.rolling(window=ROLLING_SHARPE_WINDOW).mean() / strategy_returns.rolling(window=ROLLING_SHARPE_WINDOW).std()) * np.sqrt(252)
CAGRyrs = len(strategy_returns.dropna()) / 252
CAGR = (cumulative_returns.iloc[-1]) ** (1 / CAGRyrs) - 1
neg_ret = strategy_returns[strategy_returns < 0]
sortino = (strategy_returns.mean() / neg_ret.std()) *np.sqrt(252)
beta = strategy_returns.cov(daily_returns) / daily_returns.var()
tstat, pvalue = stats.ttest_1samp(strategy_returns.dropna(), 0)

#mat
aligned = pd.DataFrame({"spy": daily_returns, "strat": strategy_returns}).dropna()

fig, axes = plt.subplots(4, figsize=(12,10))
axes[0].plot(cumulative_returns, label="cumulative_returns")
axes[0].plot(spy_cumu_ret, label="SPY returns")
axes[1].plot(drawdown, label="drawdown")
axes[2].plot(rolling_sharpe, label="rolling_sharpe")
axes[3].scatter(aligned["spy"], aligned["strat"], label="daily returns & strategy returns")

axes[0].set_title("strategy returns")
axes[1].set_title("drawdown")
axes[2].set_title("rolling sharpe ratio")
axes[3].set_title("beta visualized")

axes[0].legend()
axes[1].legend()
axes[2].legend()

fig.tight_layout()
plt.savefig("advDCA.png")

print(f"Total Return: {total_return:.2f}% | Sharpe: {sharpe:.2f} | Max Drawdown: {max_drawdown:.2f}% | CAGR: {CAGR:.2f} | Sortino: {sortino:.2f} | Beta: {beta:.2f} | P Value: {pvalue:.4f}")