# buy the dip strategy with hmm regime filter

long only spy strategy that buys dips only when a hidden markov model detects a low or medium volatility regime in vix. prioritizes drawdown control over raw returns.

## results (2023-2026)
- total return: 8.88%
- sharpe ratio: 0.40
- max drawdown: -8.06%
- beta: 0.22
- cagr: 3%

## how it works

1. detects when spy is at least 1% below its 20 day rolling high (dip trigger)
2. uses a 3 state hmm trained on vix data (close, daily returns, rolling vol) to classify the current volatility regime
3. only allows dip buys during low or medium vol regimes, blocks during high vol
4. hmm is retrained monthly using walk forward testing (no lookahead bias)
5. transaction costs of 10bps applied on every signal change

## setup

1. install dependencies:
```
pip install -r requirements.txt
```

2. set your polygon.io api key:

windows (powershell):
```
$env:POLYGON_API_KEY = "your_key_here"
```

mac/linux:
```
export POLYGON_API_KEY="your_key_here"
```

3. run:
```
python longonly.py
```

## configuration

edit the variables at the top of `longonly.py`:
- `TICKER` - asset to trade (default: spy)
- `DIP_THRESHOLD` - how far below rolling high to trigger a buy (default: -0.01)
- `DIP_WINDOW` - rolling high lookback period (default: 20 days)
- `HMM_COMPONENTS` - number of hmm regimes (default: 3)
- `TRANSACTION_COST` - cost per trade (default: 0.001)
- `START_DATE` / `END_DATE` - backtest date range

## output

- prints total return, sharpe, max drawdown, cagr, sortino, beta, and p value
- saves a 4 panel chart (`advDCA.png`) showing equity curve vs spy, drawdowns, rolling sharpe, and beta scatter plot
