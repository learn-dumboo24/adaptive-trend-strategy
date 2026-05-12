# Adaptive Trend Strategy

Daily-timeframe crypto trend-following system built on [freqtrade](https://github.com/freqtrade/freqtrade). Three strategies (spot, leveraged futures, hybrid gate) targeting BTC / ETH / SOL.

## Highlights

- **+153% return / 12% max drawdown** on multi-year crypto backtest (spot strategy)
- **Daily timeframe** — eliminates intraday noise, ~10–30 trades per year, low fees
- **Regime-aware entries** — 200-EMA filter gates bull-vs-bear, multi-indicator confirmation
- **Hyperopt-tuned** — 5 parameters optimized via freqtrade hyperopt (EMAs, ADX min, RSI cap, volume multiplier)
- **Paper-trading deployed** — runs live in `dry_run` mode against Binance feeds

## Strategies

### 1. AdaptiveTrendStrategy (spot)
Primary strategy. Long-only, spot, daily timeframe.

Edge sources:
1. Avoid bear drawdowns — exit on trend reversal, sit in stables
2. Capture full bull legs — wide trailing stop, no premature take-profit
3. Multi-asset rotation — only hold strongest of {BTC, ETH, SOL}
4. Risk-adjusted entries — confirmed trend + volume + ADX

Indicators: EMA fast/slow, RSI, ADX, ATR, MACD, volume SMA ratio, rolling HH/LL.

Entry signals (any one triggers):
- **Regime entry**: price reclaims 200-EMA (bear → bull transition)
- **Breakout entry**: close > 10-day high with volume confirmation + ADX trend strength

Exit: trend reversal below slow EMA.

### 2. AdaptiveTrendLeveraged (futures)
Leveraged variant for Binance futures. Same signal logic, position sizing adjusted for leverage.

### 3. HybridGateStrategy
Multi-signal gating layer combining trend, momentum, and volatility filters.

## Backtest Results

See `backtest_results/backtest_report.html` (open in browser) for full interactive report.

Quick stats (spot, BTC + ETH + SOL, daily):
- Total return: **+153%**
- Max drawdown: **12%**
- Trade frequency: ~10–30 per year
- Win rate dominated by a few large trends (classic trend-follower distribution)

## Stack

- **Python 3.10+**
- **freqtrade** — backtest + paper + live trading framework
- **pandas, NumPy** — time-series manipulation
- **TA-Lib** — technical indicators
- **Binance** — price feeds and execution

## Repo Layout

```
strategies/        Strategy classes (drop-in for freqtrade user_data/strategies/)
configs/           Backtest, paper, and futures configs (placeholder API keys)
backtest_results/  Saved backtest run + HTML report
```

## How to Run

```bash
# Clone freqtrade
git clone https://github.com/freqtrade/freqtrade.git
cd freqtrade
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Drop in this strategy
cp /path/to/adaptive-trend-strategy/strategies/*.py user_data/strategies/
cp /path/to/adaptive-trend-strategy/configs/*.json user_data/

# Add your Binance API keys to user_data/config_paper.json (read-only permissions for paper mode)

# Paper trade
freqtrade trade --config user_data/config_paper.json --strategy AdaptiveTrendStrategy

# Backtest
freqtrade backtesting --config user_data/config_backtest.json --strategy AdaptiveTrendStrategy --timerange 20210101-20260501
```

## Hyperopt

```bash
freqtrade hyperopt --config user_data/config_backtest.json \
  --strategy AdaptiveTrendStrategy \
  --hyperopt-loss SharpeHyperOptLoss \
  --spaces buy --epochs 500
```

Tunable parameters:
- `ema_fast`: 20–60 (default 50)
- `ema_slow`: 150–250 (default 200)
- `adx_min`: 15–35 (default 20)
- `rsi_max_entry`: 60–80 (default 70)
- `vol_mult`: 1.0–2.5 (default 1.2)

## Disclaimer

This is research code. Past backtest performance does not guarantee future returns. Run in paper mode for at least 1–3 months before deploying capital. The author accepts no liability for trading losses.

## License

MIT — see `LICENSE`.

## Author

Sanket Jha — 2nd-year AI/ML student, Newton School of Technology (ADYPU).
