# News Alpha Agent

A modular, production-style machine learning trading research pipeline for Indian equities.
It uses financial news sentiment as the primary alpha signal to predict next-day stock returns,
construct portfolios, and evaluate expected vs actual performance.

---

## Project Structure

```
news_alpha_agent/
├── config.py                        Central config — all parameters in one place
├── requirements.txt                 Python dependencies by phase
├── news_alpha_agent.py              Final integrated script (built in Phase 7)
├── modules/
│   ├── module1_data_ingestion.py    Phase 1  — DONE
│   ├── module2_sentiment.py         Phase 2  — next
│   ├── module3_features.py          Phase 3
│   ├── module4_ml_model.py          Phase 4
│   ├── module5_portfolio.py         Phase 5
│   ├── module6_backtest.py          Phase 5
│   ├── module7_analysis.py          Phase 6
│   ├── module8_optimization.py      Phase 4
│   ├── module9_visualization.py     Phase 6
│   └── module10_output.py           Phase 6
├── data/
│   ├── raw/                         Price data, raw news, merged dataset
│   ├── processed/                   Sentiment-scored data
│   └── features/                    ML-ready feature matrix
├── models/                          Saved trained models
└── outputs/                         CSVs, JSONs, plots
```

---

## Build Phases

| Phase | Status | Modules | What it does |
|-------|--------|---------|--------------|
| 1 | Done | Module 1 | Data ingestion — prices + news |
| 2 | Next | Module 2 | Sentiment scoring — VADER + FinBERT |
| 3 | Pending | Module 3 | Feature engineering |
| 4 | Pending | Modules 4, 8 | ML training + hyperparameter tuning |
| 5 | Pending | Modules 5, 6 | Portfolio construction + backtesting |
| 6 | Pending | Modules 7, 9, 10 | Analysis, visualization, output files |
| 7 | Pending | All | Integration into `news_alpha_agent.py` |

---

## Phase 1 — Data Ingestion (DONE)

**File:** `modules/module1_data_ingestion.py`

### What was built

Phase 1 is the data foundation. It pulls 2 years of historical price data and financial
news headlines for ~200 NSE stocks, aligns timestamps to trading sessions, and merges
everything into a single structured dataset.

### Ticker Universe

Stocks are fetched **dynamically** from NSE's official index CSVs — no hardcoded tickers.

- **NIFTY 200** — top 200 large and mid-cap stocks by full market capitalisation
- **Midcap NIFTY 100** — dedicated midcap index
- Deduplicated → ~200 unique stocks
- yfinance format: `RELIANCE.NS`, `TCS.NS`, etc.
- Cached to `data/raw/ticker_universe.csv` after first fetch

### Price Data — `yfinance`

Downloads 2-year OHLCV history for all tickers in a single batch call.

Columns produced:

| Column | Description |
|--------|-------------|
| `date` | Trading date |
| `ticker` | NSE ticker with `.NS` suffix |
| `price_open` | Opening price (adjusted) |
| `price_high` | Daily high |
| `price_low` | Daily low |
| `price_close` | Closing price (adjusted) |
| `volume` | Shares traded |
| `next_day_return` | `price_close.pct_change().shift(-1)` — the prediction target |

Cached to `data/raw/price_data.parquet` (94,659 rows).

### News Data — Three Sources

News is collected in parallel using a `ThreadPoolExecutor` (4 workers).
Each ticker hits all three sources concurrently.

#### Source 1: Moneycontrol (primary)

- URL pattern: `moneycontrol.com/news/tags/{TICKER}.html`
- Scraper: `requests` + `BeautifulSoup`
- Auto-fallback to `Playwright` on HTTP 403/429
- Date extraction: from HTML comments inside each article `li` element
- Session is pre-primed with a homepage visit (MC serves full HTML only with cookies set)
- Key bug fixed: `Accept-Encoding: gzip, deflate, br` caused MC to respond with
  Brotli-encoded content; Python can't decode it without the `brotli` package.
  Removed the header — requests now negotiates gzip/deflate automatically.

#### Source 2: Google News RSS (secondary)

- No API key required — uses Google's public RSS feed endpoint
- Two queries per ticker: `"{Company Name} NSE India"` and `"{TICKER} stock earnings India"`
- Parsed with `feedparser`
- Deduplication within ticker to avoid double-counting

#### Source 3: NSE Corporate Announcements (tertiary)

- Uses NSE's public REST API: `nseindia.com/api/corp-announcements?index=equities&symbol={TICKER}`
- Session pre-primed with a homepage visit to obtain session cookies (NSE requires them)
- Returns regulatory filings, board meeting notices, dividend announcements, etc.

**Raw news collected: 19,006 headlines across 200 tickers**

### Timestamp Alignment

News headlines are aligned to the correct NSE trading date using IST timezone rules:

```
Published before 15:30 IST on a weekday  →  same trading day
Published after  15:30 IST               →  next trading day
Published on weekend or holiday          →  next trading day
```

- NSE trading calendar loaded via `pandas_market_calendars` (493 trading days over 2 years)
- Falls back to business days if calendar library is unavailable
- Date parser handles 10+ formats including RFC 2822 (`GMT`), ISO 8601, Moneycontrol
  (`"April 02, 2026 05:35 PM IST"`), NSE API format, and relative dates (`"2 hours ago"`)
- Key bug fixed: Python's `strptime` cannot parse named timezones like `GMT`.
  Switched to `email.utils.parsedate_to_datetime` as the primary RFC 2822 parser.

**After alignment: 16,389 headlines with valid trading dates**

### Merge

Price data and news are inner-joined on `(ticker, trading_date)`.

**Final merged dataset: 16,185 rows × 12 columns**

| Column | Type | Description |
|--------|------|-------------|
| `date` | datetime | NSE trading date |
| `ticker` | str | e.g. `RELIANCE.NS` |
| `headline` | str | News headline text |
| `pub_date` | str | Original publication timestamp string |
| `source` | str | `google_news_rss` or `moneycontrol` |
| `parsed_dt` | datetime | Parsed publication datetime |
| `price_open` | float | Open price on that trading day |
| `price_high` | float | High price |
| `price_low` | float | Low price |
| `price_close` | float | Close price |
| `volume` | int | Daily volume |
| `next_day_return` | float | Next day's return (prediction target) |

Saved to: `data/raw/merged_data.parquet`

### Output files after Phase 1

| File | Description |
|------|-------------|
| `data/raw/ticker_universe.csv` | 200 NSE stocks with yfinance symbols |
| `data/raw/price_data.parquet` | 94,659 rows of OHLCV data |
| `data/raw/news_raw.parquet` | 19,006 raw headlines (pre-alignment) |
| `data/raw/merged_data.parquet` | 16,185 rows — price + news merged |

### How to run

```bash
cd news_alpha_agent
pip install -r requirements.txt
python modules/module1_data_ingestion.py
```

Results are cached — re-running reloads from parquet without re-downloading.
Delete the relevant `.parquet` file to force a fresh fetch.

---

## Phase 2 — Sentiment Engine (DONE)

**File:** `modules/module2_sentiment.py`

Will score each headline using two models and ensemble them:

- **VADER** — rule-based, fast, no GPU needed. Compound score in `[-1, +1]`.
- **FinBERT** (`ProsusAI/finbert`) — financial-domain transformer. Labels: `positive`,
  `negative`, `neutral` with probabilities.
- **Ensemble** — weighted average: 35% VADER + 65% FinBERT (FinBERT weighted higher
  as it is domain-specific to financial text).
- GPU flag in `config.py`: `USE_GPU = True` auto-detects CUDA, falls back to CPU.
- FinBERT results cached to disk after first run (expensive inference runs once only).

Output columns: `vader_score`, `finbert_score`, `headline_sentiment_score`,
`daily_sentiment_score_per_stock`

---

## Phase 3 — Feature Engineering (pending)

**File:** `modules/module3_features.py`

Builds the ML feature matrix from price + sentiment data:

- Rolling sentiment average (3d, 7d, 14d windows)
- Sentiment volatility (rolling std of sentiment score)
- Previous day return
- Volume change (% vs 5-day average)
- Moving averages (MA5, MA20)
- RSI (14-day)
- NIFTY 50 index trend as market regime feature

Output: `data/features/features.parquet`

---

## Phase 4 — ML Model Training (pending)

**Files:** `modules/module4_ml_model.py`, `modules/module8_optimization.py`

Three models trained on 70/30 train-test split:

| Model | Task | Output |
|-------|------|--------|
| RandomForestRegressor | Predict return magnitude | `predicted_return` |
| XGBoost Regressor | Predict return magnitude | `predicted_return` |
| LogisticRegression | Predict direction (up/down) | `prediction_confidence` |

GridSearchCV tunes `n_estimators`, `max_depth`, `learning_rate`.
Best models saved to `models/`.

---

## Phase 5 — Portfolio Construction & Backtesting (pending)

**Files:** `modules/module5_portfolio.py`, `modules/module6_backtest.py`

Each trading day:
1. Rank all stocks by `predicted_return`
2. Filter: positive sentiment + confidence > threshold + volume > minimum
3. Select top 10 stocks, equal-weight allocation

Backtest simulates trades (entry = next open, exit = next close) and computes:
- Cumulative returns, Sharpe ratio, max drawdown, win rate

---

## Phase 6 — Analysis, Visualization & Output (pending)

**Files:** `modules/module7_analysis.py`, `modules/module9_visualization.py`,
`modules/module10_output.py`

- Expected vs actual return comparison (MSE, direction accuracy, correlation)
- Plots: equity curve, prediction vs actual scatter, feature importance, rolling Sharpe
- Saves: `outputs/trades.csv`, `outputs/predictions.csv`, `outputs/performance_metrics.json`

---

## Phase 7 — Integration (pending)

Assembles all modules into a single executable `news_alpha_agent.py` that runs the
full pipeline end-to-end with a single command:

```bash
python news_alpha_agent.py
```

---

## Configuration

All parameters are in `config.py`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `START_DATE` | 2 years ago | Historical data start |
| `END_DATE` | Today | Historical data end |
| `USE_GPU` | `True` | Use CUDA for FinBERT if available |
| `TOP_N_STOCKS` | `10` | Portfolio size per day |
| `CONFIDENCE_THRESHOLD` | `0.55` | Min model confidence to trade |
| `MIN_DAILY_VOLUME` | `100,000` | Liquidity filter |
| `TRAIN_SPLIT` | `0.70` | Train/test split ratio |
| `VADER_WEIGHT` | `0.35` | VADER share in sentiment ensemble |
| `FINBERT_WEIGHT` | `0.65` | FinBERT share in sentiment ensemble |
| `FINBERT_BATCH_SIZE` | `32` | Reduce if running out of memory |
| `NEWS_FETCH_WORKERS` | `4` | Parallel threads for news scraping |
| `MAX_HEADLINES_PER_SOURCE` | `50` | Headlines fetched per ticker per source |

---

## Dependencies

```bash
pip install -r requirements.txt

# For Playwright fallback (only needed if Moneycontrol blocks requests):
playwright install chromium
```

Key libraries: `yfinance`, `pandas`, `numpy`, `requests`, `beautifulsoup4`,
`feedparser`, `pandas-market-calendars`, `vaderSentiment`, `transformers`,
`torch`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`
