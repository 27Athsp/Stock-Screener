"""
explore_data.py — Phase 1 Data Overview Dashboard
===================================================
Generates a single PNG dashboard showing everything collected in Phase 1:
  - Dataset summary cards
  - News source breakdown
  - Monthly news volume over time
  - Headlines per ticker distribution
  - Price coverage heatmap (top 40 tickers)
  - Next-day return distribution
  - Sample price + news overlay (5 stocks)

Run: python explore_data.py
Output: outputs/phase1_overview.png  (auto-opens after saving)
"""

import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from config import RAW_DIR, OUTPUTS_DIR

# ── Palette ────────────────────────────────────────────────────────────────
BG        = "#0d1117"
CARD_BG   = "#161b22"
ACCENT1   = "#58a6ff"   # blue
ACCENT2   = "#3fb950"   # green
ACCENT3   = "#f78166"   # red / moneycontrol
ACCENT4   = "#d2a679"   # gold
TEXT      = "#e6edf3"
TEXT_DIM  = "#8b949e"
GRID      = "#21262d"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   TEXT,
    "axes.titlecolor":   TEXT,
    "xtick.color":       TEXT_DIM,
    "ytick.color":       TEXT_DIM,
    "text.color":        TEXT,
    "grid.color":        GRID,
    "grid.linewidth":    0.5,
    "font.family":       "monospace",
    "legend.facecolor":  CARD_BG,
    "legend.edgecolor":  GRID,
})

# ── Load Data ──────────────────────────────────────────────────────────────
print("Loading data...")
df    = pd.read_parquet(RAW_DIR / "merged_data.parquet")
price = pd.read_parquet(RAW_DIR / "price_data.parquet")
news  = pd.read_parquet(RAW_DIR / "news_raw.parquet")
tickers_csv = pd.read_csv(RAW_DIR / "ticker_universe.csv")

df["date"]    = pd.to_datetime(df["date"])
price["date"] = pd.to_datetime(price["date"])

# ── Layout ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 26), facecolor=BG)
fig.suptitle(
    "News Alpha Agent — Phase 1 Data Overview",
    fontsize=22, fontweight="bold", color=TEXT, y=0.98
)

gs = gridspec.GridSpec(
    5, 3,
    figure=fig,
    hspace=0.52,
    wspace=0.35,
    top=0.95, bottom=0.03,
    left=0.06, right=0.97,
)

# ══════════════════════════════════════════════════════════════════════════
# ROW 0 — Summary Cards (spanning full width via 3 equal cells)
# ══════════════════════════════════════════════════════════════════════════
cards = [
    ("Tickers",        f"{df['ticker'].nunique()}",                  "NIFTY200 + Midcap100",   ACCENT1),
    ("Price Rows",     f"{len(price):,}",                            "2-year OHLCV history",   ACCENT2),
    ("Raw Headlines",  f"{len(news):,}",                             "Before alignment",       ACCENT4),
    ("Merged Rows",    f"{len(df):,}",                               "Price × News joined",    ACCENT2),
    ("Date Range",     f"{df['date'].min().strftime('%b %Y')} – "
                       f"{df['date'].max().strftime('%b %Y')}",      "2 years of data",        ACCENT1),
    ("Avg Headlines",  f"{df.groupby('ticker')['headline'].count().mean():.0f} / ticker",
                                                                     "Median coverage",        ACCENT4),
]

card_gs = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[0, :], wspace=0.25)
for i, (label, value, sub, color) in enumerate(cards):
    ax = fig.add_subplot(card_gs[i])
    ax.set_facecolor(CARD_BG)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    # Colored top bar
    ax.axhline(y=0.92, xmin=0.05, xmax=0.95, color=color, linewidth=3)
    ax.text(0.5, 0.70, value,  ha="center", va="center", fontsize=13,
            fontweight="bold", color=color)
    ax.text(0.5, 0.42, label,  ha="center", va="center", fontsize=9,
            color=TEXT, fontweight="bold")
    ax.text(0.5, 0.20, sub,    ha="center", va="center", fontsize=7.5,
            color=TEXT_DIM)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
        spine.set_visible(True)

# ══════════════════════════════════════════════════════════════════════════
# ROW 1 — Source Breakdown (donut) | Monthly News Volume | Return Distribution
# ══════════════════════════════════════════════════════════════════════════

# ── 1A: News Source Donut ─────────────────────────────────────────────────
ax1a = fig.add_subplot(gs[1, 0])
src_counts = df["source"].value_counts()
labels_map  = {"google_news_rss": "Google News RSS", "moneycontrol": "Moneycontrol"}
labels  = [labels_map.get(s, s) for s in src_counts.index]
colors  = [ACCENT1, ACCENT3]
wedges, texts, autotexts = ax1a.pie(
    src_counts.values,
    labels=None,
    autopct="%1.1f%%",
    colors=colors,
    startangle=90,
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
    pctdistance=0.75,
)
for at in autotexts:
    at.set_color(TEXT); at.set_fontsize(9); at.set_fontweight("bold")
ax1a.legend(
    wedges, [f"{l}\n{v:,}" for l, v in zip(labels, src_counts.values)],
    loc="lower center", bbox_to_anchor=(0.5, -0.18),
    fontsize=8, ncol=1, framealpha=0.3,
)
ax1a.set_title("News Source Breakdown", fontsize=11, fontweight="bold", pad=10)

# ── 1B: Monthly News Volume ───────────────────────────────────────────────
ax1b = fig.add_subplot(gs[1, 1:])
monthly = df.copy()
monthly["month"] = monthly["date"].dt.to_period("M")
monthly_counts = monthly.groupby(["month", "source"])["headline"].count().unstack(fill_value=0)
monthly_counts.index = monthly_counts.index.to_timestamp()

if "google_news_rss" in monthly_counts.columns:
    ax1b.bar(monthly_counts.index, monthly_counts["google_news_rss"],
             color=ACCENT1, alpha=0.85, label="Google News RSS", width=20)
if "moneycontrol" in monthly_counts.columns:
    ax1b.bar(monthly_counts.index, monthly_counts["moneycontrol"],
             bottom=monthly_counts.get("google_news_rss", 0),
             color=ACCENT3, alpha=0.85, label="Moneycontrol", width=20)

ax1b.set_title("Monthly News Volume (stacked by source)", fontsize=11, fontweight="bold")
ax1b.set_xlabel("Month", fontsize=9)
ax1b.set_ylabel("Headlines", fontsize=9)
ax1b.legend(fontsize=8, loc="upper left")
ax1b.grid(axis="y", alpha=0.3)
ax1b.tick_params(axis="x", rotation=30)

# ══════════════════════════════════════════════════════════════════════════
# ROW 2 — Headlines per Ticker (top 40 bar) | Return Distribution
# ══════════════════════════════════════════════════════════════════════════

# ── 2A: Headlines per Ticker ──────────────────────────────────────────────
ax2a = fig.add_subplot(gs[2, :2])
per_ticker = df.groupby("ticker")["headline"].count().sort_values(ascending=False).head(40)
ticker_labels = [t.replace(".NS", "") for t in per_ticker.index]
bar_colors = [ACCENT2 if v >= per_ticker.median() else ACCENT4 for v in per_ticker.values]
bars = ax2a.bar(range(len(per_ticker)), per_ticker.values, color=bar_colors, width=0.75)
ax2a.set_xticks(range(len(per_ticker)))
ax2a.set_xticklabels(ticker_labels, rotation=70, ha="right", fontsize=6.5)
ax2a.axhline(per_ticker.mean(), color=ACCENT1, linestyle="--", linewidth=1.2,
             label=f"Mean: {per_ticker.mean():.0f}")
ax2a.axhline(per_ticker.median(), color=ACCENT4, linestyle=":", linewidth=1.2,
             label=f"Median: {per_ticker.median():.0f}")
ax2a.set_title("Headlines per Ticker — Top 40 (green ≥ median)", fontsize=11, fontweight="bold")
ax2a.set_ylabel("Headline count", fontsize=9)
ax2a.legend(fontsize=8)
ax2a.grid(axis="y", alpha=0.3)

# ── 2B: Return Distribution ───────────────────────────────────────────────
ax2b = fig.add_subplot(gs[2, 2])
returns = df["next_day_return"].dropna() * 100
ax2b.hist(returns, bins=80, color=ACCENT1, alpha=0.75, edgecolor="none")
ax2b.axvline(0,             color=TEXT_DIM, linewidth=1,   linestyle="--")
ax2b.axvline(returns.mean(), color=ACCENT2,  linewidth=1.5, linestyle="-",
             label=f"Mean: {returns.mean():.2f}%")
ax2b.axvline(returns.median(), color=ACCENT4, linewidth=1.5, linestyle="-.",
             label=f"Median: {returns.median():.2f}%")
pos_pct = (returns > 0).mean() * 100
ax2b.text(0.97, 0.95, f"{pos_pct:.1f}% positive\ndays",
          transform=ax2b.transAxes, ha="right", va="top",
          fontsize=8, color=ACCENT2, fontweight="bold")
ax2b.set_title("Next-Day Return Distribution", fontsize=11, fontweight="bold")
ax2b.set_xlabel("Return (%)", fontsize=9)
ax2b.set_ylabel("Frequency", fontsize=9)
ax2b.legend(fontsize=8)
ax2b.grid(axis="y", alpha=0.3)

# ══════════════════════════════════════════════════════════════════════════
# ROW 3 — Price Coverage Heatmap (top 30 tickers × months)
# ══════════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[3, :])
top30 = df.groupby("ticker")["headline"].count().nlargest(30).index.tolist()
heatmap_df = df[df["ticker"].isin(top30)].copy()
heatmap_df["month"] = heatmap_df["date"].dt.to_period("M").dt.to_timestamp()
pivot = heatmap_df.pivot_table(
    index="ticker", columns="month", values="headline", aggfunc="count", fill_value=0
)
pivot.index = [t.replace(".NS", "") for t in pivot.index]
pivot.columns = [c.strftime("%b'%y") for c in pivot.columns]

sns.heatmap(
    pivot,
    ax=ax3,
    cmap=sns.color_palette("YlGnBu", as_cmap=True),
    linewidths=0.3,
    linecolor=BG,
    cbar_kws={"label": "Headlines", "shrink": 0.6},
    annot=False,
    xticklabels=True,
    yticklabels=True,
)
ax3.set_title(
    "News Coverage Heatmap — Top 30 Tickers × Month  (darker = more headlines)",
    fontsize=11, fontweight="bold"
)
ax3.set_xlabel("")
ax3.set_ylabel("")
ax3.tick_params(axis="x", labelsize=7, rotation=45)
ax3.tick_params(axis="y", labelsize=7)

# ══════════════════════════════════════════════════════════════════════════
# ROW 4 — Sample Price Charts for 5 stocks (with news volume bars overlay)
# ══════════════════════════════════════════════════════════════════════════
sample_tickers = ["RELIANCE.NS", "HDFCBANK.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"]
gs4 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[4, :], wspace=0.35)

for idx, ticker in enumerate(sample_tickers):
    ax_price = fig.add_subplot(gs4[idx])
    ax_news  = ax_price.twinx()

    p = price[price["ticker"] == ticker].sort_values("date")
    n = df[df["ticker"] == ticker].copy()
    n["month"] = n["date"].dt.to_period("M").dt.to_timestamp()
    monthly_news = n.groupby("month")["headline"].count()

    if not p.empty:
        ax_price.plot(p["date"], p["price_close"], color=ACCENT1, linewidth=1.2, alpha=0.9)
        ax_price.fill_between(p["date"], p["price_close"], alpha=0.08, color=ACCENT1)

    if not monthly_news.empty:
        ax_news.bar(monthly_news.index, monthly_news.values,
                    color=ACCENT3, alpha=0.35, width=20)
        ax_news.set_ylabel("News\ncount", fontsize=6, color=ACCENT3)
        ax_news.tick_params(axis="y", labelsize=5.5, colors=ACCENT3)
        ax_news.spines["right"].set_color(ACCENT3)

    name = ticker.replace(".NS", "")
    ax_price.set_title(name, fontsize=9, fontweight="bold")
    ax_price.set_xlabel("")
    ax_price.set_ylabel("Price (₹)", fontsize=7)
    ax_price.tick_params(axis="x", rotation=30, labelsize=5.5)
    ax_price.tick_params(axis="y", labelsize=6)
    ax_price.grid(axis="y", alpha=0.25)
    ax_price.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"₹{x:,.0f}"))

    # Annotate total headlines
    n_total = len(df[df["ticker"] == ticker])
    ax_price.text(0.97, 0.04, f"{n_total} headlines",
                  transform=ax_price.transAxes, ha="right", fontsize=6.5,
                  color=ACCENT3, alpha=0.85)

# ── Footer ─────────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.01,
    f"Generated by News Alpha Agent — Phase 1 Complete  |  "
    f"Data: {df['date'].min().strftime('%d %b %Y')} – {df['date'].max().strftime('%d %b %Y')}  |  "
    f"Sources: Google News RSS + Moneycontrol",
    ha="center", fontsize=7.5, color=TEXT_DIM,
)

# ── Save & Open ─────────────────────────────────────────────────────────────
out_path = OUTPUTS_DIR / "phase1_overview.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
print(f"\nDashboard saved: {out_path}")

import os, subprocess
try:
    os.startfile(str(out_path))          # Windows
except AttributeError:
    subprocess.run(["open", str(out_path)])  # macOS
