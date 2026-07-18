"""
run_daily_update.py — Daily live scan runner
=============================================
Run once per trading day (after 4:00 PM IST) to:
  1. Download today's OHLCV from yfinance
  2. Fetch today's news (Moneycontrol / Google News / NSE)
  3. Score sentiment (VADER + FinBERT, cached)
  4. Build features using recent price history
  5. Predict using saved ML models (no retraining)
  6. Select portfolio for TOMORROW
  7. Update yesterday's actual returns

Schedule this via Windows Task Scheduler:
  Action:   python "C:\\path\\to\\news_alpha_agent\\run_daily_update.py"
  Trigger:  Daily at 4:15 PM (Mon-Fri)
  Condition: Network connection required

Or run manually:
  python run_daily_update.py
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(Path(__file__).parent / "logs" / "daily_update.log",
                            mode="a", encoding="utf-8"),
    ]
)

Path(Path(__file__).parent / "logs").mkdir(exist_ok=True)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("NEWS ALPHA AGENT — DAILY UPDATE")
    logger.info("=" * 60)

    try:
        from modules.module_live_scan import run_live_scan
        from config import TICKERS
        result = run_live_scan(TICKERS)

        if "error" in result:
            logger.error(f"Scan failed: {result['error']}")
            sys.exit(1)

        logger.info(f"Selected {result['n_picks']} stocks for {result['date']}:")
        for p in result.get("picks", []):
            tags = " · ".join(t["label"] for t in p.get("reason_tags", [])[:2])
            logger.info(
                f"  {p['ticker']:12s}  pred={p['predicted_return']:+.3%}  "
                f"conf={p['confidence']:.1%}  {tags}"
            )

        logger.info("Daily update complete.")

    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
