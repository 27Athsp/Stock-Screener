"""
MODULE 1: DATA INGESTION
========================
Responsibilities:
  1. Fetch NIFTY 200 + Midcap 100 ticker universe from NSE
  2. Download 2-year OHLCV price history via yfinance
  3. Scrape financial news from three sources:
       a. Moneycontrol  (primary  — requests/BS4, auto-fallback to Playwright)
       b. Google News RSS (secondary — feedparser)
       c. NSE Announcements API (tertiary)
  4. Align each headline's timestamp to the correct NSE trading date (IST)
  5. Merge price data + news into one structured DataFrame
  6. Persist outputs to data/raw/
"""

import os
import sys
import time
import random
import logging
import warnings
import requests
import feedparser
import pandas as pd
import numpy as np
import yfinance as yf

from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent dir to path so config is importable when running this file directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    RAW_DIR, START_DATE, END_DATE,
    NSE_NIFTY200_URL, NSE_MIDCAP100_URL,
    REQUEST_DELAY, REQUEST_TIMEOUT, MAX_RETRIES, USER_AGENTS,
    MARKET_CLOSE_HOUR, MARKET_CLOSE_MIN,
    MAX_HEADLINES_PER_SOURCE, NEWS_FETCH_WORKERS,
    TIMEZONE,
)

import pytz

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)
IST = pytz.timezone(TIMEZONE)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.A — HTTP UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _build_session() -> requests.Session:
    """
    Creates a requests session with a rotating user agent.
    Deliberately omits Accept-Encoding so requests uses its own defaults
    (gzip + deflate only). Declaring 'br' without brotli installed causes
    Moneycontrol to respond with Brotli-encoded content that requests can't
    decode, resulting in truncated HTML.
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-US,en;q=0.9",
    })
    return session


def _safe_get(
    url: str,
    session: requests.Session,
    retries: int = MAX_RETRIES,
    extra_headers: Optional[Dict] = None,
) -> Optional[requests.Response]:
    """
    GET with retry + exponential backoff.
    Returns Response on 200, None on persistent failure or block.
    """
    if extra_headers:
        session.headers.update(extra_headers)

    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                return resp
            elif resp.status_code in (403, 429):
                # Blocked — signal caller to try Playwright
                logger.warning(f"[{resp.status_code}] Blocked: {url} (attempt {attempt + 1}/{retries})")
                if attempt < retries - 1:
                    time.sleep(REQUEST_DELAY * (2 ** attempt))
                else:
                    resp._is_blocked = True  # custom flag for callers
                    return resp
            else:
                logger.debug(f"HTTP {resp.status_code} for {url}")
                return None
        except requests.exceptions.Timeout:
            logger.debug(f"Timeout on {url}")
        except requests.exceptions.RequestException as e:
            logger.debug(f"Request error on {url}: {e}")
        time.sleep(REQUEST_DELAY)

    return None


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.B — TICKER UNIVERSE
# ══════════════════════════════════════════════════════════════════════════════

def get_ticker_universe() -> pd.DataFrame:
    """
    Fetches NIFTY 200 + Midcap NIFTY 100 constituents from NSE official CSVs.
    Deduplicates, appends '.NS' suffix for yfinance compatibility.

    Returns
    -------
    DataFrame columns: ticker_nse, ticker_yf, company_name, index
    """
    cache_path = RAW_DIR / "ticker_universe.csv"

    dfs = []
    for url, index_name in [
        (NSE_NIFTY200_URL, "NIFTY200"),
        (NSE_MIDCAP100_URL, "MIDCAP100"),
    ]:
        try:
            # NSE CSVs have columns: 'Company Name', 'Industry', 'Symbol', 'Series', 'ISIN Code'
            df = pd.read_csv(url)
            df.columns = df.columns.str.strip()
            df = df[["Symbol", "Company Name"]].rename(
                columns={"Symbol": "ticker_nse", "Company Name": "company_name"}
            )
            df["ticker_nse"] = df["ticker_nse"].str.strip()
            df["index"] = index_name
            dfs.append(df)
            logger.info(f"Fetched {len(df)} tickers from {index_name}")
        except Exception as e:
            logger.error(f"Failed to fetch {index_name} from NSE: {e}")

    if not dfs:
        if cache_path.exists():
            logger.warning("NSE fetch failed — loading cached ticker universe.")
            return pd.read_csv(cache_path)
        raise RuntimeError("Cannot fetch ticker universe and no cache exists. Check internet connection.")

    combined = (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates(subset="ticker_nse")
        .reset_index(drop=True)
    )
    combined["ticker_yf"] = combined["ticker_nse"] + ".NS"
    combined.to_csv(cache_path, index=False)
    logger.info(f"Ticker universe ready: {len(combined)} unique stocks")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.C — PRICE DATA (yfinance)
# ══════════════════════════════════════════════════════════════════════════════

def download_price_data(tickers_yf: List[str]) -> pd.DataFrame:
    """
    Batch-downloads 2-year OHLCV data for all tickers via yfinance.
    Computes next_day_return = next day's percentage change in close price.

    Returns
    -------
    Long-format DataFrame: date, ticker, price_open, price_high, price_low,
                           price_close, volume, next_day_return
    """
    cache_path = RAW_DIR / "price_data.parquet"
    if cache_path.exists():
        logger.info("Loading cached price data.")
        return pd.read_parquet(cache_path)

    logger.info(f"Downloading price data for {len(tickers_yf)} tickers ({START_DATE} → {END_DATE})")

    # yfinance batch download (much faster than individual calls)
    raw = yf.download(
        tickers=tickers_yf,
        start=START_DATE,
        end=END_DATE,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=True,
    )

    records = []
    for ticker in tickers_yf:
        try:
            # Handle single vs multi-ticker response shape
            if len(tickers_yf) == 1:
                df = raw.copy()
            else:
                df = raw[ticker].dropna(how="all").copy()

            if df.empty:
                continue

            df = df.reset_index().rename(columns={
                "Date":   "date",
                "Open":   "price_open",
                "High":   "price_high",
                "Low":    "price_low",
                "Close":  "price_close",
                "Volume": "volume",
            })
            df["ticker"] = ticker
            # next_day_return: shift(-1) so today's row knows tomorrow's return
            df["next_day_return"] = df["price_close"].pct_change().shift(-1)
            records.append(df)
        except Exception as e:
            logger.warning(f"Skipping {ticker}: {e}")

    if not records:
        raise RuntimeError("No price data could be downloaded.")

    price_df = pd.concat(records, ignore_index=True)
    price_df["date"] = pd.to_datetime(price_df["date"]).dt.date
    price_df.to_parquet(cache_path, index=False)
    logger.info(f"Price data saved: {price_df.shape}")
    return price_df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.D — MONEYCONTROL NEWS (primary source)
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_mc_company_code(ticker_nse: str, session: requests.Session) -> Optional[str]:
    """
    Calls Moneycontrol's AJAX autosuggest API to get the internal company code.
    This code is needed to build the direct news page URL.
    """
    url = (
        "https://search.moneycontrol.com/mccode/common/autosuggestion/ajaxsearch.php"
        f"?classic=true&query={ticker_nse}&type=1"
    )
    resp = _safe_get(url, session)
    if not resp:
        return None

    try:
        data = resp.json()
        for item in data:
            sc_id = str(item.get("sc_id", ""))
            link  = str(item.get("link_src", ""))
            name  = str(item.get("stock_name", "")).upper()
            if name == ticker_nse.upper() or ticker_nse.upper() in link.upper():
                # link format: "/company-article/{slug}/news/{CODE}"
                parts = link.strip("/").split("/")
                if len(parts) >= 2:
                    return parts[-1]   # the MC company code
                if sc_id:
                    return sc_id
    except Exception as e:
        logger.debug(f"MC code resolution failed for {ticker_nse}: {e}")

    return None


def _parse_mc_page(html: str) -> List[Dict]:
    """
    Extracts headlines from a Moneycontrol news HTML page.
    MC structure: li.clearfix[id^=newslist] > a (title in h2, date in HTML comment)
    """
    from bs4 import Comment

    soup = BeautifulSoup(html, "lxml")
    headlines = []

    # Primary: news list items (current MC structure as of 2025-26)
    # li.clearfix with id like "newslist-0", "newslist-1", ...
    articles = soup.select("li.clearfix[id^='newslist']")

    # Fallback selectors for older MC page structures
    if not articles:
        articles = soup.select("li.clearfix")
        # Filter out nav/header items — real news items have an h2 tag
        articles = [a for a in articles if a.select_one("h2")]

    for art in articles[:MAX_HEADLINES_PER_SOURCE]:
        # Title: inside <h2> which is inside the <a> tag
        h2 = art.select_one("h2")
        title = h2.get_text(strip=True) if h2 else None
        if not title:
            continue

        # Date: stored in an HTML comment <!-- <span>April 02, 2026 05:35 PM IST</span> -->
        pub_date = None
        for comment in art.find_all(string=lambda t: isinstance(t, Comment)):
            comment_soup = BeautifulSoup(comment, "lxml")
            span = comment_soup.select_one("span")
            if span:
                pub_date = span.get_text(strip=True)
                break

        headlines.append({
            "headline": title,
            "pub_date": pub_date,
            "source":   "moneycontrol",
        })

    return headlines


def _scrape_mc_playwright(ticker_nse: str, company_name: str, mc_code: Optional[str]) -> List[Dict]:
    """
    Playwright fallback for Moneycontrol when requests/BS4 is blocked.
    Renders JavaScript and extracts headlines from the live DOM.
    """
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
    except ImportError:
        logger.error(
            "Playwright not installed. To enable: "
            "pip install playwright && playwright install chromium"
        )
        return []

    headlines = []
    slug = "".join(
        c if c.isalnum() or c == "-" else "-"
        for c in company_name.lower().replace(" ", "-").replace("&", "and")
    ).strip("-")

    urls_to_try = []
    if mc_code:
        urls_to_try.append(
            f"https://www.moneycontrol.com/company-article/{slug}/news/{mc_code}"
        )
    urls_to_try.append(
        f"https://www.moneycontrol.com/news/tags/{ticker_nse.lower()}/"
    )

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(user_agent=random.choice(USER_AGENTS))
        page = ctx.new_page()

        for url in urls_to_try:
            try:
                page.goto(url, timeout=30_000)
                page.wait_for_load_state("networkidle", timeout=15_000)
                html = page.content()
                headlines = _parse_mc_page(html)
                if headlines:
                    logger.info(f"Playwright MC: {len(headlines)} headlines for {ticker_nse}")
                    break
            except PWTimeout:
                logger.debug(f"Playwright timeout on {url}")
            except Exception as e:
                logger.debug(f"Playwright error for {ticker_nse}: {e}")

        browser.close()

    return headlines


def _primed_mc_session() -> requests.Session:
    """
    Returns a session pre-primed with a Moneycontrol homepage visit.
    MC serves a fuller page (with news list) when session cookies are set.
    """
    session = _build_session()
    try:
        session.get("https://www.moneycontrol.com", timeout=REQUEST_TIMEOUT)
        time.sleep(0.5)
    except Exception:
        pass
    return session


def fetch_moneycontrol_news(ticker_nse: str, company_name: str) -> List[Dict]:
    """
    Fetches Moneycontrol news for a given stock.
    Strategy:
      1. Prime session with homepage visit (MC requires cookies for full page)
      2. Try tag page: moneycontrol.com/news/tags/{ticker}.html
      3. If blocked (403/429) → fall back to Playwright
    Note: The AJAX company-code resolver (search.moneycontrol.com) is
    skipped because that subdomain has DNS issues; the tag page is reliable.
    """
    session   = _primed_mc_session()
    headlines = []
    mc_code   = None   # reserved for future use when AJAX subdomain is reachable

    # ── Tag page (primary approach — most reliable) ────────────────────────
    tag_url = f"https://www.moneycontrol.com/news/tags/{ticker_nse.lower()}.html"
    resp    = _safe_get(tag_url, session)

    if resp and resp.status_code == 200:
        headlines = _parse_mc_page(resp.text)

    elif resp and getattr(resp, "_is_blocked", False):
        logger.info(f"MC blocked for {ticker_nse} — switching to Playwright")
        return _scrape_mc_playwright(ticker_nse, company_name, mc_code)

    time.sleep(REQUEST_DELAY)
    return headlines


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.E — GOOGLE NEWS RSS (secondary source)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_google_news_rss(ticker_nse: str, company_name: str) -> List[Dict]:
    """
    Fetches news from Google News RSS using multiple search queries.
    Uses feedparser — no authentication needed, very reliable.
    """
    headlines = []
    queries = [
        f"{company_name} NSE India",
        f"{ticker_nse} stock earnings India",
    ]

    seen = set()
    for query in queries:
        encoded_q = requests.utils.quote(query)
        url = (
            f"https://news.google.com/rss/search"
            f"?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en"
        )
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:MAX_HEADLINES_PER_SOURCE]:
                title = entry.get("title", "").strip()
                if title and title not in seen:
                    seen.add(title)
                    headlines.append({
                        "headline": title,
                        "pub_date": entry.get("published", None),
                        "source":   "google_news_rss",
                    })
        except Exception as e:
            logger.debug(f"Google RSS error for {ticker_nse}: {e}")

        time.sleep(0.5)   # Google RSS is lenient but be polite

    return headlines


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.F — NSE ANNOUNCEMENTS API (tertiary source)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_nse_announcements(ticker_nse: str) -> List[Dict]:
    """
    Fetches corporate announcements from NSE's public REST API.
    NSE requires a Referer header — simulates a browser visit to nseindia.com.
    """
    headlines = []

    # Step 1: Prime the session with a home-page visit (NSE sets cookies this way)
    session = _build_session()
    session.headers.update({
        "Referer":    "https://www.nseindia.com/",
        "Origin":     "https://www.nseindia.com",
        "Host":       "www.nseindia.com",
    })

    # Prime cookies
    try:
        session.get("https://www.nseindia.com", timeout=REQUEST_TIMEOUT)
        time.sleep(1)
    except Exception:
        pass

    # Step 2: Fetch announcements
    url  = (
        f"https://www.nseindia.com/api/corp-announcements"
        f"?index=equities&symbol={ticker_nse}"
    )
    resp = _safe_get(url, session)

    if resp:
        try:
            data = resp.json()
            for item in data[:MAX_HEADLINES_PER_SOURCE]:
                subject  = item.get("subject", "") or item.get("desc", "")
                date_str = item.get("bcastDt", None) or item.get("an_dt", None)
                if subject:
                    headlines.append({
                        "headline": subject.strip(),
                        "pub_date": date_str,
                        "source":   "nse_announcements",
                    })
        except Exception as e:
            logger.debug(f"NSE API parse error for {ticker_nse}: {e}")

    # Also try nsepython if installed (optional enhancement)
    try:
        import nsepython as nse
        ann = nse.nse_eq(ticker_nse)
        # nsepython returns price data; announcements need separate call
        # Use it as a connectivity check only if above API fails
    except ImportError:
        pass
    except Exception:
        pass

    return headlines


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.G — NEWS ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_news_for_ticker(row: pd.Series) -> List[Dict]:
    """
    Fetches news for a single ticker from all 3 sources.
    Called in parallel via ThreadPoolExecutor.
    """
    ticker_nse   = row["ticker_nse"]
    ticker_yf    = row["ticker_yf"]
    company_name = row["company_name"]
    all_headlines = []

    # Source 1: Moneycontrol (primary)
    try:
        mc = fetch_moneycontrol_news(ticker_nse, company_name)
        all_headlines.extend([{**h, "ticker": ticker_yf} for h in mc])
    except Exception as e:
        logger.warning(f"MC error for {ticker_nse}: {e}")

    # Source 2: Google News RSS (always run for coverage)
    try:
        gn = fetch_google_news_rss(ticker_nse, company_name)
        all_headlines.extend([{**h, "ticker": ticker_yf} for h in gn])
    except Exception as e:
        logger.warning(f"Google RSS error for {ticker_nse}: {e}")

    # Source 3: NSE Announcements
    try:
        nse = fetch_nse_announcements(ticker_nse)
        all_headlines.extend([{**h, "ticker": ticker_yf} for h in nse])
    except Exception as e:
        logger.warning(f"NSE announcements error for {ticker_nse}: {e}")

    logger.info(f"{ticker_nse}: {len(all_headlines)} headlines collected")
    return all_headlines


def fetch_all_news(tickers_df: pd.DataFrame) -> pd.DataFrame:
    """
    Parallel news fetch for all tickers across all three sources.
    Deduplicates on (ticker, headline).
    Saves raw news to data/raw/news_raw.parquet.
    """
    cache_path = RAW_DIR / "news_raw.parquet"
    if cache_path.exists():
        logger.info("Loading cached raw news data.")
        return pd.read_parquet(cache_path)

    logger.info(f"Fetching news for {len(tickers_df)} tickers using {NEWS_FETCH_WORKERS} workers...")
    all_records = []

    with ThreadPoolExecutor(max_workers=NEWS_FETCH_WORKERS) as executor:
        futures = {
            executor.submit(_fetch_news_for_ticker, row): row["ticker_nse"]
            for _, row in tickers_df.iterrows()
        }
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                records = future.result()
                all_records.extend(records)
            except Exception as e:
                logger.error(f"News fetch failed entirely for {ticker}: {e}")

    news_df = pd.DataFrame(all_records)
    if news_df.empty:
        logger.warning("No news data collected.")
        return news_df

    news_df = (
        news_df
        .drop_duplicates(subset=["ticker", "headline"])
        .reset_index(drop=True)
    )
    news_df.to_parquet(cache_path, index=False)
    logger.info(f"Raw news saved: {news_df.shape} → {cache_path}")
    return news_df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.H — TIMESTAMP ALIGNMENT
# ══════════════════════════════════════════════════════════════════════════════

def _parse_pub_date(date_str) -> Optional[datetime]:
    """
    Attempts to parse a wide variety of date string formats
    (RSS/RFC-2822, ISO, Moneycontrol relative, NSE API) into a datetime object.

    Primary: email.utils.parsedate_to_datetime handles RFC 2822 including
    named TZs like GMT, UTC, EST — which Python strptime cannot.
    """
    import email.utils

    if not date_str or (isinstance(date_str, float) and np.isnan(date_str)):
        return None

    date_str = str(date_str).strip()

    # ── Attempt 1: RFC 2822 (RSS standard, handles GMT/UTC/+0530 etc.) ─────
    # e.g. "Mon, 04 Aug 2025 07:00:00 GMT"  or  "Mon, 04 Aug 2025 07:00:00 +0530"
    try:
        return email.utils.parsedate_to_datetime(date_str)
    except Exception:
        pass

    # ── Attempt 2: ISO 8601 variants ───────────────────────────────────────
    # Normalise: replace space-TZ like "2024-01-01T10:00:00 +0530" → "+0530"
    iso_str = date_str.replace(" +", "+").replace(" -", "-")
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]:
        try:
            return datetime.strptime(iso_str, fmt)
        except (ValueError, TypeError):
            continue

    # ── Attempt 3: Common Indian news formats ─────────────────────────────
    # Strip trailing timezone labels MC appends (IST, UTC, GMT)
    clean = date_str
    for tz_label in (" IST", " UTC", " GMT", " EST", " PST"):
        if clean.endswith(tz_label):
            clean = clean[: -len(tz_label)].strip()
            break

    for fmt in [
        "%B %d, %Y %I:%M %p",    # Moneycontrol: April 02, 2026 05:35 PM
        "%B %d, %Y %H:%M",       # April 02, 2026 17:35
        "%d %b %Y, %H:%M",       # 01 Jan 2024, 10:00
        "%d %b %Y %H:%M:%S",     # NSE: 01 Jan 2024 10:00:00
        "%d-%b-%Y %H:%M:%S",     # 01-Jan-2024 10:00:00
        "%d/%m/%Y %H:%M:%S",
        "%d %b %Y",
        "%b %d, %Y",
        "%B %d, %Y",
    ]:
        # Try cleaned string (TZ label stripped) first, then original
        for s in (clean, date_str):
            try:
                return datetime.strptime(s, fmt)
            except (ValueError, TypeError):
                continue

    # ── Attempt 4: Relative dates ("2 hours ago", "3 days ago") ──────────
    lower  = date_str.lower()
    now    = datetime.now(IST)
    digits = "".join(filter(str.isdigit, lower))
    n      = int(digits) if digits else 1

    if "hour"      in lower: return now - timedelta(hours=n)
    if "day"       in lower: return now - timedelta(days=n)
    if "min"       in lower: return now - timedelta(minutes=n)
    if "week"      in lower: return now - timedelta(weeks=n)
    if "month"     in lower: return now - timedelta(days=n * 30)
    if "yesterday" in lower: return now - timedelta(days=1)

    logger.debug(f"Could not parse date: {date_str!r}")
    return None


def align_to_trading_session(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns each headline to its correct NSE trading date:
      - Published before market close (15:30 IST) on a weekday → same trading day
      - Published after market close or on a weekend/holiday → next trading day

    Uses pandas_market_calendars (NSE calendar) if available;
    falls back to business days (weekdays) otherwise.
    """
    # Build NSE trading day set
    try:
        import pandas_market_calendars as mcal
        nse_cal  = mcal.get_calendar("NSE")
        schedule = nse_cal.schedule(start_date=START_DATE, end_date=END_DATE)
        trading_days = set(schedule.index.date)
        logger.info(f"NSE calendar loaded: {len(trading_days)} trading days")
    except Exception:
        logger.warning("pandas_market_calendars unavailable — using weekdays as trading days.")
        trading_days = set(
            d.date() for d in pd.bdate_range(start=START_DATE, end=END_DATE)
        )

    end_date_obj     = datetime.strptime(END_DATE, "%Y-%m-%d").date()
    market_close_t   = datetime.strptime(
        f"{MARKET_CLOSE_HOUR}:{MARKET_CLOSE_MIN:02d}", "%H:%M"
    ).time()

    def get_trading_date(pub_dt: Optional[datetime]) -> Optional[datetime]:
        if pub_dt is None:
            return None
        # Localise to IST
        if pub_dt.tzinfo is None:
            pub_dt = IST.localize(pub_dt)
        else:
            pub_dt = pub_dt.astimezone(IST)

        d = pub_dt.date()
        t = pub_dt.time()

        # After market close or weekend → push to next calendar day
        if t > market_close_t or d.weekday() >= 5:
            d += timedelta(days=1)

        # Walk forward until we land on a trading day
        safety = 0
        while d not in trading_days:
            d += timedelta(days=1)
            safety += 1
            if d > end_date_obj or safety > 14:
                return None

        return datetime.combine(d, datetime.min.time())

    news_df = news_df.copy()
    news_df["parsed_dt"]    = news_df["pub_date"].apply(_parse_pub_date)
    news_df["trading_date"] = news_df["parsed_dt"].apply(get_trading_date)

    before = len(news_df)
    news_df = news_df.dropna(subset=["trading_date"]).reset_index(drop=True)
    logger.info(
        f"Timestamp alignment: {before} → {len(news_df)} rows "
        f"(dropped {before - len(news_df)} with unparseable dates)"
    )
    return news_df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.I — MERGE PRICE + NEWS
# ══════════════════════════════════════════════════════════════════════════════

def merge_price_and_news(price_df: pd.DataFrame, news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Inner-joins price data and news on (ticker, trading_date = price date).

    Final columns:
        date, ticker, headline, source, price_open, price_high, price_low,
        price_close, volume, next_day_return
    """
    price_df = price_df.copy()
    news_df  = news_df.copy()

    price_df["date"]         = pd.to_datetime(price_df["date"])
    news_df["trading_date"]  = pd.to_datetime(news_df["trading_date"])

    merged = news_df.merge(
        price_df[[
            "date", "ticker", "price_open", "price_high",
            "price_low", "price_close", "volume", "next_day_return"
        ]],
        left_on=["trading_date", "ticker"],
        right_on=["date", "ticker"],
        how="inner",
    )

    # Clean up duplicate date column from merge
    merged = (
        merged
        .drop(columns=["date"])
        .rename(columns={"trading_date": "date"})
        .dropna(subset=["price_close"])
        .reset_index(drop=True)
    )

    out_path = RAW_DIR / "merged_data.parquet"
    merged.to_parquet(out_path, index=False)
    logger.info(f"Merged dataset: {merged.shape} → {out_path}")
    return merged


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1.J — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_data_ingestion() -> pd.DataFrame:
    """
    Runs the full Module 1 pipeline end-to-end.

    Steps:
      1. Fetch ticker universe (NIFTY200 + Midcap100)
      2. Download price data (yfinance, 2 years)
      3. Fetch news (Moneycontrol + Google RSS + NSE)
      4. Align news timestamps to trading sessions
      5. Merge price + news
      6. Save to data/raw/merged_data.parquet

    Returns
    -------
    Merged DataFrame ready for Module 2 (Sentiment Engine)
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 1 — DATA INGESTION")
    logger.info("=" * 65)

    # ── Step 1: Ticker universe ───────────────────────────────────────────
    logger.info("\n[1/4] Fetching ticker universe...")
    tickers_df = get_ticker_universe()
    logger.info(f"      {len(tickers_df)} unique stocks loaded")

    # ── Step 2: Price data ────────────────────────────────────────────────
    logger.info("\n[2/4] Downloading price history...")
    price_df = download_price_data(tickers_df["ticker_yf"].tolist())
    logger.info(f"      {price_df['ticker'].nunique()} tickers, {len(price_df):,} rows")

    # ── Step 3: News data ─────────────────────────────────────────────────
    logger.info("\n[3/4] Fetching news headlines...")
    news_df = fetch_all_news(tickers_df)
    logger.info(f"      {len(news_df):,} raw headlines collected")
    news_df = align_to_trading_session(news_df)
    logger.info(f"      {len(news_df):,} headlines after timestamp alignment")

    # ── Step 4: Merge ─────────────────────────────────────────────────────
    logger.info("\n[4/4] Merging price data + news...")
    merged_df = merge_price_and_news(price_df, news_df)

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("MODULE 1 COMPLETE")
    logger.info(f"  Rows      : {len(merged_df):,}")
    logger.info(f"  Tickers   : {merged_df['ticker'].nunique()}")
    logger.info(f"  Date range: {merged_df['date'].min()} → {merged_df['date'].max()}")
    logger.info(f"  Sources   : {merged_df['source'].value_counts().to_dict()}")
    logger.info("=" * 65)

    return merged_df


# ── Run directly ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = run_data_ingestion()
    print("\nSample output:")
    print(df[["date", "ticker", "source", "headline", "price_close", "next_day_return"]].head(10))
    print(f"\nShape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
