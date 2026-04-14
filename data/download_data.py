"""
Download market data from FRED and Yahoo Finance for MacroRisk-Agent.

FRED series:
    DGS2        – 2-Year Treasury Constant Maturity Rate
    DGS10       – 10-Year Treasury Constant Maturity Rate
    BAMLH0A0HYM2 – ICE BofA US High Yield Index Option-Adjusted Spread
    DEXUSEU     – USD/EUR Exchange Rate
    VIXCLS      – CBOE Volatility Index (VIX)

Yahoo Finance tickers:
    SPY, QQQ, IEF, HYG, GLD, USO
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pandas_datareader.data as pdr
import yfinance as yf

logger = logging.getLogger(__name__)

DEFAULT_START = "2007-01-01"
DEFAULT_END = "2024-12-31"

FRED_SERIES = ["DGS2", "DGS10", "BAMLH0A0HYM2", "DEXUSEU", "VIXCLS"]
YF_TICKERS = ["SPY", "QQQ", "IEF", "HYG", "GLD", "USO"]

RAW_DIR = Path(__file__).resolve().parent / "raw"


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def download_fred(
    series: list[str],
    start: str,
    end: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Fetch FRED series via pandas-datareader and persist each as CSV."""
    frames: dict[str, pd.Series] = {}
    for sid in series:
        logger.info("Downloading FRED series %s …", sid)
        try:
            df = pdr.DataReader(sid, "fred", start, end)
            csv_path = out_dir / f"fred_{sid}.csv"
            df.to_csv(csv_path)
            logger.info("  ✓ saved %s (%d rows)", csv_path.name, len(df))
            frames[sid] = df.iloc[:, 0]
        except Exception:
            logger.exception("  ✗ failed to download %s", sid)
    if not frames:
        logger.warning("No FRED data was downloaded.")
        return pd.DataFrame()
    combined = pd.DataFrame(frames)
    combined.index.name = "date"
    combined.to_csv(out_dir / "fred_combined.csv")
    logger.info("Combined FRED data → fred_combined.csv (%d rows)", len(combined))
    return combined


def download_yahoo(
    tickers: list[str],
    start: str,
    end: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Fetch daily adjusted-close prices from Yahoo Finance."""
    frames: dict[str, pd.Series] = {}
    for ticker in tickers:
        logger.info("Downloading Yahoo Finance ticker %s …", ticker)
        try:
            obj = yf.Ticker(ticker)
            hist = obj.history(start=start, end=end, auto_adjust=True)
            if hist.empty:
                logger.warning("  ⚠ no data returned for %s", ticker)
                continue
            csv_path = out_dir / f"yf_{ticker}.csv"
            hist.to_csv(csv_path)
            logger.info("  ✓ saved %s (%d rows)", csv_path.name, len(hist))
            frames[ticker] = hist["Close"].rename(ticker)
        except Exception:
            logger.exception("  ✗ failed to download %s", ticker)
    if not frames:
        logger.warning("No Yahoo Finance data was downloaded.")
        return pd.DataFrame()
    combined = pd.DataFrame(frames)
    combined.index.name = "date"
    combined.to_csv(out_dir / "yf_combined.csv")
    logger.info("Combined YF data → yf_combined.csv (%d rows)", len(combined))
    return combined


def main(start: str = DEFAULT_START, end: str = DEFAULT_END, verbose: bool = False) -> None:
    _setup_logging(verbose)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(
        "MacroRisk-Agent data download  [%s → %s]  output → %s",
        start, end, RAW_DIR,
    )

    download_fred(FRED_SERIES, start, end, RAW_DIR)
    download_yahoo(YF_TICKERS, start, end, RAW_DIR)

    logger.info("All downloads complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download market data for MacroRisk-Agent")
    parser.add_argument("--start", default=DEFAULT_START, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=DEFAULT_END, help="End date YYYY-MM-DD")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args()
    main(start=args.start, end=args.end, verbose=args.verbose)
