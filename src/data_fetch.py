import yfinance as yf
import pandas as pd

def fetch_stock(ticker: str, start: str = None, end: str = None, period: str = None) -> pd.DataFrame:
    """
    Fetch stock data using yfinance.

    Parameters:
        ticker (str): Stock ticker symbol.
        start (str): Start date (YYYY-MM-DD) for historical data.
        end (str): End date (YYYY-MM-DD) for historical data.
        period (str): Optional time period (e.g., '1mo').

    Returns:
        pd.DataFrame: Stock OHLCV data.
    """
    try:
        # If user provides start & end → use them
        if start and end:
            data = yf.download(ticker, start=start, end=end)

        # Else fallback to period (1 month default)
        else:
            data = yf.download(ticker, period=period or "1mo")

        data.reset_index(inplace=True)
        return data

    except Exception as e:
        print("Error fetching data:", e)
        return pd.DataFrame()
