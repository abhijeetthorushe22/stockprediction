"""
Batch training script for multiple stock tickers
"""

import sys
import os
from train import train_model
from config import Config

def train_multiple_stocks(tickers=None):
    """
    Train models for multiple stock tickers.
    
    Args:
        tickers (list): List of stock ticker symbols. If None, uses popular stocks from config.
    """
    if tickers is None:
        # Use popular stocks from config
        tickers = [stock["ticker"] for stock in Config.POPULAR_STOCKS]
    
    print(f"Training models for {len(tickers)} stocks: {', '.join(tickers)}")
    print("=" * 60)
    
    results = []
    failed = []
    
    for i, ticker in enumerate(tickers, 1):
        print(f"\n[{i}/{len(tickers)}] Training model for {ticker}...")
        print("-" * 60)
        
        try:
            train_model(ticker=ticker, save_model=True)
            results.append({"ticker": ticker, "status": "success"})
            print(f"[OK] Successfully trained model for {ticker}")
        except Exception as e:
            print(f"[ERROR] Failed to train model for {ticker}: {str(e)}")
            failed.append({"ticker": ticker, "error": str(e)})
        
        print("-" * 60)
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Total stocks: {len(tickers)}")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failed)}")
    
    if results:
        print("\n[SUCCESS] Successfully trained:")
        for r in results:
            print(f"  - {r['ticker']}")
    
    if failed:
        print("\n[FAILED] Failed to train:")
        for f in failed:
            print(f"  - {f['ticker']}: {f['error']}")
    
    return results, failed


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Train specific tickers provided as command line arguments
        tickers = [ticker.upper() for ticker in sys.argv[1:]]
        train_multiple_stocks(tickers)
    else:
        # Train all popular stocks
        print("No tickers specified. Training all popular stocks...")
        print("You can specify tickers: python train_batch.py AAPL GOOGL MSFT")
        train_multiple_stocks()

