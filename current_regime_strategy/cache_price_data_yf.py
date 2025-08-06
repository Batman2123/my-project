import os
import time
import pandas as pd
import yfinance as yf
import random
from datetime import datetime, timedelta
import requests

# Configuration
START_DATE = "2015-01-01"  # 10 years of data
END_DATE = "2025-01-01"
OUTPUT_DIR = "data_cache"
BATCH_SIZE = 25  # Download in smaller batches to avoid rate limits
DELAY_BETWEEN_BATCHES = 10  # Seconds between batches
DELAY_BETWEEN_STOCKS = 0.5  # Seconds between individual stocks
MAX_RETRIES = 3
BACKUP_DELAY = 30  # Longer delay if we hit rate limits

# Comprehensive list of 500+ stocks across sectors
STOCK_UNIVERSE = [
    # Technology (100 stocks)
    'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA', 'AVGO', 'ORCL',
    'CRM', 'ADBE', 'CSCO', 'INTC', 'AMD', 'NOW', 'QCOM', 'TXN', 'ADI', 'LRCX',
    'CDNS', 'ADSK', 'FTNT', 'AMAT', 'KLAC', 'MRVL', 'SNPS', 'NXPI', 'MCHP', 'ON',
    'ANET', 'TEAM', 'WDAY', 'ZM', 'CRWD', 'OKTA', 'SPLK', 'DOCU', 'ZS', 'DDOG',
    'SNOW', 'MDB', 'NET', 'PLTR', 'RBLX', 'U', 'PATH', 'GTLB', 'S', 'BILL',
    'CZR', 'PINS', 'TWLO', 'UBER', 'LYFT', 'ABNB', 'DASH', 'SQ', 'PYPL', 'SHOP',
    'SPOT', 'ROKU', 'NFLX', 'PTON', 'ZOOM', 'DOCN', 'FSLY', 'ESTC', 'ELASTIC', 'VEEV',
    'PANW', 'CYBR', 'FEYE', 'VRNS', 'TENB', 'RPD', 'QLYS', 'SAIL', 'PING', 'MTCH',
    'BMBL', 'SNAP', 'TWTR', 'FB', 'GOOG', 'MSFT', 'AAPL', 'AMZN', 'NFLX', 'GOOGL',
    'TSLA', 'NVDA', 'AMD', 'INTC', 'QCOM', 'AVGO', 'ORCL', 'CRM', 'ADBE', 'CSCO',
    
    # Healthcare & Biotech (75 stocks)
    'UNH', 'JNJ', 'PFE', 'ABT', 'LLY', 'TMO', 'DHR', 'MDT', 'AMGN', 'GILD',
    'REGN', 'VRTX', 'ISRG', 'SYK', 'EW', 'IDXX', 'ZTS', 'CI', 'HUM', 'ANTM',
    'CVS', 'WBA', 'BAX', 'BDX', 'BSX', 'DXCM', 'ILMN', 'BIIB', 'CELG', 'MYL',
    'MRNA', 'BNTX', 'PFE', 'JNJ', 'GILD', 'REGN', 'VRTX', 'BIIB', 'AMGN', 'CELG',
    'BMRN', 'ALXN', 'INCY', 'TECB', 'SRPT', 'RARE', 'FOLD', 'BLUE', 'EDIT', 'CRSP',
    'NTLA', 'BEAM', 'VERV', 'PACB', 'NVTA', 'TWIST', 'CDNA', 'FATE', 'CRBU', 'SGMO',
    'QURE', 'RGNX', 'SAGE', 'IONS', 'ACAD', 'HALO', 'ARVN', 'ARWR', 'MDGL', 'PTCT',
    'BOLD', 'ALNY', 'MYGN', 'EXAS', 'VEEV',
    
    # Financial Services (75 stocks)
    'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'AXP', 'USB', 'PNC', 'TFC',
    'COF', 'SCHW', 'BLK', 'SPGI', 'ICE', 'CME', 'MCO', 'AON', 'MMC', 'AJG',
    'BRK-B', 'BRK-A', 'V', 'MA', 'PYPL', 'SQ', 'FIS', 'FISV', 'ADP', 'PAYX',
    'TRV', 'ALL', 'CB', 'PGR', 'AFL', 'MET', 'PRU', 'AIG', 'HIG', 'CNA',
    'WRB', 'CINF', 'RLI', 'AFG', 'Y', 'EEFT', 'WU', 'DFS', 'SYF', 'ALLY',
    'RF', 'KEY', 'FITB', 'HBAN', 'CFG', 'MTB', 'STI', 'ZION', 'CMA', 'PBCT',
    'SIVB', 'EWBC', 'SBNY', 'PACW', 'WAL', 'CIT', 'FCNCA', 'ONB', 'UMBF', 'CBSH',
    'IBOC', 'FFIN', 'WAFD', 'BANF', 'TRMK',
    
    # Consumer & Retail (60 stocks)
    'WMT', 'HD', 'MCD', 'NKE', 'COST', 'LOW', 'TGT', 'SBUX', 'TJX', 'DIS',
    'AMZN', 'BKNG', 'MAR', 'HLT', 'MGM', 'LVS', 'WYNN', 'CZR', 'NCLH', 'RCL',
    'CCL', 'UAL', 'DAL', 'AAL', 'LUV', 'JBLU', 'ALK', 'SAVE', 'HA', 'MESA',
    'F', 'GM', 'TSLA', 'NIO', 'XPEV', 'LI', 'LCID', 'RIVN', 'FSR', 'NKLA',
    'GOEV', 'RIDE', 'WKHS', 'HYLN', 'QS', 'CHPT', 'BLNK', 'PLUG', 'FCEL', 'BE',
    'YUM', 'CMG', 'QSR', 'DPZ', 'PZZA', 'CAKE', 'TXRH', 'SHAK', 'WING', 'DENN',
    
    # Industrial & Materials (60 stocks)
    'CAT', 'DE', 'UNP', 'UPS', 'RTX', 'HON', 'ETN', 'APD', 'ECL', 'CTAS',
    'EMR', 'GE', 'MMM', 'LMT', 'BA', 'NOC', 'GD', 'TDG', 'HWM', 'LDOS',
    'ITT', 'PH', 'ROK', 'XYL', 'IEX', 'FTV', 'FAST', 'PCAR', 'CHRW', 'ODFL',
    'EXPD', 'JBHT', 'KNX', 'LSTR', 'ARCB', 'SAIA', 'YELL', 'CVLG', 'WERN', 'HTLD',
    'LIN', 'APD', 'ECL', 'SHW', 'RPM', 'PPG', 'EMN', 'CE', 'FMC', 'CF',
    'MOS', 'NTR', 'ALB', 'FMC', 'LYB', 'DOW', 'DD', 'IFF', 'VMC', 'MLM',
    
    # Energy & Utilities (50 stocks)
    'XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PXD', 'FANG', 'MPC', 'VLO', 'PSX',
    'KMI', 'OKE', 'WMB', 'EPD', 'ET', 'MPLX', 'PAA', 'EQT', 'AR', 'DVN',
    'MRO', 'APA', 'HES', 'BKR', 'HAL', 'NOV', 'FTI', 'CHK', 'CLR', 'MTDR',
    'NEE', 'SO', 'DUK', 'AEP', 'EXC', 'XEL', 'SRE', 'PEG', 'ED', 'FE',
    'ETR', 'ES', 'AWK', 'ATO', 'CMS', 'CNP', 'NI', 'LNT', 'EVRG', 'PNW',
    
    # Consumer Staples (40 stocks)
    'PG', 'KO', 'PEP', 'WMT', 'COST', 'MO', 'PM', 'CL', 'KMB', 'GIS',
    'K', 'CPB', 'CAG', 'SJM', 'HSY', 'MDLZ', 'MNST', 'KHC', 'TSN', 'HRL',
    'BF-B', 'STZ', 'TAP', 'DEO', 'COKE', 'KDP', 'DPS', 'FIZZ', 'CELH', 'RMBS',
    'EL', 'AVP', 'CLX', 'CHD', 'COTY', 'IFF', 'FLO', 'UL', 'PEP', 'COST',
    
    # REITs & Real Estate (30 stocks)
    'PLD', 'AMT', 'CCI', 'EQIX', 'WELL', 'SPG', 'PSA', 'DLR', 'BXP', 'VTR',
    'SBAC', 'EXR', 'AVB', 'EQR', 'UDR', 'CPT', 'MAA', 'ESS', 'AIV', 'BRG',
    'HST', 'SLG', 'VNO', 'BDN', 'HIW', 'ARE', 'LDOS', 'FRT', 'REG', 'KIM',
    
    # Communication Services (25 stocks)
    'GOOGL', 'META', 'NFLX', 'DIS', 'CMCSA', 'VZ', 'T', 'CHTR', 'TMUS', 'DISH',
    'FOXA', 'FOX', 'PARA', 'WBD', 'NWSA', 'NWS', 'NYT', 'SPOT', 'ROKU', 'PINS',
    'SNAP', 'TWTR', 'MTCH', 'BMBL', 'ZM'
]

def clean_ticker_list(tickers):
    """Remove duplicates and invalid tickers"""
    # Remove duplicates while preserving order
    seen = set()
    cleaned = []
    for ticker in tickers:
        if ticker not in seen:
            seen.add(ticker)
            cleaned.append(ticker)
    return cleaned

def check_rate_limit():
    """Simple rate limit check"""
    try:
        # Try a simple request to see if we're being rate limited
        test_ticker = yf.Ticker("AAPL")
        info = test_ticker.info
        return True
    except Exception as e:
        if "401" in str(e) or "429" in str(e):
            return False
        return True

def download_with_retry(ticker, start_date, end_date, max_retries=3):
    """Download stock data with retry logic and rate limit handling"""
    for attempt in range(max_retries):
        try:
            print(f"  Downloading {ticker} (attempt {attempt+1}/{max_retries})...")
            
            # Check if we're being rate limited
            if not check_rate_limit():
                print(f"  Rate limit detected, waiting {BACKUP_DELAY} seconds...")
                time.sleep(BACKUP_DELAY)
            
            # Download data
            df = yf.download(
                ticker, 
                start=start_date, 
                end=end_date,
                progress=False,
                auto_adjust=True,  # Get adjusted prices
                prepost=True,      # Include pre/post market
                threads=False      # Disable threading to avoid issues
            )
            
            if df.empty:
                raise ValueError("Empty dataframe returned")
            
            # Validate data quality
            if len(df) < 100:  # Need at least 100 trading days
                raise ValueError(f"Insufficient data: only {len(df)} rows")
            
            # Check for required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            return df
            
        except Exception as e:
            print(f"    Error on attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                # Progressive backoff
                wait_time = (attempt + 1) * 2
                print(f"    Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"    Failed after {max_retries} attempts")
                return None
    
    return None

def main():
    """Main caching function"""
    # Clean up ticker list
    stocks = clean_ticker_list(STOCK_UNIVERSE)
    print(f"Preparing to cache {len(stocks)} unique stocks")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Batch size: {BATCH_SIZE}, Delay between batches: {DELAY_BETWEEN_BATCHES}s")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Track progress
    success_count = 0
    failure_count = 0
    already_cached = 0
    failed_tickers = []
    
    # Process in batches
    total_batches = (len(stocks) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, len(stocks))
        batch_stocks = stocks[start_idx:end_idx]
        
        print(f"\n{'='*60}")
        print(f"BATCH {batch_idx + 1}/{total_batches}: Processing {len(batch_stocks)} stocks")
        print(f"Stocks: {', '.join(batch_stocks)}")
        print(f"{'='*60}")
        
        for ticker in batch_stocks:
            filepath = os.path.join(OUTPUT_DIR, f"{ticker}.parquet")
            
            if os.path.exists(filepath):
                try:
                    # Verify existing file
                    existing_df = pd.read_parquet(filepath)
                    if len(existing_df) > 100:  # Valid file
                        print(f"✓ {ticker} already cached ({len(existing_df)} rows)")
                        already_cached += 1
                        continue
                    else:
                        print(f"⚠ {ticker} cache invalid, re-downloading...")
                        os.remove(filepath)
                except Exception:
                    print(f"⚠ {ticker} cache corrupted, re-downloading...")
                    try:
                        os.remove(filepath)
                    except:
                        pass
            
            # Download new data
            df = download_with_retry(ticker, START_DATE, END_DATE)
            
            if df is not None:
                try:
                    df.to_parquet(filepath)
                    print(f"✓ Saved {ticker}: {len(df)} rows")
                    success_count += 1
                except Exception as e:
                    print(f"✗ Failed to save {ticker}: {e}")
                    failure_count += 1
                    failed_tickers.append(ticker)
            else:
                print(f"✗ Failed to download {ticker}")
                failure_count += 1
                failed_tickers.append(ticker)
            
            # Small delay between stocks
            time.sleep(DELAY_BETWEEN_STOCKS)
        
        # Delay between batches (except for the last one)
        if batch_idx < total_batches - 1:
            print(f"\nBatch {batch_idx + 1} complete. Waiting {DELAY_BETWEEN_BATCHES} seconds...")
            time.sleep(DELAY_BETWEEN_BATCHES)
    
    # Final summary
    print(f"\n{'='*60}")
    print("CACHING COMPLETE")
    print(f"{'='*60}")
    print(f"✓ Successfully cached: {success_count} stocks")
    print(f"📁 Already cached: {already_cached} stocks")
    print(f"✗ Failed downloads: {failure_count} stocks")
    print(f"📊 Total processed: {success_count + already_cached + failure_count} stocks")
    
    if failed_tickers:
        print(f"\nFailed tickers ({len(failed_tickers)}):")
        for i in range(0, len(failed_tickers), 10):
            batch = failed_tickers[i:i+10]
            print(f"  {', '.join(batch)}")
    
    print(f"\nData saved in: {os.path.abspath(OUTPUT_DIR)}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    
    # Verify cache integrity
    print(f"\nVerifying cache integrity...")
    valid_files = 0
    for ticker in stocks:
        filepath = os.path.join(OUTPUT_DIR, f"{ticker}.parquet")
        if os.path.exists(filepath):
            try:
                df = pd.read_parquet(filepath)
                if len(df) > 100:
                    valid_files += 1
            except:
                pass
    
    print(f"✓ {valid_files} valid cache files out of {len(stocks)} total stocks")
    print(f"Cache success rate: {valid_files/len(stocks)*100:.1f}%")

if __name__ == "__main__":
    print("Enhanced Stock Data Cacher")
    print("=" * 60)
    print(f"Target: {len(clean_ticker_list(STOCK_UNIVERSE))} stocks")
    print(f"Period: {START_DATE} to {END_DATE} (10 years)")
    print(f"Estimated time: {len(clean_ticker_list(STOCK_UNIVERSE)) * 2 / 60:.1f} minutes")
    print("=" * 60)
    
    response = input("Proceed with caching? (y/n): ")
    if response.lower() in ['y', 'yes']:
        start_time = time.time()
        main()
        end_time = time.time()
        print(f"\nTotal execution time: {(end_time - start_time)/60:.1f} minutes")
    else:
        print("Caching cancelled.")