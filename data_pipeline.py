import os
import json
import pandas as pd
import yfinance as yf
from datetime import datetime

class DataPipeline:
    def __init__(self, config_path="katilim_hisseleri.json", data_dir="data"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.config_path = (
            config_path if os.path.isabs(config_path)
            else os.path.join(base_dir, config_path)
        )
        self.data_dir = (
            data_dir if os.path.isabs(data_dir)
            else os.path.join(base_dir, data_dir)
        )
        os.makedirs(self.data_dir, exist_ok=True)
        self.symbols = self.load_symbols()

    def load_symbols(self):
        if not os.path.exists(self.config_path):
            # Fallback default symbols
            default_symbols = ["BIMAS.IS", "ASELS.IS", "KONTR.IS", "ASTOR.IS", "YEOTK.IS"]
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(default_symbols, f, indent=2)
            return default_symbols
        
        with open(self.config_path, "r", encoding="utf-8") as f:
            symbols = json.load(f)

        if not isinstance(symbols, list) or not symbols:
            raise ValueError("Stock configuration must be a non-empty JSON list.")

        normalized = []
        seen = set()
        for symbol in symbols:
            clean = str(symbol).upper().strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            normalized.append(clean)
        return normalized

    def fetch_stock_data(self, symbol, period="1y", interval="1d"):
        """
        Fetches stock data using yfinance
        """
        print(f"Fetching data for {symbol} (period={period})...")
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            if df.empty:
                print(f"Warning: No data returned for {symbol}")
                return None
            return df
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None

    def clean_data(self, df):
        """
        Cleans and formats data for Kronos AI.
        Kronos expects lowercase column names: open, high, low, close, volume.
        """
        if df is None or df.empty:
            return None
            
        # Select OHLCV columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        # Check if all required columns exist
        if not all(col in df.columns for col in required_cols):
            print(f"Warning: DataFrame missing required columns. Available columns: {list(df.columns)}")
            return None
            
        df_clean = df[required_cols].copy()
        df_clean.columns = ['open', 'high', 'low', 'close', 'volume']
        
        # Drop any NaN values
        df_clean = df_clean.dropna()
        
        # Ensure correct data types
        for col in ['open', 'high', 'low', 'close']:
            df_clean[col] = df_clean[col].astype(float)
        df_clean['volume'] = df_clean['volume'].astype(int)
        
        return df_clean

    def save_to_csv(self, symbol, df):
        """
        Saves the DataFrame to a CSV file in data_dir
        """
        filename = f"{symbol.split('.')[0].lower()}_data.csv"
        filepath = os.path.join(self.data_dir, filename)
        df.to_csv(filepath)
        print(f"Saved {len(df)} rows for {symbol} to {filepath}")
        return filepath

    def run_pipeline(self, period="5y"):
        """
        Runs the download pipeline for all symbols in the list
        """
        results = {}
        for symbol in self.symbols:
            raw_df = self.fetch_stock_data(symbol, period=period)
            cleaned_df = self.clean_data(raw_df)
            if cleaned_df is not None:
                path = self.save_to_csv(symbol, cleaned_df)
                results[symbol] = {
                    "status": "success",
                    "rows": len(cleaned_df),
                    "file": path
                }
            else:
                results[symbol] = {
                    "status": "failed",
                    "reason": "fetch or clean error"
                }
        
        print("\nPipeline execution summary:")
        for sym, res in results.items():
            print(f"  {sym}: {res['status']} ({res.get('rows', 0)} rows)")
            
        return results

if __name__ == "__main__":
    # Test run the pipeline
    pipeline = DataPipeline()
    pipeline.run_pipeline(period="5y")
