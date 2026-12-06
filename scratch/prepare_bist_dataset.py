import os
import json
import pandas as pd
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Proje kök dizini (scratch'in bir üst klasörü)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SYMBOL_CONFIG = os.path.join(PROJECT_ROOT, "katilim_hisseleri.json")
KRONOS_DATA_DIR = os.path.join(PROJECT_ROOT, "Kronos", "finetune_csv", "data")
os.makedirs(KRONOS_DATA_DIR, exist_ok=True)

def merge_bist_data():
    print("=== BIST VERİ BİRLEŞTİRME VE TEMİZLEME MOTORU ===")
    
    if not os.path.exists(DATA_DIR):
        print(f"Hata: Dizin bulunamadı: {DATA_DIR}")
        return
        
    with open(SYMBOL_CONFIG, "r", encoding="utf-8") as f:
        allowed_symbols = {
            str(symbol).upper().strip().split(".")[0]
            for symbol in json.load(f)
        }

    csv_files = [
        f for f in os.listdir(DATA_DIR)
        if f.endswith("_data.csv")
        and f.split('_')[0].upper() in allowed_symbols
    ]
    print(f"Okunacak dosya sayısı: {len(csv_files)}")
    
    all_dfs = []
    
    for filename in csv_files:
        symbol = filename.split('_')[0].upper()
        filepath = os.path.join(DATA_DIR, filename)
        
        try:
            df = pd.read_csv(filepath)
            df.columns = [c.lower() for c in df.columns]
            
            # Sütun adı düzeltmeleri
            date_col = 'date' if 'date' in df.columns else ('timestamps' if 'timestamps' in df.columns else df.columns[0])
            
            # Kronos'un beklediği standart sütunlar
            # symbol, timestamps, open, high, low, close, volume, amount
            df_cleaned = pd.DataFrame(index=df.index)
            df_cleaned['symbol'] = symbol
            df_cleaned['timestamps'] = pd.to_datetime(df[date_col]).dt.strftime('%Y-%m-%d %H:%M:%S')
            df_cleaned['open'] = df['open'].astype(float)
            df_cleaned['high'] = df['high'].astype(float)
            df_cleaned['low'] = df['low'].astype(float)
            df_cleaned['close'] = df['close'].astype(float)
            df_cleaned['volume'] = df['volume'].astype(int)

            # Veri saglayicinin bolunme/temettu duzeltmeleri bazen cok az sayida
            # satirda OHLC araligini bozabiliyor. Mumun gercek araligini korumak
            # icin high/low degerlerini dort fiyat sutununun dis sinirlarina cek.
            price_cols = ['open', 'high', 'low', 'close']
            df_cleaned['high'] = df_cleaned[price_cols].max(axis=1)
            df_cleaned['low'] = df_cleaned[price_cols].min(axis=1)
            
            # Yfinance 'amount' (toplam işlem hacmi TL karşılığı) vermediği için
            # amount = volume * close olarak yaklaşık hesaplıyoruz.
            df_cleaned['amount'] = (df_cleaned['volume'] * df_cleaned['close']).astype(float)
            
            all_dfs.append(df_cleaned)
            
        except Exception as e:
            print(f"HATA: {symbol} dosyası okunurken hata oluştu: {e}")
            
    if not all_dfs:
        print("Birleştirilecek veri bulunamadı.")
        return
        
    # Hepsini dikey olarak birleştir
    merged_df = pd.concat(all_dfs, ignore_index=True)
    
    # Her hisse kendi zaman serisi olarak kalmalıdır. Yalnızca tarihe göre
    # sıralamak farklı hisseleri aynı seri içinde birbirine bağlar.
    merged_df = merged_df.sort_values(['symbol', 'timestamps']).reset_index(drop=True)
    
    # NaN değerleri temizle
    merged_df = merged_df.dropna()

    if merged_df.empty:
        raise ValueError("Temizleme sonrasında eğitim verisi boş kaldı.")
    
    output_path = os.path.join(KRONOS_DATA_DIR, "katilim_grouped_v2.csv")
    merged_df.to_csv(output_path, index=False)
    
    print("\n" + "="*50)
    print("=== BİRLEŞTİRME BAŞARIYLA TAMAMLANDI ===")
    print("="*50)
    print(f"Toplam Satır Sayısı: {len(merged_df)}")
    print(f"Toplam Hisse Sayısı: {merged_df['symbol'].nunique()}")
    print(f"Başlangıç Tarihi: {merged_df['timestamps'].min()}")
    print(f"Bitiş Tarihi: {merged_df['timestamps'].max()}")
    print(f"Kaydedilen Konum: {output_path}")
    print("="*50)

if __name__ == "__main__":
    merge_bist_data()
