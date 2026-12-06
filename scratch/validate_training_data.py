import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "Kronos"
    / "finetune_csv"
    / "data"
    / "katilim_grouped_v2.csv"
)
DEFAULT_SYMBOL_PATH = PROJECT_ROOT / "katilim_hisseleri.json"
DEFAULT_MANIFEST_PATH = DEFAULT_DATA_PATH.with_name(
    "katilim_grouped_v2_manifest.json"
)

FEATURE_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


def sample_count(length, lookback, predict):
    window = lookback + predict + 1
    return max(0, length - window + 1)


def validate(data_path, symbol_path, manifest_path, lookback, predict):
    with symbol_path.open("r", encoding="utf-8") as handle:
        allowed_symbols = {
            str(symbol).upper().strip().split(".")[0]
            for symbol in json.load(handle)
        }

    df = pd.read_csv(data_path)
    required = {"symbol", "timestamps", *FEATURE_COLUMNS}
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Eksik sutunlar: {missing_columns}")

    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
    df["timestamps"] = pd.to_datetime(df["timestamps"], errors="raise")

    present_symbols = set(df["symbol"].unique())
    unexpected_symbols = sorted(present_symbols.difference(allowed_symbols))
    if unexpected_symbols:
        raise ValueError(
            "Katilim listesi disinda hisseler bulundu: "
            + ", ".join(unexpected_symbols)
        )

    if df.empty:
        raise ValueError("Egitim verisi bos.")
    if df[["symbol", "timestamps"]].duplicated().any():
        raise ValueError("Ayni hisse ve tarih icin tekrar eden satirlar var.")
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Fiyat/hacim sutunlarinda eksik deger var.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Sifir veya negatif fiyat bulundu.")
    if (df[["volume", "amount"]] < 0).any().any():
        raise ValueError("Negatif hacim veya tutar bulundu.")
    if (df["high"] < df[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("High degeri OHLC kurallarini ihlal ediyor.")
    if (df["low"] > df[["open", "high", "close"]].min(axis=1)).any():
        raise ValueError("Low degeri OHLC kurallarini ihlal ediyor.")

    per_symbol = []
    totals = {"train": 0, "validation": 0, "test": 0}
    for symbol, group in df.groupby("symbol", sort=True):
        group = group.sort_values("timestamps")
        if not group["timestamps"].is_monotonic_increasing:
            raise ValueError(f"{symbol} tarih sirasi bozuk.")

        row_count = len(group)
        train_end = int(row_count * 0.8)
        val_end = int(row_count * 0.9)
        train_samples = sample_count(train_end, lookback, predict)
        validation_samples = sample_count(
            val_end - max(0, train_end - lookback), lookback, predict
        )
        test_samples = sample_count(
            row_count - max(0, val_end - lookback), lookback, predict
        )
        totals["train"] += train_samples
        totals["validation"] += validation_samples
        totals["test"] += test_samples
        per_symbol.append(
            {
                "symbol": symbol,
                "rows": row_count,
                "start": group["timestamps"].min().strftime("%Y-%m-%d"),
                "end": group["timestamps"].max().strftime("%Y-%m-%d"),
                "train_samples": train_samples,
                "validation_samples": validation_samples,
                "test_samples": test_samples,
            }
        )

    manifest = {
        "scope": "katilim_hisseleri.json ile sinirli",
        "data_file": str(data_path),
        "rows": len(df),
        "configured_symbols": len(allowed_symbols),
        "included_symbols": len(present_symbols),
        "missing_symbols": sorted(allowed_symbols.difference(present_symbols)),
        "date_start": df["timestamps"].min().strftime("%Y-%m-%d"),
        "date_end": df["timestamps"].max().strftime("%Y-%m-%d"),
        "lookback_days": lookback,
        "prediction_days": predict,
        "samples": totals,
        "per_symbol": per_symbol,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("EGITIM VERISI DOGRULANDI")
    print(f"Kapsam: yalnizca Katilim listesi ({len(present_symbols)} hisse)")
    print(f"Satir: {len(df):,}")
    print(
        "Ornekler: "
        f"train={totals['train']:,}, "
        f"validation={totals['validation']:,}, "
        f"test={totals['test']:,}"
    )
    print(f"Eksik indirilen hisseler: {len(manifest['missing_symbols'])}")
    print(f"Rapor: {manifest_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--symbols", type=Path, default=DEFAULT_SYMBOL_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--predict", type=int, default=5)
    args = parser.parse_args()
    validate(args.data, args.symbols, args.manifest, args.lookback, args.predict)


if __name__ == "__main__":
    main()
