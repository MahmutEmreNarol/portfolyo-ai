import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_DIR = PROJECT_ROOT / "Kronos" / "finetune_csv"
if str(FINETUNE_DIR) not in sys.path:
    sys.path.insert(0, str(FINETUNE_DIR))

from finetune_base_model import CustomKlineDataset


def make_rows(symbol, count, price_offset=0):
    rows = []
    for index, timestamp in enumerate(pd.bdate_range("2024-01-01", periods=count)):
        close = price_offset + 100 + index
        rows.append(
            {
                "symbol": symbol,
                "timestamps": timestamp,
                "open": close - 1,
                "high": close + 1,
                "low": close - 2,
                "close": close,
                "volume": 1_000 + index,
                "amount": close * (1_000 + index),
            }
        )
    return rows


class TrainingDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_path = Path(self.temp_dir.name) / "training.csv"
        rows = make_rows("AAA", 30) + make_rows("BBB", 30, 1_000)
        pd.DataFrame(rows).to_csv(self.data_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_windows_never_cross_symbols(self):
        dataset = CustomKlineDataset(
            self.data_path,
            data_type="train",
            lookback_window=4,
            predict_window=2,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
        )
        for series_idx, start_idx in dataset.sample_index:
            symbols = dataset.series[series_idx].iloc[start_idx : start_idx + 7][
                "symbol"
            ]
            self.assertEqual(symbols.nunique(), 1)

    def test_normalization_uses_only_lookback_context(self):
        dataset = CustomKlineDataset(
            self.data_path,
            data_type="train",
            lookback_window=4,
            predict_window=2,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
        )
        x, _ = dataset[0]
        np.testing.assert_allclose(
            x[:4].numpy().mean(axis=0), np.zeros(6), atol=1e-4
        )

    def test_validation_targets_are_after_training_boundary(self):
        dataset = CustomKlineDataset(
            self.data_path,
            data_type="val",
            lookback_window=4,
            predict_window=2,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
        )
        for series_idx, start_idx in dataset.sample_index:
            series = dataset.series[series_idx]
            target_dates = series.iloc[start_idx + 5 : start_idx + 7]["timestamps"]
            self.assertTrue((target_dates >= pd.Timestamp("2024-01-25")).all())


if __name__ == "__main__":
    unittest.main()
