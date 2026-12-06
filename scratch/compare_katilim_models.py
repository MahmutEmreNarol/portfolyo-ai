import gc
import json
import sys
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KRONOS_ROOT = PROJECT_ROOT / "Kronos"
FINETUNE_DIR = KRONOS_ROOT / "finetune_csv"
for path in (KRONOS_ROOT, FINETUNE_DIR, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config_loader import CustomFinetuneConfig
from evaluate_katilim_v2 import build_backtest_cases, financial_backtest
from model import Kronos, KronosPredictor, KronosTokenizer


CONFIG_PATH = FINETUNE_DIR / "configs" / "config_bist_daily.yaml"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "katilim_v2_model_comparison.json"


def evaluate_model(name, model_path, tokenizer_path, cases, max_context, pred_len):
    print(f"Evaluating reference: {name}", flush=True)
    tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_path)).eval()
    model = Kronos.from_pretrained(str(model_path)).eval()
    predictor = KronosPredictor(
        model, tokenizer, device="cuda:0", max_context=max_context
    )
    metrics, _ = financial_backtest(predictor, cases, pred_len)
    del predictor, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def main():
    config = CustomFinetuneConfig(str(CONFIG_PATH))
    data = pd.read_csv(config.data_path)
    data["timestamps"] = pd.to_datetime(data["timestamps"])
    cases = build_backtest_cases(
        data, config.lookback_window, config.predict_window
    )

    references = {
        "pretrained_kronos_base": (
            Path(config.pretrained_predictor_path),
            Path(config.pretrained_tokenizer_path),
        ),
        "old_bist_finetune_reference_only": (
            FINETUNE_DIR / "finetuned" / "bist_daily" / "basemodel" / "best_model",
            FINETUNE_DIR / "finetuned" / "bist_daily" / "tokenizer" / "best_model",
        ),
    }

    results = {}
    for name, (model_path, tokenizer_path) in references.items():
        if not model_path.exists() or not tokenizer_path.exists():
            results[name] = {"error": "checkpoint_missing"}
            continue
        results[name] = evaluate_model(
            name,
            model_path,
            tokenizer_path,
            cases,
            config.max_context,
            config.predict_window,
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("COMPARISON_REPORT", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    print(f"JSON: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
