import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KRONOS_ROOT = PROJECT_ROOT / "Kronos"
FINETUNE_DIR = KRONOS_ROOT / "finetune_csv"
for path in (KRONOS_ROOT, FINETUNE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config_loader import CustomFinetuneConfig
from finetune_base_model import CustomKlineDataset
from model import Kronos, KronosPredictor, KronosTokenizer


CONFIG_PATH = FINETUNE_DIR / "configs" / "config_bist_daily.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_JSON = REPORT_DIR / "katilim_v2_evaluation.json"
REPORT_CSV = REPORT_DIR / "katilim_v2_backtest_predictions.csv"
TOKEN_SAMPLE_LIMIT = 2048
BACKTEST_POINTS_PER_SYMBOL = 3
BACKTEST_BATCH_SIZE = 8
SEED = 42


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def token_metrics(model, tokenizer, dataset, device, horizon, sample_limit):
    indices = np.linspace(
        0, len(dataset) - 1, min(sample_limit, len(dataset)), dtype=int
    ).tolist()
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    loss_sum = 0.0
    token_count = 0
    correct_s1 = 0
    correct_s2 = 0
    correct_joint = 0

    model.eval()
    tokenizer.eval()
    with torch.inference_mode():
        for batch_x, batch_x_stamp in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_x_stamp = batch_x_stamp.to(device, non_blocking=True)
            token_s1, token_s2 = tokenizer.encode(batch_x, half=True)
            token_in_s1 = token_s1[:, :-1]
            token_in_s2 = token_s2[:, :-1]
            target_s1 = token_s1[:, 1:][:, -horizon:]
            target_s2 = token_s2[:, 1:][:, -horizon:]
            logits_s1, logits_s2 = model(
                token_in_s1, token_in_s2, batch_x_stamp[:, :-1]
            )
            logits_s1 = logits_s1[:, -horizon:]
            logits_s2 = logits_s2[:, -horizon:]
            loss, _, _ = model.head.compute_loss(
                logits_s1, logits_s2, target_s1, target_s2
            )

            pred_s1 = logits_s1.argmax(dim=-1)
            pred_s2 = logits_s2.argmax(dim=-1)
            match_s1 = pred_s1.eq(target_s1)
            match_s2 = pred_s2.eq(target_s2)
            count = target_s1.numel()
            loss_sum += float(loss.item()) * count
            token_count += count
            correct_s1 += int(match_s1.sum().item())
            correct_s2 += int(match_s2.sum().item())
            correct_joint += int((match_s1 & match_s2).sum().item())

    return {
        "evaluated_windows": len(indices),
        "horizon_tokens": token_count,
        "loss": safe_ratio(loss_sum, token_count),
        "s1_accuracy": safe_ratio(correct_s1, token_count),
        "s2_accuracy": safe_ratio(correct_s2, token_count),
        "joint_accuracy": safe_ratio(correct_joint, token_count),
    }


def make_datasets(config):
    common = dict(
        data_path=config.data_path,
        lookback_window=config.lookback_window,
        predict_window=config.predict_window,
        clip=config.clip,
        seed=config.seed,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    return {
        split: CustomKlineDataset(data_type=split, **common)
        for split in ("train", "val", "test")
    }


def build_backtest_cases(df, lookback, prediction_days):
    cases = []
    for symbol, group in df.groupby("symbol", sort=True):
        group = group.sort_values("timestamps").reset_index(drop=True)
        n_rows = len(group)
        test_start = int(n_rows * 0.9)
        last_anchor = n_rows - prediction_days - 1
        if test_start > last_anchor or test_start < lookback:
            continue

        anchors = np.linspace(
            test_start, last_anchor, BACKTEST_POINTS_PER_SYMBOL, dtype=int
        )
        for anchor in sorted(set(anchors.tolist())):
            context = group.iloc[anchor - lookback : anchor].copy()
            future = group.iloc[anchor : anchor + prediction_days].copy()
            if len(context) != lookback or len(future) != prediction_days:
                continue
            cases.append(
                {
                    "symbol": symbol,
                    "anchor": anchor,
                    "context": context,
                    "future": future,
                }
            )
    return cases


def financial_backtest(predictor, cases, prediction_days):
    results = []
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    for start in range(0, len(cases), BACKTEST_BATCH_SIZE):
        batch = cases[start : start + BACKTEST_BATCH_SIZE]
        frames = []
        x_timestamps = []
        y_timestamps = []
        for case in batch:
            context = case["context"]
            future = case["future"]
            frames.append(
                context[["open", "high", "low", "close", "volume", "amount"]]
                .reset_index(drop=True)
            )
            x_timestamps.append(context["timestamps"].reset_index(drop=True))
            y_timestamps.append(future["timestamps"].reset_index(drop=True))

        predictions = predictor.predict_batch(
            frames,
            x_timestamps,
            y_timestamps,
            pred_len=prediction_days,
            T=1.0,
            top_k=0,
            top_p=0.9,
            sample_count=3,
            verbose=False,
        )

        for case, prediction in zip(batch, predictions):
            context = case["context"]
            future = case["future"]
            current_close = float(context["close"].iloc[-1])
            actual_close = float(future["close"].iloc[-1])
            predicted_close = float(prediction["close"].iloc[-1])
            predicted_return = (predicted_close / current_close - 1.0) * 100.0
            actual_return = (actual_close / current_close - 1.0) * 100.0
            score = 1.0 / (1.0 + math.exp(-predicted_return / 100.0 * 40.0))
            results.append(
                {
                    "symbol": case["symbol"],
                    "prediction_date": context["timestamps"].iloc[-1].strftime(
                        "%Y-%m-%d"
                    ),
                    "target_date": future["timestamps"].iloc[-1].strftime("%Y-%m-%d"),
                    "current_close": current_close,
                    "predicted_close": predicted_close,
                    "actual_close": actual_close,
                    "predicted_return_pct": predicted_return,
                    "actual_return_pct": actual_return,
                    "score_0_1": score,
                    "direction_correct": int(
                        (predicted_return >= 0.0) == (actual_return >= 0.0)
                    ),
                }
            )
        print(
            f"Backtest progress: {min(start + len(batch), len(cases))}/{len(cases)}",
            flush=True,
        )

    result_df = pd.DataFrame(results)
    pred = result_df["predicted_return_pct"].to_numpy()
    actual = result_df["actual_return_pct"].to_numpy()
    actual_up = actual >= 0.0
    pred_up = pred >= 0.0
    errors = pred - actual
    ss_res = float(np.square(errors).sum())
    ss_tot = float(np.square(actual - actual.mean()).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    up_recall = safe_ratio(int((pred_up & actual_up).sum()), int(actual_up.sum()))
    down_recall = safe_ratio(
        int((~pred_up & ~actual_up).sum()), int((~actual_up).sum())
    )
    balanced_accuracy = (
        (up_recall + down_recall) / 2
        if up_recall is not None and down_recall is not None
        else None
    )
    high_conf = (result_df["score_0_1"] >= 0.65) | (
        result_df["score_0_1"] <= 0.35
    )

    metrics = {
        "predictions": len(result_df),
        "symbols": int(result_df["symbol"].nunique()),
        "direction_accuracy": float(result_df["direction_correct"].mean()),
        "balanced_direction_accuracy": balanced_accuracy,
        "always_up_baseline_accuracy": float(actual_up.mean()),
        "up_precision": safe_ratio(
            int((pred_up & actual_up).sum()), int(pred_up.sum())
        ),
        "up_recall": up_recall,
        "down_recall": down_recall,
        "mae_return_pct": float(np.abs(errors).mean()),
        "rmse_return_pct": float(np.sqrt(np.square(errors).mean())),
        "bias_return_pct": float(errors.mean()),
        "r2_return": r2,
        "high_confidence_predictions": int(high_conf.sum()),
        "high_confidence_direction_accuracy": (
            float(result_df.loc[high_conf, "direction_correct"].mean())
            if high_conf.any()
            else None
        ),
        "test_date_start": result_df["prediction_date"].min(),
        "test_date_end": result_df["target_date"].max(),
    }
    return metrics, result_df


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation.")
    device = torch.device("cuda:0")
    config = CustomFinetuneConfig(str(CONFIG_PATH))

    print("Loading best Katilim v2 tokenizer and model...", flush=True)
    tokenizer = KronosTokenizer.from_pretrained(config.tokenizer_best_model_path)
    model = Kronos.from_pretrained(config.basemodel_best_model_path)
    tokenizer = tokenizer.to(device).eval()
    model = model.to(device).eval()

    datasets = make_datasets(config)
    tokens = {}
    for split, dataset in datasets.items():
        print(f"Token metrics: {split}", flush=True)
        tokens[split] = token_metrics(
            model,
            tokenizer,
            dataset,
            device,
            config.predict_window,
            TOKEN_SAMPLE_LIMIT,
        )
        print(json.dumps(tokens[split], indent=2), flush=True)

    raw_df = pd.read_csv(config.data_path)
    raw_df["timestamps"] = pd.to_datetime(raw_df["timestamps"])
    cases = build_backtest_cases(
        raw_df, config.lookback_window, config.predict_window
    )
    print(f"Held-out financial backtest cases: {len(cases)}", flush=True)
    predictor = KronosPredictor(
        model, tokenizer, device=str(device), max_context=config.max_context
    )
    financial, prediction_df = financial_backtest(
        predictor, cases, config.predict_window
    )

    report = {
        "model": "katilim_daily_v2",
        "model_path": config.basemodel_best_model_path,
        "tokenizer_path": config.tokenizer_best_model_path,
        "seed": SEED,
        "token_metrics": tokens,
        "financial_test": financial,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    prediction_df.to_csv(REPORT_CSV, index=False)
    print("FINAL_REPORT", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"JSON: {REPORT_JSON}", flush=True)
    print(f"CSV: {REPORT_CSV}", flush=True)


if __name__ == "__main__":
    main()
