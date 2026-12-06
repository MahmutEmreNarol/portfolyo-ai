# PortfolyoAi — Kronos fine-tuning on BIST Katılım data

A time-series research project covering market-data preparation, two-stage Kronos fine-tuning, and forecast evaluation. The recorded run used **95,523 daily rows from 78 symbols**, a 400-session input window, and a five-session forecast horizon.

## Dataset and training

The preparation script produces one ordered series per symbol, and the validator checks duplicate dates, OHLC bounds, missing features, and symbol membership. The training loader keeps windows within a single symbol, splits each series chronologically, and normalizes using the historical context only. The pretrained tokenizer and predictor are fine-tuned separately.

## Recorded results

| Model | Direction accuracy | Return MAE |
| --- | ---: | ---: |
| Pretrained Kronos Base | 47.44% | 19.88 percentage points |
| Katılım v2 | 47.01% | 7.17 percentage points |
| Always predict up | 55.13% | — |
| Always predict zero return | — | 5.34 percentage points |

The zero-return reference was recalculated from the 234 saved v2 predictions. The original study used three forecast origins per symbol. Symbol-specific date boundaries allow some test origins to precede later validation data used for checkpoint selection. After the last validation date, the 156 recorded v2 forecasts had 43.59% direction accuracy. A fixed market-wide cutoff or walk-forward design is needed for a stricter historical replay. See the [original results report](reports/KATILIM_V2_FINAL_REPORT.md) for the experiment record.

## Reproduce the workflow

Run from the repository root. The data download reflects the time it is run and will differ from the archived dataset. GPU training was used for the reported run.

```sh
python -m pip install -r requirements.txt
python data_pipeline.py
python scratch/prepare_bist_dataset.py
python scratch/validate_training_data.py
python scratch/cache_kronos_models.py
python Kronos/finetune_csv/train_sequential.py --config Kronos/finetune_csv/configs/config_bist_daily.yaml
python scratch/evaluate_katilim_v2.py
python -m unittest discover -s tests
```

This repository contains the research code and aggregate results. Raw market data, generated prediction rows, local databases, credentials, and model weights are kept outside version control. The standalone trading application and its decision paths are outside this repository. The `Kronos` subset derives from [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos/tree/67b630e) and retains its [MIT notice](Kronos/LICENSE). PortfolyoAi’s additions cover dataset preparation, symbol-aware training windows, training configuration and checkpoint selection, and evaluation.
