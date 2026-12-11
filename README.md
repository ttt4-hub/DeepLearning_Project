# Tiny Crystal Ball
Does attention help a tiny GRU forecaster of LLM traffic, and does the gain survive INT8 quantization?
CS4085 Deep Learning, Effat University. Track B. Talh Hossin, Hanan Idris.



## Video demo
https://youtube.com/your-video-link

## Data
Azure LLM Inference Trace 2024, 1-week code file (16,803,695 requests, May 10-16, 2024).
Download into `data/`:
https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv

## Setup
pip install -r requirements.txt

## Reproduce (in order)
| Step | Command | Output |
|---|---|---|
| 1. Per-minute counts | `python prep_data.py data/AzureLLMInferenceTrace_code_1week.csv data/per_minute.csv` | `data/per_minute.csv` |
| 2. Dataset checks + split | `python data_analysis.py data/AzureLLMInferenceTrace_code_1week.csv data/per_minute.csv` | `results/data_stats.json`, `data/splits.json`, figures |
| 3. Overfit test | `python train.py --model m0 --overfit_test` | `results/m0_overfit_test.json` |
| 4. Train M0 (3 seeds) | `python train.py --model m0 --seeds 42 43 44` | `results/m0_summary.json`, curves |
| 5. Cost of M0 | `python profile_model.py --model m0 --ckpt checkpoints/m0_seed42.pt` | `results/m0_cost.json` |
| 6. Figures | `python make_figures.py --model m0` | `figures/m0_loss_curves.pdf`, `figures/m0_architecture.pdf` |

## Files
- `common.py`: shared data loading, time split, windows, models (M0, M1), metrics, simple references
- `prep_data.py`: 16.8M requests -> 10,080 per-minute rows
- `data_analysis.py`: duplicates, missing values, leakage checks, split statistics, figures
- `train.py`: training with early stopping (validation only), overfit test, 3 seeds
- `profile_model.py`: parameters and MACs per block, size, latency, memory
- `make_figures.py`: loss curves and architecture diagram
- `pilot_m0.py`, `pilot_m1.py`: Item 1 pilots

## Split
By time: train 70% (May 10 00:00 - May 14 21:35), validation 15%, test 15% (see `data/splits.json`).
The test set is not used until the final evaluation.

## Hardware
Intel Core i7-1165G7 laptop CPU, 1 thread for latency, PyTorch 2.9.1. Training M0 takes about 1 minute per seed.



## Item 3 – M1, M2 and ablation (validation only)

| Step | Command | Output |
|---|---|---|
| 1. M1 overfit test | `python train.py --model m1 --overfit_test` | `results/m1_overfit_test.json` |
| 2. Train M1 (3 seeds) | `python train.py --model m1 --seeds 42 43 44` | `results/m1_summary.json` |
| 3. Make + evaluate M2 (INT8) | `python eval_m2.py` | `results/m2_summary.json` |
| 4. Cost of each model | `python profile_model.py --model m1 --ckpt checkpoints/m1_seed42.pt --int8` | `results/*_cost.json` |
| 5. Fair latency, quantization ablation, long overfit test | `python item3_experiment.py` | `results/item3_*.json` |
| 6. Figures | `python make_item3_figures.py` | `figures/item3_tradeoff.pdf`, `figures/item3_ablation.pdf` |

Latency: Intel i7-1165G7, 1 thread, PyTorch 2.9.1, all models timed in the same session in 5 alternating rounds.
