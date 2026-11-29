# Reproducing LTSF-Linear on ETTh1

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Angel-Kansal/dlinear-reproduction-etth1/blob/main/etth1_dlinear_reproduction.ipynb)

A from-scratch PyTorch reimplementation of **Linear, NLinear and DLinear** from
[Zeng et al., "Are Transformers Effective for Time Series Forecasting?" (AAAI 2023)](https://arxiv.org/abs/2205.13504),
reproducing the paper's multivariate **ETTh1** results at forecast horizons of 96, 192, 336 and 720 hours,
plus two small ablations.

This is an independent reimplementation written for learning and verification.
The official code is at [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear).

## Summary of findings

- **9 of 12** model/horizon cells match the paper's test MSE to within about 0.01 (mean of 3 seeds).
- **NLinear** matches the paper at every horizon (within 0.004 MSE) and is the most robust model at long horizons,
  which is consistent with the train/test distribution shift measured in this dataset.
- **3 cells do not reproduce**: DLinear at horizon 192 (+0.030), Linear at horizon 336 (-0.030) and Linear at horizon 720 (-0.109).
  These are unexplained; see the limitations below.
- **Learning-rate schedule matters.** A constant rate of 0.005 left results 0.03-0.05 MSE worse than the paper at horizon 96.
  Halving the rate after each epoch (following the default option of the authors' code base) fixed most of the gap.
- **Look-back ablation:** error stops improving beyond a look-back of 336 hours on ETTh1 at horizon 96.

## Results: test MSE on ETTh1 (standardised data, mean of 3 seeds)

| Horizon | Model | Paper | This work (mean ± std) |
|---|---|---|---|
| 96 | Linear | 0.375 | 0.382 ± 0.010 |
| 96 | NLinear | 0.374 | 0.378 ± 0.005 |
| 96 | DLinear | 0.375 | 0.378 ± 0.005 |
| 192 | Linear | 0.418 | 0.415 ± 0.006 |
| 192 | NLinear | 0.408 | 0.406 ± 0.001 |
| 192 | DLinear | 0.405 | 0.435 ± 0.013 |
| 336 | Linear | 0.479 | 0.449 ± 0.019 |
| 336 | NLinear | 0.429 | 0.431 ± 0.001 |
| 336 | DLinear | 0.439 | 0.440 ± 0.002 |
| 720 | Linear | 0.624 | 0.515 ± 0.041 |
| 720 | NLinear | 0.440 | 0.438 ± 0.001 |
| 720 | DLinear | 0.472 | 0.482 ± 0.002 |

A repeat-last-value baseline gives MSE 1.294 / 1.325 / 1.330 / 1.335 (paper: 1.295 / 1.325 / 1.323 / 1.339),
so all linear models are roughly 2.5 to 3.5 times better.

## Ablation 1: learning-rate schedule (mean test MSE, constant → halving)

| Horizon | Linear | NLinear | DLinear |
|---|---|---|---|
| 96 | 0.405 → 0.382 | 0.402 → 0.378 | 0.428 → 0.378 |
| 192 | 0.461 → 0.415 | 0.443 → 0.406 | 0.500 → 0.435 |
| 336 | 0.514 → 0.449 | 0.495 → 0.431 | 0.560 → 0.440 |
| 720 | 0.571 → 0.515 | 0.507 → 0.438 | 0.621 → 0.482 |

The schedule was adopted because it follows the original training protocol, not because of its effect on test scores.
The exact schedule of the original code may differ from mine by one epoch.

## Ablation 2: look-back window (horizon 96, mean test MSE ± std)

| L | Linear | NLinear | DLinear |
|---|---|---|---|
| 96 | 0.393 ± 0.011 | 0.392 ± 0.009 | 0.392 ± 0.005 |
| 192 | 0.388 ± 0.006 | 0.387 ± 0.002 | 0.383 ± 0.006 |
| 336 | 0.382 ± 0.010 | 0.378 ± 0.005 | 0.378 ± 0.005 |
| 720 | 0.381 ± 0.004 | 0.380 ± 0.001 | 0.380 ± 0.002 |

The test targets are identical for every L (2,785 windows).

![Look-back ablation](figures/lookback.png)

## Setup

- **Data:** ETTh1, 17,420 hourly rows, 7 variables. The first 14,400 rows are split chronologically into
  8,640 train / 2,880 validation / 2,880 test hours. Standardised with training statistics only.
- **Models:** Linear, NLinear and DLinear (moving-average kernel 25, replicate padding). Weights are shared across channels.
- **Training:** MSE loss, Adam, initial learning rate 0.005 (halved after every epoch), batch size 32,
  up to 10 epochs, early stopping on validation MSE with patience 3, best epoch restored.
- **Look-back:** 336 (except in the look-back ablation).
- **Seeds:** 0, 1, 2. Metrics: MSE and MAE on the standardised test split.
- **Sanity checks:** a NLinear model with all weights set to zero reproduces the repeat baseline exactly (MSE 1.29437).

## Limitations and honest notes

- Only ETTh1 (multivariate) was reproduced, not the paper's other datasets.
- Transformer baselines were **not re-run**; their numbers come from the paper's table.
- Only 3 seeds, and no statistical tests.
- The three non-matching cells above are not explained.
- The paper reports single runs; my plain Linear results at horizon 720 vary from 0.486 to 0.561 across seeds,
  so I cannot claim my Linear is better than the published value, only that I could not match it.
- This is a reproduction with small ablations, not new research.

## Files

| File | Contents |
|---|---|
| `etth1_dlinear_reproduction.ipynb` | Full pipeline: data, models, training, grids, ablations |
| `results/results.csv` | Constant learning rate, all horizons, 3 seeds |
| `results/results_decay_full.csv` | Halving learning rate, all horizons, 3 seeds (main results) |
| `results/results_lookback.csv` | Look-back ablation |
| `figures/lookback.png` | Look-back figure |
| `requirements.txt` | Python dependencies |

## How to run

Click the Colab badge above (or upload the notebook to Colab), then choose **Runtime → Run all**.
The notebook downloads ETTh1 from the public ETDataset repository. A CPU is enough.

## References

1. Zeng, A., Chen, M., Zhang, L., Xu, Q. *Are Transformers Effective for Time Series Forecasting?* AAAI 2023. arXiv:2205.13504.
2. Official implementation: https://github.com/cure-lab/LTSF-Linear
3. Zhou, H., et al. *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.* AAAI 2021. ETT data: https://github.com/zhouhaoyi/ETDataset

Author: Angel Kansal
