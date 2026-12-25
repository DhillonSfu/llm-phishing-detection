# Reproducibility

Every number in the report's three results tables can be reproduced from the public datasets.

| Compared with the report | Values | Match to the printed digits |
| :--- | ---: | ---: |
| Table 1, Experiment A | 64 | 64 |
| Table 2, Experiment B | 48 | 48 |
| Table 3, threshold reset | 20 | 20 |
| Section 4.4, style differences | 12 | 12 |

Run `phishstudy verify` to repeat the comparison.

## What each kind of number is

- **Reported:** printed in the course report of December 8, 2026. Stored in `results/report_values.json`.
- **Original outputs:** the course scripts were rerun without changes. All four stored result files came back the same, with a largest difference of 2 × 10⁻¹⁶.
- **Reproduced:** calculated from the raw datasets by the new code here. These are the CSV files in `results/`, and all charts use them. They match the original outputs to six decimals.
- **Not rerun:** the feature extraction and XGBoost models of Gutierrez et al. We use their published features as they are.

The course archive had no script for the style differences in section 4.4. They were recalculated here, and they match.

## Added after the course

**Confidence intervals** for Experiment A. See [methodology](methodology.md).

**Near-copy check for Experiment B.** The original splits did not keep near-copies together. In the first split, 22% of human test emails had a near-copy in training. Repeating the experiment with near-copies kept on one side changes little:

| Logistic regression, F1 | Random splits | Near-copies kept together |
| :--- | ---: | ---: |
| Target in training | 0.953 | 0.956 |
| One other generator | 0.835 | 0.836 |
| One other, 100 labels per class | 0.914 | 0.917 |

Both columns use 1,200 training emails per class, because grouping leaves slightly fewer to choose from.

## Results files

| File | Contents |
| :--- | :--- |
| `experiment_a/folds.csv` | Metrics for each fold, seed 42 |
| `experiment_a/seeds.csv` | Metrics for each of ten seeds, all folds together |
| `experiment_a/error_rates.csv` | Error rates with 95% intervals |
| `experiment_b/splits.csv` | Metrics for each split, condition and number of labels |
| `experiment_b/feature_shift.csv` | Style differences for all 17 features |
| `experiment_b/near_copy_check.csv` | The check above |

They hold aggregate numbers only. Exact versions are pinned in `requirements.txt`. Other versions of scikit-learn may change the last digits.
