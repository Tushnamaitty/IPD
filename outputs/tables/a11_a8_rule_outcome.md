# A11 outcome under the A8 rule

**Result: fail. Neither feature is adopted, separately or together.** No arm met either threshold on any seed.

**Rule** (thresholds read from `A8/config.yaml`, unchanged): adopt only if XGBoost gains at least 0.005 ROC-AUC **and**
0.010 PR-AUC over V2 on all four development seeds.

| Arm | Seed | Δ ROC-AUC | ≥ 0.005 | Δ PR-AUC | ≥ 0.010 |
| --- | --- | --- | --- | --- | --- |
| `V2_interval` | 42 | +0.00018 | **fail** | -0.00002 | **fail** |
| `V2_interval` | 7 | -0.00042 | **fail** | -0.00048 | **fail** |
| `V2_interval` | 2026 | +0.00024 | **fail** | +0.00016 | **fail** |
| `V2_interval` | 99 | +0.00014 | **fail** | +0.00008 | **fail** |
| `V2_transition` | 42 | +0.00067 | **fail** | +0.00086 | **fail** |
| `V2_transition` | 7 | +0.00033 | **fail** | +0.00010 | **fail** |
| `V2_transition` | 2026 | +0.00056 | **fail** | +0.00080 | **fail** |
| `V2_transition` | 99 | +0.00014 | **fail** | -0.00085 | **fail** |
| `V2_interval_transition` | 42 | +0.00086 | **fail** | +0.00088 | **fail** |
| `V2_interval_transition` | 7 | +0.00045 | **fail** | +0.00069 | **fail** |
| `V2_interval_transition` | 2026 | +0.00057 | **fail** | +0.00056 | **fail** |
| `V2_interval_transition` | 99 | +0.00064 | **fail** | -0.00023 | **fail** |

V2 on the same validation rows, identical to the committed A8 results:

| Seed | ROC-AUC | PR-AUC |
| --- | --- | --- |
| 42 | 0.8484 | 0.6524 |
| 7 | 0.8497 | 0.6523 |
| 2026 | 0.8511 | 0.6500 |
| 99 | 0.8562 | 0.6605 |

## Reading the result

- The largest gain anywhere is +0.0009 on either metric: about a sixth of the ROC-AUC threshold and a tenth of the
  PR-AUC threshold.
- **Birth interval** adds nothing: its deltas change sign between seeds.
- **Facility transition** is slightly positive for ROC-AUC on all four seeds (+0.0001 to +0.0007) but loses PR-AUC on
  seed 99. If there is a signal, it is too small to matter here.

## Recommendation

Report A11 as a negative result and keep V2 as the final model. **No A9 scoring pass is needed.** No other coding of
either feature was tried, and none should be tried in search of a pass.

This fits the paper's finding that setting of care carries more of the signal than individual history, but only for
these two features. It does **not** show that history in general adds little: the reconstructed delivery history is
the paper's largest single ablation gain, and it is still worth 0.030 ROC-AUC and 0.086 PR-AUC when facility detail
and state are already in the model (A12).

The preceding birth interval was one of the 36 V1 predictors and is not in the core set C8. It is known before
delivery, so timing does not rule it out. A11 shows that leaving it out of V2 costs nothing measurable.

## Limitations

- Transition is unobservable for 79.5% of births, so a flat result says little about its value where it is observed.
- These are point estimates on validation rows, without confidence intervals. The four seeds re-split the same
  births, so they are not four independent replications.
- A11 was designed after A9 had been scored. The paper should say so wherever A11 appears.
