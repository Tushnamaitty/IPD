# A11 and A12 run log

- **Date:** 22 December 2026.
- **Who ran what:** all code, runs and first drafts of these notes were produced by Claude Code (Claude Opus 5.6) on
  Gaurav's machine, at Gaurav's request. Gaurav has not yet reviewed them. Reviewer: Tushnamaitty.
- **Branch:** `a11-a12-experiments-gaurav`, cut from `v2-final-eval` at `94cc99d`.
- **Design committed before scoring:** `0824848` (A11), `44d8372` (A12). `50a2135` fixes output writing only.

## Environment

Windows 11, Python 3.13.11. numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1,
pyreadstat 1.3.6, PyYAML 6.0.3. The numpy, pandas, scikit-learn and xgboost versions match the recorded A8 run.
`requirements.txt` pins no versions, so an existing environment was used.

**Threads:** 1 per XGBoost fit (`n_jobs=1`), with 4 parallel processes for A11 and 2-3 for A12.

## Settings

- **Seeds:** A11 used 42, 7, 2026 and 99; A12 used 42. The code refuses the A9 seeds (11, 22, 33, 44, 55).
- **Model:** frozen A7 XGBoost: 200 trees, depth 4, learning rate 0.05, class weighting. No tuning.
- **Recipe:** A8's. Fit on 80% of the training mothers, Platt calibration on the other 20%, score validation.
- **Rows scored:** validation only. No development-test or A9 test partition was scored.
- **Input:** `IABR7EFL.DTA`, SHA-256 starting `93267b17`, identical to the A7 and A8 input.

## Commands

    python src/a11_a12/run_a11.py --nfhs5-path <IABR7EFL.DTA> --workers 4
    python src/a11_a12/run_a12.py --nfhs5-path <IABR7EFL.DTA> --workers 2
    python -m unittest discover -s src/a11_a12/tests -p "test_*.py"

## Checks

- Contract tests in `version2_ml/tests` (43) and the common, A1-A4, A7 and A8 suites (156) passed before and after the
  work. The A5, A6, A9 and A10 suites were not run. 16 new synthetic tests pass.
- V2 reproduces the committed A8 ROC-AUC and PR-AUC on all four seeds to within 0.000001.
- A separate script using self-joins gave the same split sizes, transition counts and A12 migration counts.
- Both experiments were rerun and gave identical metrics.
- The first A11 run crashed while writing its table, before any metric was shown. Only the output code changed.

## A12: what was done

- An earlier birth is visible only if `v008 - b3` is at most 36 (or 24) months. The history rules are A4's.
- The 59-month row is V2 itself, using V2's own `b19` 0-59 rule. `b19` and `v008 - b3` often differ by 1 month, because
  `v008 - b3` ignores the day of the month, and by 2 months for 37 births.
- **Additions to the handoff,** both in `a12_truncation_results.csv`: a `no_history` row (V2 without its three history
  columns), needed to express losses as a share of the gain; and `index_birth_within_*` rows, explained below.

| History window | ROC-AUC | PR-AUC | Share of history's gain lost (ROC / PR) | Observed births moved to "unobserved" |
| --- | --- | --- | --- | --- |
| 59 months (V2) | 0.8484 | 0.6524 | - | - |
| 36 months | 0.8255 | 0.5892 | 76% / 74% | 25,784 of 35,291 (73%) |
| 24 months | 0.8200 | 0.5726 | 94% / 93% | 33,252 of 35,291 (94%) |
| No history columns | 0.8183 | 0.5668 | 100% | - |

**Why "history's gain" here is smaller than in the paper.** Table I reports +0.043 ROC-AUC and +0.111 PR-AUC for
history added to the eight core features, at the A4 settings (depth 6). Here it is +0.030 and +0.086: history added to
core features, facility detail and state, at the frozen A7 settings (depth 4). Both are correct, but the A12
percentages are shares of the second figure and must not be applied to +0.043.

Metrics are on the 30,227 validation births. Moved births are counted over training plus validation.

## Limitations

- **A12 does not measure what the five-year window itself destroys.** It measures the cost of going shorter than five
  years. The steep curve suggests a longer window would help, but nothing here estimates by how much.
- **Fixed cohort.** Index births older than the short window stay in the data and necessarily lose their history; a
  real 36-month survey would not include them. On index births inside the window the loss is similar: 74% / 71% at 36
  months and 91% / 90% at 24. The models were still trained on the full cohort.
- **Part of the loss is arithmetic.** The median preceding interval is 33 months, so few births have an earlier
  birth inside a short window.
- One split, one wave, unweighted, no confidence intervals. Transfer to other DHS countries is untested.
- History is what mothers report, and "no observed previous caesarean" is not a lifetime negative.
- A12 migration counts are published only for training plus validation combined, so small cells cannot be recovered
  by subtraction.

## Open points for Tushnamaitty

1. **Branch base.** The handoff says to branch from `main`, but `main` has no A4, A7 or A8 code, which A11 and A12 must
   reuse. This branch therefore carries the `v2-final-eval` history, including Rifa's commits, although the handoff
   asks for the two tracks to share none. A pull request to `main` would show all of it.
2. **Repository visibility** must be confirmed before anything is pushed.

## Check against the paper (25 December 2026)

`paper_revised.pdf` was read after the runs. Sections IV-B to IV-D match what was implemented: cohort, history levels,
eleven inputs, splits, seeds, frozen settings, preprocessing and the A8 thresholds. No code, feature or result
changed; only these notes were updated.
