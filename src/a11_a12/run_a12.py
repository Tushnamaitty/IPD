"""A12 runner: V2 refitted with 59-, 36- and 24-month delivery-history windows (seed 42 only).

    python src/a11_a12/run_a12.py --nfhs5-path <IABR7EFL.DTA> [--workers 4]

Validation only. Writes outputs/tables/a12_truncation_results.csv and
a12_level_migration.csv; no row-level output.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import common as c
from a12_truncation import HISTORY_COLUMNS, level_migration, months_before_interview, truncated_history
from a4_history import (HISTORY_FEATURE, NO_OBSERVED_PREVIOUS_INSTITUTIONAL_CS, OBSERVED_PREVIOUS_INSTITUTIONAL_CS,
                        UNKNOWN_HISTORY, UNOBSERVED_HISTORY)

OBSERVED = [OBSERVED_PREVIOUS_INSTITUTIONAL_CS, NO_OBSERVED_PREVIOUS_INSTITUTIONAL_CS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nfhs5-path")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config, a8, recorded = c.load_configs()
    a12, minimum, qa = config["a12"], config["disclosure"]["min_cell"], []
    seed, full = a12["seed"], a12["full_window_months"]
    c.assert_development_seed(seed, config, a8)
    params = c._model_params(a8, recorded)
    data = c.load_data(c.nfhs5_path(args.nfhs5_path), a8, recorded, qa)
    cohort, y = data["cohort"], data["y"]
    split = c._split(cohort, a8, seed, data["keys"], recorded, qa)
    valid = split["valid"]

    histories = {full: data["history"], **{w: truncated_history(data["raw"], cohort, w) for w in a12["truncated_windows_months"]}}
    frames = {w: c.v2_frame(cohort, h) for w, h in histories.items()}
    jobs = {w: (frame, c.v2_manifest()) for w, frame in frames.items()}
    jobs["no_history"] = (frames[full], c.v2_manifest(dropped=HISTORY_COLUMNS))
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {w: pool.submit(c.fit_and_predict, f, m, y, split, params, seed) for w, (f, m) in jobs.items()}
        p = {w: future.result() for w, future in futures.items()}
    c.check_v2_reproduction(c._metrics(y[valid], p[full]), seed, qa)

    # Primary rows: every validation birth. Secondary: births whose own index date is inside the short window.
    age = months_before_interview(cohort).to_numpy()[valid]
    row_sets = [("all_validation_births", np.ones(len(valid), bool), list(jobs))]
    row_sets += [(f"index_birth_within_{w}_months", age <= w, [full, w, "no_history"]) for w in a12["truncated_windows_months"]]
    rows = []
    for label, mask, windows in row_sets:
        yv = y[valid][mask]
        m = {w: c._metrics(yv, p[w][mask]) for w in windows}
        for w in windows:
            level = histories[w][HISTORY_FEATURE].iloc[valid][mask] if w in histories else None
            row = {"evaluation_rows": label, "history_window_months": w, "n_births": m[w]["n_births"], "n_events": m[w]["n_events"],
                   "roc_auc": m[w]["roc_auc"], "pr_auc": m[w]["average_precision"]}
            for name, key in (("roc_auc", "roc_auc"), ("pr_auc", "average_precision")):
                row[f"delta_{name}_vs_full"] = m[w][key] - m[full][key]
                row[f"share_of_history_gain_lost_{name}"] = (m[full][key] - m[w][key]) / (m[full][key] - m["no_history"][key])
            row["n_births_observed_level"] = int(level.isin(OBSERVED).sum()) if level is not None else 0
            row["n_observed_previous_cs"] = int(level.eq(OBSERVED[0]).sum()) if level is not None else 0
            rows.append(row)
    results = pd.DataFrame(rows)
    c.TABLES.mkdir(parents=True, exist_ok=True)
    results.to_csv(c.TABLES / "a12_truncation_results.csv", index=False, lineterminator="\n")

    # Train + validation only, and only their sum: publishing the parts next to the sum would
    # let a suppressed cell be recovered by subtraction. The rare unknown_history rows are pooled.
    development = np.sort(np.r_[split["fit"], split["calib"], valid])
    migration = []
    for w in a12["truncated_windows_months"]:
        before, after = (histories[k][HISTORY_FEATURE].iloc[development] for k in (full, w))
        known = before.ne(UNKNOWN_HISTORY).to_numpy()
        table = level_migration(before[known], after[known])
        table["share_of_full_window_level"] = table["n_births"] / table.groupby("level_full_window")["n_births"].transform("sum")
        table.loc[len(table)] = {"level_full_window": UNKNOWN_HISTORY, "level_truncated": "any_level_pooled", "n_births": int((~known).sum())}
        table.insert(0, "history_window_months", w)
        migration.append(table)
    migration = pd.concat(migration, ignore_index=True)
    if (migration["n_births"] < minimum).any():
        raise RuntimeError("Migration table has a cell below the disclosure minimum")
    migration["share_of_full_window_level"] = migration["share_of_full_window_level"].astype(float).round(4)
    migration.insert(1, "seed42_rows", "train_and_validation")
    observed = migration[migration["level_full_window"].isin(OBSERVED) & migration["level_truncated"].eq(UNOBSERVED_HISTORY)]
    summary = observed.groupby("history_window_months")["n_births"].sum()
    migration.to_csv(c.TABLES / "a12_level_migration.csv", index=False, lineterminator="\n")

    c.print_qa(qa)
    print(results.round(5).T.to_string())
    print(migration.to_string(index=False))
    print("observed -> unobserved:", summary.to_dict(), "| unobserved level:", UNOBSERVED_HISTORY)


if __name__ == "__main__":
    main()
