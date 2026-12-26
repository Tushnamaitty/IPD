"""A11 runner: V2 vs V2 + birth interval / facility transition on the four development seeds.

    python src/a11_a12/run_a11.py --nfhs5-path <IABR7EFL.DTA> [--workers 4]

Validation only. Writes outputs/tables/a11_ablation_development_seeds.csv and
a11_coverage.csv; no row-level output.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import common as c
from a11_features import (INTERVAL_FEATURE, TRANSITION_FEATURE, check_b11_is_preceding, facility_transition,
                          preceding_interval_band)
from a4_history import HAS_ANY_FEATURE


def run_seed(seed, frame, y, split, arms, params):
    rows = []
    for arm, added in arms.items():
        p = c.fit_and_predict(frame, c.v2_manifest(added=added), y, split, params, seed)
        rows.append({"seed": seed, "arm": arm, "added_features": "+".join(added) or "none",
                     "n_added_features": len(added), **c._metrics(y[split["valid"]], p)})
    return rows


def apply_a8_rule(table: pd.DataFrame, rule: dict, seeds) -> dict:
    """A8's rule on unrounded deltas: both minima on every seed, then fewest added features."""
    added = table[table["arm"] != "V2"]
    if any(sorted(block["seed"]) != sorted(seeds) for _, block in added.groupby("arm")):
        raise ValueError("The rule needs every arm on every seed")
    ok = (added["delta_roc_auc"] >= rule["min_delta_roc_auc"]) & (added["delta_pr_auc"] >= rule["min_delta_average_precision"])
    passed = ok.groupby(added["arm"]).all()
    passing = added[added["arm"].isin(passed[passed].index)]
    fewest = passing[passing["n_added_features"] == passing["n_added_features"].min()]
    return {"passing": sorted(passing["arm"].unique()), "preferred": sorted(fewest["arm"].unique())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nfhs5-path")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config, a8, recorded = c.load_configs()
    qa: list = []
    params = c._model_params(a8, recorded)
    data = c.load_data(c.nfhs5_path(args.nfhs5_path), a8, recorded, qa, extra_columns=("b11",))
    raw, cohort, y = data["raw"], data["cohort"], data["y"]

    direction = check_b11_is_preceding(raw, cohort)
    c._check(qa, "b11_is_preceding_not_succeeding",
             direction["same_missingness"] and direction["max_abs_difference_months"] <= 2, str(direction))
    frame = data["v2"].copy()
    frame[INTERVAL_FEATURE] = preceding_interval_band(cohort, config["a11"]["interval_band_upper_months"])
    frame[TRANSITION_FEATURE], info = facility_transition(raw, cohort)
    agrees = (info["has_previous"] == data["history"][HAS_ANY_FEATURE].eq("true").to_numpy()).all()
    c._check(qa, "transition_timeline_agrees_with_a4_history", bool(agrees),
             f"{info['n_with_earlier_institutional_birth']} births; {info['n_sector_undetermined']} sector undetermined")

    seeds, splits, digests = config["a11"]["seeds"], {}, {}
    for seed in seeds:
        c.assert_development_seed(seed, config, a8)
        splits[seed] = c._split(cohort, a8, seed, data["keys"], recorded, qa)
        digests[seed] = splits[seed]["digests"]["validation"]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_seed, s, frame, y, splits[s], config["a11"]["arms"], params) for s in seeds]
        table = pd.DataFrame([row for job in jobs for row in job.result()])
    for seed in seeds:
        c.check_v2_reproduction(table[(table["seed"] == seed) & (table["arm"] == "V2")].iloc[0].to_dict(), seed, qa)

    table = table.rename(columns={"average_precision": "pr_auc"})
    v2 = table[table["arm"] == "V2"].set_index("seed")
    for metric in ("roc_auc", "pr_auc"):
        table[f"delta_{metric}"] = table[metric] - table["seed"].map(v2[metric])
    rule = a8["decision_rule"]
    is_arm = table["arm"] != "V2"      # the rule does not apply to the comparator itself
    table["meets_roc_auc_threshold"] = (table["delta_roc_auc"] >= rule["min_delta_roc_auc"]).astype("boolean").where(is_arm)
    table["meets_pr_auc_threshold"] = (table["delta_pr_auc"] >= rule["min_delta_average_precision"]).astype("boolean").where(is_arm)
    table.insert(3, "evaluation_rows", "validation")
    table["validation_rows_digest"] = table["seed"].map(digests)
    keep = ["seed", "arm", "added_features", "n_added_features", "evaluation_rows", "n_births", "n_events", "roc_auc", "pr_auc",
            "delta_roc_auc", "delta_pr_auc", "meets_roc_auc_threshold", "meets_pr_auc_threshold", "brier_score",
            "calibration_intercept", "calibration_slope", "validation_rows_digest"]
    c.TABLES.mkdir(parents=True, exist_ok=True)
    table[keep].to_csv(c.TABLES / "a11_ablation_development_seeds.csv", index=False, lineterminator="\n")

    # Coverage is described without the outcome; cells under 10 are suppressed.
    coverage = pd.concat([frame[f].value_counts().rename_axis("level").reset_index(name="n_births").assign(feature=f)
                          for f in (INTERVAL_FEATURE, TRANSITION_FEATURE)])
    coverage["share_of_cohort"] = (coverage["n_births"] / len(cohort)).round(4)
    small = coverage["n_births"] < config["disclosure"]["min_cell"]
    coverage["n_births"] = [c.suppressed(n, config["disclosure"]["min_cell"]) for n in coverage["n_births"]]
    coverage.loc[small, "share_of_cohort"] = pd.NA
    coverage[["feature", "level", "n_births", "share_of_cohort"]].to_csv(
        c.TABLES / "a11_coverage.csv", index=False, lineterminator="\n")

    c.print_qa(qa)
    print(table[["seed", "arm", "roc_auc", "pr_auc", "delta_roc_auc", "delta_pr_auc"]].round(5).to_string(index=False))
    print(coverage.to_string(index=False))
    print("A8 rule:", apply_a8_rule(table, rule, seeds))


if __name__ == "__main__":
    main()
