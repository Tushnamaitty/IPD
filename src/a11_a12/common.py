"""Shared loading, splitting and fitting for A11 and A12.

Everything that defines V2 is imported from the A4/A7/A8 code; nothing is
re-implemented. Only fit, calibration and validation positions are ever
returned by A8's ``_split``: test rows are not indexed here.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPERIMENTS = REPO / "version2_ml" / "experiments"
TABLES = REPO / "outputs" / "tables"
for _entry in (EXPERIMENTS / "A8" / "src", HERE):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

# run_a8 puts version2_ml, common, A1, A3, A4 and A7 on sys.path.
from run_a8 import (A7_SUMMARY, EXPECTED_HISTORY_OBSERVED_CS, _check, _key_tokens,  # noqa: E402
                    _model_params, _split)
from a1_state_context import map_states  # noqa: E402
from a4_facility_detail import facility_detail  # noqa: E402
from a4_history import OBSERVED_PREVIOUS_INSTITUTIONAL_CS, build_history_features  # noqa: E402
from a7_calibration import apply_calibrator, fit_calibrator  # noqa: E402
from a7_candidates import build_tier_frame, estimator_factory, scale_pos_weight  # noqa: E402
from a8_arms import BASE_TIER, arm_frame, arm_manifest  # noqa: E402
from a8_pipeline import CALIBRATION_METHOD, _metrics  # noqa: E402
from data_access import assert_frozen_c1, build_c1_cohort, read_dta_subset, sha256_file  # noqa: E402
from feature_builder import make_core_features  # noqa: E402
from model_framework import AuthorizedClassifier  # noqa: E402
from preprocessing import FeatureManifest  # noqa: E402

V2_ARM = "H1"
A8_CONFIG = EXPERIMENTS / "A8" / "config.yaml"
A8_ABLATION = EXPERIMENTS / "A8" / "outputs" / "a8_ablation.csv"
REPRODUCTION_TOLERANCE = 1e-6


def load_configs() -> tuple[dict, dict, dict]:
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    a8 = yaml.safe_load(A8_CONFIG.read_text(encoding="utf-8"))
    recorded = json.loads(A7_SUMMARY.read_text(encoding="utf-8"))
    return config, a8, recorded


def assert_development_seed(seed: int, config: dict, a8: dict) -> None:
    if int(seed) in config["reserved_a9_seeds"] or int(seed) not in a8["split"]["seeds"]:
        raise ValueError(f"Seed {seed} is not a development seed; A9 seeds are reserved")


def load_data(path: Path, a8: dict, recorded: dict, qa: list, extra_columns=()) -> dict:
    """Frozen C1 cohort plus the full roster (needed for the birth timeline). In memory only."""
    digest = sha256_file(path)
    _check(qa, "input_sha256_matches_a7", digest == recorded["input_sha256"], digest[:16])
    raw = read_dta_subset(path, extra_columns=tuple(extra_columns))
    cohort, summary = build_c1_cohort(raw)
    assert_frozen_c1(summary)
    for key, value in a8["expected_cohort"].items():
        _check(qa, f"cohort_{key}", int(summary[key]) == int(value), str(summary[key]))
    history, diagnostics = build_history_features(raw, cohort)
    observed = diagnostics["level_counts"].get(OBSERVED_PREVIOUS_INSTITUTIONAL_CS, 0)
    _check(qa, "history_reproduction_6276", observed == EXPECTED_HISTORY_OBSERVED_CS, str(observed))
    return {"raw": raw, "cohort": cohort, "history": history, "v2": v2_frame(cohort, history),
            "y": cohort["m17"].to_numpy(dtype=int), "keys": _key_tokens(cohort), "input_sha256": digest}


def v2_frame(cohort: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """The 13 V2 model columns, built by the A7/A8 code for any version of the history columns."""
    base = build_tier_frame(make_core_features(cohort, wave="NFHS-5"), facility_detail(cohort["m15"]),
                            history, BASE_TIER)
    return arm_frame(base, map_states(cohort["v024"]).to_numpy(), None, V2_ARM)


def v2_manifest(added=(), dropped=()) -> FeatureManifest:
    v2 = arm_manifest(V2_ARM)
    categorical = tuple(c for c in v2.categorical if c not in set(dropped)) + tuple(added)
    return FeatureManifest(v2.numerical, categorical, "F5" if added or dropped else v2.tier)


def fit_and_predict(frame: pd.DataFrame, manifest: FeatureManifest, y, split: dict, params: dict, seed: int) -> np.ndarray:
    """A8 recipe: fit on the fit pool, Platt on the carve, return calibrated validation probabilities."""
    fit, calib, valid = split["fit"], split["calib"], split["valid"]
    run_params = dict(params["xgboost"], scale_pos_weight=scale_pos_weight(y[fit]))
    classifier = AuthorizedClassifier(manifest, algorithm="xgboost", seed=seed)
    classifier.estimator = estimator_factory("xgboost", run_params, seed)
    take = lambda rows: frame.iloc[rows].reset_index(drop=True)  # noqa: E731
    classifier.fit(take(fit), y[fit], partition="train")
    calibrator = fit_calibrator(CALIBRATION_METHOD, classifier.predict_proba(take(calib), partition="train"), y[calib])
    return apply_calibrator(CALIBRATION_METHOD, calibrator, classifier.predict_proba(take(valid), partition="validation"))


def check_v2_reproduction(metrics: dict, seed: int, qa: list) -> None:
    """V2 must equal the committed A8 H1 XGBoost validation metrics for this seed."""
    table = pd.read_csv(A8_ABLATION)
    row = table[(table["model"] == "xgboost") & (table["seed"] == seed)
                & table["feature_tier"].str.startswith(V2_ARM + "_")]
    if len(row) != 1:
        raise RuntimeError(f"No unique A8 reference row for seed {seed}")
    for name in ("roc_auc", "average_precision"):
        target = float(row.iloc[0][name])
        _check(qa, f"v2_seed{seed}_{name}_reproduces_a8", abs(metrics[name] - target) <= REPRODUCTION_TOLERANCE,
               f"{metrics[name]:.6f} vs {target:.6f}")


def nfhs5_path(argument) -> Path:
    value = argument or os.environ.get("NFHS5_PATH")
    if not value or not Path(value).is_file():
        raise SystemExit("Set NFHS5_PATH or pass --nfhs5-path to the authorized local IABR7EFL.DTA")
    return Path(value)


def suppressed(count: int, minimum: int):
    return int(count) if count == 0 or count >= minimum else f"<{minimum} (suppressed)"


def print_qa(qa: list) -> None:
    for item in qa:
        print(f"  {item['status']} {item['check']} {item['detail']}")
