"""A11 features: preceding birth interval (b11) and facility transition (m15).

Both use only the index birth and strictly earlier births of the same mother.
The timeline rules (recall window, institutional codes, strict b3 ordering,
validation) are A4's, imported from a4_history / a4_facility_detail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common  # noqa: F401  (sets sys.path)
from a4_facility_detail import INSTITUTIONAL_CODES, facility_broad_class
from a4_history import _validate_index, _validate_roster

INTERVAL_FEATURE = "preceding_birth_interval_band"
NO_PRECEDING = "no_preceding_interval"
OPEN_BAND = "60m_plus"

TRANSITION_FEATURE = "facility_transition"
NOT_OBSERVABLE = "not_observable"
TRANSITIONS = {
    ("public", "private"): "public_to_private",
    ("private", "public"): "private_to_public",
    ("public", "public"): "stayed_public",
    ("private", "private"): "stayed_private",
}


def preceding_interval_band(cohort: pd.DataFrame, upper_months: dict) -> pd.Series:
    """Band b11; births with no earlier delivery get their own level. Nothing is imputed."""
    months = pd.to_numeric(cohort["b11"], errors="coerce")
    if (months >= 900).any() or (months < 0).any():
        raise ValueError("b11 has special or negative codes; inspect before banding")
    if months[pd.to_numeric(cohort["bord"]).eq(1)].notna().any():
        raise ValueError("A first birth has a preceding interval")
    # Birth order > 1 without b11 is legitimate only for later-born multiples of a first delivery.
    unexplained = months.isna() & pd.to_numeric(cohort["bord"]).gt(1) & ~pd.to_numeric(cohort["b0"]).ge(2)
    if unexplained.any():
        raise ValueError("b11 is missing on a higher-order birth that is not a later-born multiple")
    labels = list(upper_months)
    band = pd.cut(months, [-np.inf, *upper_months.values(), np.inf], labels=[*labels, OPEN_BAND]).astype("object")
    return band.where(months.notna(), NO_PRECEDING).astype("string").rename(INTERVAL_FEATURE)


def check_b11_is_preceding(raw: pd.DataFrame, cohort: pd.DataFrame) -> dict:
    """Rebuild the interval from strictly earlier b3 values and compare with b11."""
    dates = raw[["caseid", "b3"]].drop_duplicates().sort_values(["caseid", "b3"])
    dates["previous"] = dates.groupby("caseid")["b3"].shift(1)
    merged = cohort[["caseid", "b3", "b11"]].merge(dates, on=["caseid", "b3"], how="left", validate="m:1")
    gap = merged["b3"] - merged["previous"] - merged["b11"]
    return {"same_missingness": bool((merged["previous"].isna() == merged["b11"].isna()).all()),
            "max_abs_difference_months": float(gap.abs().max())}


def facility_transition(raw: pd.DataFrame, cohort: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Sector of the most recent strictly earlier institutional birth -> sector of the index birth."""
    roster = _validate_roster(raw)
    index = _validate_index(cohort, include_other_unknown_sector=True)
    births = roster[roster["b19"].between(0, 59) & roster["b3"].notna() & roster["m15"].isin(INSTITUTIONAL_CODES)].copy()
    births["sector"] = facility_broad_class(births["m15"]).astype("object")
    blocks = births.groupby(["caseid", "b3"])["sector"].agg(["first", "nunique"]).sort_index()
    # Same-month births are one delivery; if their sectors disagree the sector is undetermined.
    blocks["sector"] = blocks["first"].where(blocks["nunique"].eq(1), "mixed")
    previous = blocks.groupby(level="caseid")["sector"].shift(1)
    keys = pd.MultiIndex.from_frame(index[["caseid", "b3"]])
    if not keys.isin(previous.index).all():
        raise RuntimeError("Index births are missing from the institutional timeline")
    before = previous.reindex(keys).to_numpy(dtype=object)
    now = facility_broad_class(index["m15"]).to_numpy(dtype=object)
    level = [TRANSITIONS.get((b, n), NOT_OBSERVABLE) for b, n in zip(before, now)]
    has_previous = pd.notna(before)
    feature = pd.Series(level, index=cohort.index, dtype="string", name=TRANSITION_FEATURE)
    return feature, {
        "n_with_earlier_institutional_birth": int(has_previous.sum()),
        "n_sector_undetermined": int((has_previous & feature.eq(NOT_OBSERVABLE).to_numpy()).sum()),
        "has_previous": has_previous,
    }
