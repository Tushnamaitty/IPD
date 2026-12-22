"""A12: rebuild V2's delivery-history columns as if the survey recalled fewer months.

The history rules stay A4's ``build_history_features``. A birth older than the
window (v008 - b3 > window) is recoded in the roster to a birth with no
institutional record, which is how A4 already treats history it cannot see
("older births outside survey recall"). Index births, their own m15 and the
outcome are untouched, so the cohort and the target do not change.
"""
from __future__ import annotations

import pandas as pd

import common  # noqa: F401  (sets sys.path)
from a4_history import (HAS_ANY_FEATURE, HISTORY_FEATURE, HISTORY_LEVELS, QUALITY_FEATURE, UNOBSERVED_HISTORY,
                        build_history_features)

HISTORY_COLUMNS = (HISTORY_FEATURE, HAS_ANY_FEATURE, QUALITY_FEATURE)
NO_INSTITUTIONAL_RECORD = 10     # m15 "home": in the timeline, never counted as institutional


def months_before_interview(frame: pd.DataFrame) -> pd.Series:
    months = pd.to_numeric(frame["v008"], errors="coerce") - pd.to_numeric(frame["b3"], errors="coerce")
    if months.isna().any() or (months < 0).any():
        raise ValueError("v008 - b3 is missing or negative")
    return months


def truncated_history(raw: pd.DataFrame, cohort: pd.DataFrame, window_months: int) -> pd.DataFrame:
    roster = raw.copy()
    hidden = months_before_interview(roster).gt(window_months) & roster["b19"].between(0, 59)
    roster.loc[hidden, "m15"] = NO_INSTITUTIONAL_RECORD
    roster.loc[hidden, "m17"] = 0
    features, _ = build_history_features(roster, cohort)
    return features


def level_migration(full: pd.Series, truncated: pd.Series) -> pd.DataFrame:
    """Counts for every (full-window level, truncated level) pair that occurs."""
    table = pd.crosstab(pd.Series(full.to_numpy(), name="level_full_window"),
                        pd.Series(truncated.to_numpy(), name="level_truncated"))
    rows = table.stack().rename("n_births").reset_index()
    rows = rows[rows["n_births"] > 0].copy()
    order = {level: i for i, level in enumerate(HISTORY_LEVELS)}
    rows["changed_level"] = rows["level_full_window"] != rows["level_truncated"]
    rows["moved_to_unobserved"] = rows["changed_level"] & rows["level_truncated"].eq(UNOBSERVED_HISTORY)
    return rows.sort_values(["level_full_window", "level_truncated"], key=lambda s: s.map(order)).reset_index(drop=True)
