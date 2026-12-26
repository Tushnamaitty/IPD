"""Synthetic tests only; no NFHS records."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as c  # noqa: E402
from a11_features import (NO_PRECEDING, NOT_OBSERVABLE, check_b11_is_preceding, facility_transition,  # noqa: E402
                          preceding_interval_band)
from a12_truncation import HISTORY_COLUMNS, level_migration, truncated_history  # noqa: E402
from a4_history import (HISTORY_FEATURE, FIRST_RECORDED_LIVE_BIRTH as FIRST, UNOBSERVED_HISTORY as UNOBS,  # noqa: E402
                        NO_OBSERVED_PREVIOUS_INSTITUTIONAL_CS as NO_CS, OBSERVED_PREVIOUS_INSTITUTIONAL_CS as CS,
                        build_history_features)
from run_a11 import apply_a8_rule  # noqa: E402

UPPER = {"under_18m": 17, "18_23m": 23, "24_35m": 35, "36_47m": 47, "48_59m": 59}
INST = list(range(20, 28)) + list(range(30, 34)) + [96]


def roster(births):
    """births: (caseid, months before interview, m15, m17[, b0]); oldest first within a mother."""
    rows = []
    for item in births:
        caseid, age, m15, m17 = item[:4]
        rows.append({"caseid": caseid, "b3": 1440 - age, "v008": 1440, "b19": age, "m15": m15, "m17": m17,
                     "b0": item[4] if len(item) > 4 else 0})
    frame = pd.DataFrame(rows)
    frame["bord"] = frame.groupby("caseid").cumcount() + 1
    frame["bidx"] = frame.groupby("caseid").cumcount(ascending=False) + 1
    dates = frame[["caseid", "b3"]].drop_duplicates()
    dates["prev"] = dates.groupby("caseid")["b3"].shift(1)
    frame["b11"] = frame["b3"] - frame.merge(dates, on=["caseid", "b3"], how="left")["prev"]
    outside = frame["b19"] > 59
    frame.loc[outside, ["m15", "m17"]] = np.nan
    return frame


def institutional(frame):
    return frame[frame["m15"].isin(INST)].reset_index(drop=True)


def random_roster(seed, mothers=400):
    rng = np.random.default_rng(seed)
    births = []
    for m in range(mothers):
        for age in sorted(rng.choice(90, size=rng.integers(1, 5), replace=False), reverse=True):
            births.append((f"m{m}", int(age), int(rng.choice([11, 21, 25, 31, 96])), int(rng.integers(0, 2))))
    return roster(births)


class A11Features(unittest.TestCase):
    def transition(self, births):
        raw = roster(births)
        return facility_transition(raw, institutional(raw))[0].tolist()

    def test_all_levels(self):
        self.assertEqual(self.transition([("a", 40, 21, 0), ("a", 5, 31, 1)]), [NOT_OBSERVABLE, "public_to_private"])
        self.assertEqual(self.transition([("a", 40, 31, 0), ("a", 5, 25, 1)])[1], "private_to_public")
        self.assertEqual(self.transition([("a", 40, 21, 0), ("a", 5, 25, 1)])[1], "stayed_public")
        self.assertEqual(self.transition([("a", 40, 33, 0), ("a", 5, 31, 1)])[1], "stayed_private")

    def test_unobservable_is_not_no_transition(self):
        self.assertEqual(self.transition([("a", 40, 11, 0), ("a", 5, 21, 1)]), [NOT_OBSERVABLE])   # home before
        self.assertEqual(self.transition([("a", 70, 21, 0), ("a", 5, 21, 1)]), [NOT_OBSERVABLE])   # outside recall
        self.assertEqual(self.transition([("a", 40, 96, 0), ("a", 5, 21, 1)])[1], NOT_OBSERVABLE)  # sector unknown

    def test_most_recent_institutional_birth_is_used(self):
        births = [("a", 50, 31, 0), ("a", 30, 21, 0), ("a", 15, 11, 0), ("a", 2, 31, 0)]
        self.assertEqual(self.transition(births)[-1], "public_to_private")

    def test_same_month_births_are_not_previous(self):
        self.assertEqual(self.transition([("a", 5, 21, 0, 1), ("a", 5, 21, 0, 2)]), [NOT_OBSERVABLE] * 2)

    def test_later_births_never_change_a_feature(self):
        raw = random_roster(1)
        cohort = institutional(raw)
        latest = raw.groupby("caseid")["b3"].transform("max").eq(raw["b3"])
        changed = raw.copy()
        changed.loc[latest & changed["m15"].notna(), "m15"] = 31
        earlier = ~cohort["b3"].eq(cohort["caseid"].map(raw.groupby("caseid")["b3"].max())).to_numpy()
        self.assertGreater(earlier.sum(), 50)
        before, after = facility_transition(raw, cohort)[0], facility_transition(changed, cohort)[0]
        self.assertEqual(before[earlier].tolist(), after[earlier].tolist())

    def test_transition_matches_brute_force(self):
        raw = random_roster(2)
        cohort = institutional(raw)
        sector = lambda code: "public" if 20 <= code <= 27 else "private" if 30 <= code <= 33 else "other"
        expected = []
        for row in cohort.itertuples():
            prior = raw[(raw.caseid == row.caseid) & (raw.b3 < row.b3) & raw.m15.isin(INST) & (raw.b19 <= 59)]
            pair = (sector(prior.sort_values("b3").iloc[-1].m15), sector(row.m15)) if len(prior) else ("other", "")
            expected.append(NOT_OBSERVABLE if "other" in pair else
                            f"stayed_{pair[1]}" if pair[0] == pair[1] else f"{pair[0]}_to_{pair[1]}")
        self.assertEqual(facility_transition(raw, cohort)[0].tolist(), expected)

    def test_interval_bands_and_own_level(self):
        frame = pd.DataFrame({"b11": [np.nan, 17, 18, 23, 24, 59, 60, 200, np.nan], "bord": [1, 2, 2, 2, 2, 2, 2, 2, 2],
                              "b0": [0, 0, 0, 0, 0, 0, 0, 0, 2]})
        self.assertEqual(preceding_interval_band(frame, UPPER).tolist(),
                         [NO_PRECEDING, "under_18m", "18_23m", "18_23m", "24_35m", "48_59m", "60m_plus", "60m_plus", NO_PRECEDING])

    def test_interval_refuses_bad_codes(self):
        for b11, bord in ((997, 2), (np.nan, 2), (20, 1)):
            with self.assertRaises(ValueError):
                preceding_interval_band(pd.DataFrame({"b11": [b11], "bord": [bord], "b0": [0]}), UPPER)

    def test_direction_check_catches_succeeding_interval(self):
        raw = roster([("a", 50, 21, 0), ("a", 20, 21, 0), ("a", 5, 21, 0)])
        self.assertTrue(check_b11_is_preceding(raw, raw)["same_missingness"])
        wrong = raw.assign(b11=-raw.groupby("caseid")["b3"].diff(-1))
        self.assertFalse(check_b11_is_preceding(raw, wrong)["same_missingness"])


class A12Truncation(unittest.TestCase):
    def test_window_boundary_and_levels(self):
        raw = roster([("a", 36, 21, 1), ("a", 5, 21, 0), ("b", 37, 21, 1), ("b", 5, 21, 0), ("d", 30, 21, 0), ("d", 5, 21, 0)])
        got = truncated_history(raw, raw, 36)[HISTORY_FEATURE].tolist()
        self.assertEqual(got, [FIRST, CS, FIRST, UNOBS, FIRST, NO_CS])

    def test_wide_window_is_identical_to_v2_history(self):
        raw = random_roster(3)
        cohort = institutional(raw)
        pd.testing.assert_frame_equal(truncated_history(raw, cohort, 999), build_history_features(raw, cohort)[0])

    def test_truncation_matches_brute_force_and_keeps_inputs(self):
        raw = random_roster(4)
        cohort, untouched = institutional(raw), raw.copy()
        for window in (36, 24):
            expected = []
            for row in cohort.itertuples():
                prior = raw[(raw.caseid == row.caseid) & (raw.b3 < row.b3) & raw.m15.isin(INST) & (raw.v008 - raw.b3 <= window)]
                expected.append(FIRST if row.bord == 1 else CS if (prior.m17 == 1).any() else NO_CS if len(prior) else UNOBS)
            self.assertEqual(truncated_history(raw, cohort, window)[HISTORY_FEATURE].tolist(), expected)
        pd.testing.assert_frame_equal(raw, untouched)

    def test_migration_counts(self):
        table = level_migration(pd.Series([CS, CS, NO_CS, FIRST]), pd.Series([UNOBS, CS, UNOBS, FIRST]))
        self.assertEqual(table["n_births"].sum(), 4)
        self.assertEqual(table.loc[table["moved_to_unobserved"], "n_births"].sum(), 2)


class Contracts(unittest.TestCase):
    def test_a9_seeds_are_refused(self):
        config, a8, _ = c.load_configs()
        for seed in (11, 22, 33, 44, 55, 1):
            with self.assertRaises(ValueError):
                c.assert_development_seed(seed, config, a8)
        self.assertEqual(sorted(config["a11"]["seeds"]), sorted(a8["split"]["seeds"]))

    def test_frozen_settings_and_v2_columns(self):
        _, a8, recorded = c.load_configs()
        params = c._model_params(a8, recorded)["xgboost"]
        self.assertEqual((params["n_estimators"], params["max_depth"], params["learning_rate"]), (200, 4, 0.05))
        v2 = c.v2_manifest()
        self.assertEqual(len(v2.numerical + v2.categorical), 13)
        self.assertEqual(len(c.v2_manifest(dropped=HISTORY_COLUMNS).categorical), len(v2.categorical) - 3)

    def rule(self, deltas):
        rows = [{"seed": s, "arm": a, "n_added_features": n, "delta_roc_auc": d[0], "delta_pr_auc": d[1]}
                for a, n, ds in deltas for s, d in zip((42, 7, 2026, 99), ds)]
        _, a8, _ = c.load_configs()
        return apply_a8_rule(pd.DataFrame(rows), a8["decision_rule"], [42, 7, 2026, 99])

    def test_rule_needs_both_metrics_on_every_seed(self):
        good, bad = (0.005, 0.010), (0.02, 0.0099)
        self.assertEqual(self.rule([("x", 1, [good] * 3 + [bad])])["passing"], [])
        result = self.rule([("x", 1, [good] * 4), ("both", 2, [(0.1, 0.1)] * 4)])
        self.assertEqual(result, {"passing": ["both", "x"], "preferred": ["x"]})


if __name__ == "__main__":
    unittest.main()
