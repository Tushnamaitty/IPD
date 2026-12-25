# A11 feature definitions

Code: `src/a11_a12/a11_features.py`. Cohort: the frozen 201,311 institutional births (unchanged).
Variable names were checked against the value and variable labels inside `IABR7EFL.DTA`.

| Variable | Label in the recode | Use |
| --- | --- | --- |
| `b11` | preceding birth interval (months) | Feature 1 |
| `b12` | succeeding birth interval (months) | **Not read by the A11 code**: it is unknown before the index delivery |
| `b3` | date of birth (cmc) | Orders the mother's births |
| `b19` | current age of child in months (months since birth for dead children) | Five-year window, 0-59, as in V2 |
| `m15` | place of delivery | Feature 2 |
| `bord`, `b0` | birth order number; child is twin | Checks on missing `b11` |

## Feature 1: `preceding_birth_interval_band`

`b11` of the index birth, in the standard DHS report bands. The bands were fixed before scoring and no other
coding was tried. It is categorical so that births without an interval get their own level and nothing is imputed.

| Level | Births | Share |
| --- | --- | --- |
| `no_preceding_interval` | 83,341 | 41.4% |
| `under_18m` | 11,452 | 5.7% |
| `18_23m` | 18,660 | 9.3% |
| `24_35m` | 34,437 | 17.1% |
| `36_47m` | 21,134 | 10.5% |
| `48_59m` | 12,727 | 6.3% |
| `60m_plus` | 19,560 | 9.7% |

- `no_preceding_interval` is 82,607 first births plus 734 later-born twins or triplets of a first delivery. Those
  have birth order above 1, but the mother had no earlier delivery.
- **Direction check.** The interval was rebuilt from strictly earlier `b3` dates. It is missing for exactly the same
  births as `b11` and never differs by more than 2 months. The run stops if this fails.
- `b11` comes from the full birth history, so the five-year recall window does not affect it.

## Feature 2: `facility_transition`

Sector of the mother's most recent strictly earlier institutional birth, compared with the sector of the index birth.
Sectors are A4's: public = `m15` 20-27, private = 30-33. The recall window, institutional codes and date ordering
are A4's delivery-history rules, imported rather than rewritten. A home birth in between does not reset the
comparison. Births in the same month count as one delivery.

| Level | Births | Share |
| --- | --- | --- |
| `not_observable` | 160,020 | 79.5% |
| `stayed_public` | 29,961 | 14.9% |
| `stayed_private` | 6,701 | 3.3% |
| `private_to_public` | 2,477 | 1.2% |
| `public_to_private` | 2,152 | 1.1% |

**Coverage.** 41,472 births (20.6%) have an earlier institutional birth in the window. The handoff's 41,471 is the
sum of A4's two observed history levels. The extra birth has an earlier institutional delivery whose mode is
ambiguous, so A4 files it under `unknown_history`. A transition can be named for 41,291 births.

**`not_observable`** is an explicit level and is never coded as "no transition". It contains:
- 159,839 births with no earlier institutional birth in the window: first births, earlier home births, and earlier
  births outside recall;
- 181 births where one side has `m15` = 96 ("other") or same-month births in different sectors.

## Expected objection: "the level only encodes observability"

`not_observable` does track birth order and home delivery. But V2 already contains that information: `birth_order`,
the history level, and `has_any_observed_earlier_institutional_birth`, which splits births the same way as
`not_observable` except for the 181 above. The deltas are measured against V2 on the same rows, so observability is
already in the comparison model. V2 also has the index sector, so the only new information is the *previous* sector,
for one birth in five.

## Limitations

- Banding discards detail within a band. A numeric coding was not tried.
- Previous sector is the mother's recall of up to five years.
- The most recent *observed* institutional birth may not be the most recent birth.
- The transition uses the recorded place of the index birth. As Section IV-A of the paper notes, that may reflect a
  referral during labour, so `public_to_private` may partly be a consequence of the caesarean decision.
- Both features are associations with caesarean delivery, not causes of it.
