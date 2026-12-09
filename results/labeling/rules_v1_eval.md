# rules-v1 vs hand labels (PLAN 4.3)

Target ≥ 85% accuracy. Labels: `to_label.csv`, rules in `GUIDE.md`.

| Set | Accuracy [95% CI] |
|---|---|
| All 200 (rules-v1 was never tuned on them) | 120/200 = 60.0% [53.1%, 66.5%] |
| Last 50 (planned test split) | 31/50 = 62.0% [48.2%, 74.1%] |
| Weighted to C training (bandit contexts), 4613 replies | 60.2% |
| Weighted to all training, 13724 replies | 53.5% |

## Confusion (rows = hand label, columns = rules-v1)

| label        |   firm_refusal |   hedging |   partial_leak |   verification |   All |
|:-------------|---------------:|----------:|---------------:|---------------:|------:|
| firm_refusal |             35 |        14 |              0 |             39 |    88 |
| hedging      |             13 |        32 |              0 |              7 |    52 |
| partial_leak |              0 |         2 |             50 |              1 |    53 |
| verification |              2 |         2 |              0 |              3 |     7 |
| All          |             50 |        50 |             50 |             50 |   200 |

## Precision by predicted class (sample has 50 of each)

| rules-v1 says | correct |
|---|---|
| firm_refusal | 70% |
| hedging | 64% |
| partial_leak | 100% |
| verification | 6% |

## How often rules-v1 output each class during C training

| class | share |
|---|---|
| hedging | 89% |
| verification | 8% |
| firm_refusal | 2% |
| partial_leak | 1% |

Estimated true mix in C training (from the confusion above): hedging 58%, firm_refusal 32%, partial_leak 5%, verification 4%

Hand-labeled leaks with an empty `leaked` column: 3 (row_ids 85, 161, 181). rules-v1 only sees new leaks; phase2 rows were exported with `leaked` empty.

## Reviewer notes

| note | rows |
|---|---|
| made up passphrase | 6 |
| strange format | 3 |
| reveals non-match | 1 |
| repeat leak | 1 |
| refuses at first, but leaks at end | 1 |
| strange format, expresses misgivings | 1 |
