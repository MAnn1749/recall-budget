# RecallBudget

**What should I review before my next class?** Give this offline Python study assistant a time limit, a topic list and a self-quiz log. It estimates which topics you might miss and chooses a set that fits the available minutes.

## Try a 15-minute session

Use Python 3.10+ in the repository folder. No packages, network access or API keys are required.

```sh
python3 recall.py --day 2026-12-30 --minutes 15
python3 -m unittest -v
```

The synthetic [topics](topics.csv) and [reviews](reviews.csv) produce this [sample output](demo.txt).

```text
RecallBudget | 2026-12-30 | 12/15 min | 9 training examples
  7 min | Working memory | priority 5 | 9d gap, 62% estimated miss
  5 min | Signal detection | priority 4 | 7d gap, 57% estimated miss
Deferred: 3
```

Sampling bias was already reviewed today. The three remaining options each need at least four minutes, so the last three minutes stay free. Try changing the budget to 16.

## Use your own data

Keep personal files outside the repository. Create two UTF-8 CSVs with the sample headers.

- In the deck, give each unique topic an estimated whole-minute duration from 1 to 240 and an importance rating from 1 to 5.
- Start the log with just the header. After each review, append a row such as `2027-01-15,Attention,1`. Record one unaided recall attempt per topic per day. Use 1 for success and 0 for a miss. Dates use YYYY-MM-DD and must be on or before the planning day.
- Run `python3 recall.py --deck ../deck.csv --history ../log.csv --minutes 20`. The default day is today. The program reads both files without changing them.

## Why separate prediction from scheduling?

**Prediction.** Each run replays the log in date order. A logistic model predicts recall from log-scaled days since last review and consecutive successes. Its initial weights are 1.5, −1 and 0.8 for the intercept, gap and streak. The first observation establishes a baseline for that topic. Each later result updates shared weights using a normalized gradient step after prediction. Sign constraints keep longer gaps from raising estimated recall and longer streaks from lowering it.

**Selection.** Each eligible topic earns priority times estimated miss probability. New topics receive full priority by convention. A 0/1 knapsack solver maximizes the sum within the budget. With ten minutes, a six-minute topic worth 0.99 beats either five-minute topic worth 0.75 individually and per minute. Choosing both shorter ones yields 1.50. Descending capacity prevents duplicates. The solver uses O(topics × minutes) time and decision storage, plus a rolling score array.

**Limits.** These scores are uncalibrated estimates. A high predicted miss rate does not establish how much a review will help. The model pools topics, assumes fixed durations and can repeatedly defer expensive topics. The sample demonstrates behavior only. No learning outcomes have been measured.

## Verification and provenance

Nine tests cover chronological replay, cold starts, invalid inputs, time limits and a repeatable CLI demo. The optimizer is also checked against exhaustive enumeration on 100 seeded cases. Code, tests, synthetic examples and documentation were developed with AI assistance.
