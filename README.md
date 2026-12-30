# credit-forecast-bench

**An open benchmark for credit forecasting models, scored in dollars.**

## Run it

```bash
git clone https://github.com/MAKaminski/credit-forecast-bench && cd credit-forecast-bench && pip install -e ".[dev]" && cfb leaderboard run
```

No download and no account. It takes a few seconds.

## Why

Most credit benchmarks stop at AUC. A lender needs to know two other things: at the same number of approvals, how many loans go bad, and how many dollars is that worth?

- **Same approvals for every model.** Each one approves the lowest-risk 40%, so the comparison is fair.
- **Later loans only.** Models train on early months and get tested on later ones, the way they get used.
- **Dollars, with a range.** Every gain comes with a 95% range against the old rule: one cutoff on one score.

## Leaderboard

`synthetic-installment`, 40% approved. Simulated loans: $0.12 earned per dollar on a good loan, $0.65 lost per dollar on a bad one.

| Model | Bad rate | Value per 10,000 applicants | Gain over one-score cutoff (95% range) | AUC |
|---|---|---|---|---|
| random-forest | 3.40% | $3,428,683 | $148,338 (-$96,301 to $350,021) | 0.705 |
| logistic | 3.70% | $3,320,240 | $39,895 (-$134,625 to $209,059) | 0.711 |
| gradient-boosting | 3.84% | $3,299,188 | $18,843 (-$145,216 to $173,489) | 0.708 |
| one-score-cutoff | 4.03% | $3,280,345 | baseline | 0.684 |

**Read the range, not the rank.** On this data no model clearly beats a single score cutoff, because every range includes zero. Finding real data and models where that changes is the work.

## Add something

A model is one function:

```python
@model("my-model")
def my_model():
    return SklearnModel(RandomForestClassifier())
```

A dataset is one function that returns a `Dataset`. Start with a [good first issue](https://github.com/MAKaminski/credit-forecast-bench/labels/good%20first%20issue) and read [CONTRIBUTING.md](CONTRIBUTING.md).

## Commands

| Command | Does |
|---|---|
| `cfb leaderboard run` | Train, test and rank every model |
| `cfb leaderboard run --model logistic --approval-rate 0.6` | One model, different approval rate |
| `cfb leaderboard run --out results.json` | Also save the rows, package versions, date and seed. Add `--force` to replace the file |
| `cfb models list` / `cfb datasets list` | Show what is registered |

Add `--json` to any of them to print JSON.

## Related work

- [PaMIR](https://arxiv.org/abs/2610.03259): 19 public credit-default datasets scored on AUC. Go there for breadth. This repo adds loan dates and dollars.
- [OptBinning](https://github.com/guillermo-navas-palencia/optbinning): scorecards and binning.

## Limits

- One dataset today, and it is simulated.
- A bad loan loses a fixed share of the amount. Timing of losses and discounting are not in yet.
- This is research code, not a lending decision tool.

Apache-2.0. Maintained by Michael Kaminski.
