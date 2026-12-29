# Contributing

Small PRs are welcome, including your first one.

1. **Pick an issue** and comment that you're taking it. No reply needed, go ahead and start.
2. **Set up:** `pip install -e ".[dev]"`
3. **Make one change per PR.** One model, one dataset or one metric.
4. **Run** `pytest -q` and `cfb leaderboard run`, and paste the table in the PR.

## Rules

- **A model** goes in `src/cfbench/models/`. The registry tests pick it up on their own. Fix the random seed. If it needs a new package, make it an optional extra in `pyproject.toml`.
- **A dataset** goes in `src/cfbench/datasets/`. Link the source and quote the license. Do not commit data files; download on first use and check the hash. Use only features known when the loan was made.
- **Never** add private, employer or customer data.
- **A result that loses is still a result.** Models that don't beat the baseline get merged too.
- **AI tools are fine.** You own every line, so be ready to explain it.

## Review

Every PR gets read by a person. The bar is: tests pass, the number can be reproduced, and the license is clear.

Be decent to people. Criticize the code, not the person.
