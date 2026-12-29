#!/usr/bin/env bash
# Creates the public repo and its issues. Safe to run again: it skips what already exists.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="${1:-MAKaminski/credit-forecast-bench}"
gh auth status >/dev/null || { echo "Sign in first: gh auth login"; exit 1; }
if ! gh repo view "$REPO" >/dev/null 2>&1; then
  gh repo create "$REPO" --public --source . --remote origin --push \
    --description "An open benchmark for credit forecasting models, scored in dollars."
fi
gh repo edit "$REPO" --add-topic credit-risk --add-topic credit-scoring --add-topic benchmark --add-topic machine-learning --add-topic fintech
for l in "model:1d76db" "dataset:0e8a16" "metric:fbca04" "evaluation:5319e7" "tooling:c5def5"; do
  gh label create "${l%%:*}" --color "${l##*:}" --repo "$REPO" --force >/dev/null
done
REPO="$REPO" python3 - <<'PY'
import json, os, subprocess
repo = os.environ["REPO"]
have = json.loads(subprocess.check_output(["gh", "issue", "list", "-R", repo, "--state", "all", "--limit", "500", "--json", "title"]))
have = {i["title"] for i in have}
for issue in json.load(open("scripts/issues.json")):
    if issue["title"] in have:
        continue
    cmd = ["gh", "issue", "create", "-R", repo, "--title", issue["title"], "--body", issue["body"]]
    for label in issue["labels"]:
        cmd += ["--label", label]
    subprocess.run(cmd, check=True)
PY
echo "Live: https://github.com/$REPO"
