#!/usr/bin/env bash
# NOT RUN by the assistant. Merges the open PRs in number order with merge commits.
# Each PR is first retargeted to main (its base branch is the previous PR's branch, or an already
# merged branch). No squash, no --admin, no branch deletion. Stops at the first failure.
# Usage: bash experiments/merge_all.sh [PR numbers in order]   (default: 33 34 35)
set -euo pipefail
REPO=amdjedkh/cardiac-mri-grounded-vlm
PRS=("${@:-33 34 35}")
read -r -a PRS <<< "${PRS[*]}"
for n in "${PRS[@]}"; do
  state=$(gh pr view "$n" --repo "$REPO" --json state -q .state)
  if [ "$state" != "OPEN" ]; then echo "PR #$n is $state, stopping."; exit 1; fi
  echo "== PR #$n: retarget to main"
  gh pr edit "$n" --repo "$REPO" --base main
  echo "== PR #$n: merge commit"
  gh pr merge "$n" --repo "$REPO" --merge
  git fetch origin main --quiet
done
echo "All merged: ${PRS[*]}"
