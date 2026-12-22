#!/usr/bin/env bash
# suite.sh <name>: all test files of trees/<name> in one process, as upstream runs them, one summary line per failure
set -uo pipefail
py="$PWD/envs/$1/bin/python"; out="$PWD/out"; mkdir -p "$out"
( cd "trees/$1" && "$py" -m pytest tests -p no:cacheprovider -o addopts="" --timeout=300 --tb=short -q -rfE --durations=8 ) > "$out/suite_$1.log" 2>&1
status=$?
tail -n 150 "$out/suite_$1.log"
"$py" ci/overlay.py check "$1" | tee "$out/overlay_$1.txt" || exit 1
grep -E '^(FAILED|ERROR) ' "$out/suite_$1.log" | sed 's/ - .*//' | sort > "$out/failed_$1.txt"
{ echo '```'; cat "$out/overlay_$1.txt"; tail -n 1 "$out/suite_$1.log"; cat "$out/failed_$1.txt"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
# Some tests need what a runner lacks, so failures (1) are compared with main's. Anything else means that tests did not run.
[ $status -le 1 ]
