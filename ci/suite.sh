#!/usr/bin/env bash
# suite.sh <name> <shard> <shards>: every n-th test file of trees/<name>, one summary line per failure
set -uo pipefail
py="$PWD/envs/$1/bin/python"; out="$PWD/out"; mkdir -p "$out"
cd "trees/$1"
mapfile -t files < <(ls tests/test_*.py | awk -v s="$2" -v n="$3" 'NR % n == s % n')
"$py" -m pytest -p no:cacheprovider -o addopts="" --timeout=300 --tb=short -q -rfE --durations=8 "${files[@]}" 2>&1 | tee "$out/suite_$1_$2.log" | tail -n 150
echo "SUMMARY $1 shard $2: $(tail -n 1 "$out/suite_$1_$2.log")"
grep -E '^(FAILED|ERROR) ' "$out/suite_$1_$2.log" | sed 's/ - .*//' | sort > "$out/failed_$1_$2.txt"
{ echo '```'; tail -n 1 "$out/suite_$1_$2.log"; cat "$out/failed_$1_$2.txt"; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
exit 0  # some tests need what a runner lacks; compare the failures with those of main
