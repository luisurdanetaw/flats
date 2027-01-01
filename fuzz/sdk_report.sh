#!/usr/bin/env bash
# One GitHub issue per thing that failed in a nightly SDK run.
#
#   fuzz/sdk_report.sh DIRECTORY RUN_URL
#
# DIRECTORY holds the failure files of every job, <job>/<what failed>.txt. An
# issue already open for the same thing gets a comment instead. Needs `gh`.
set -euo pipefail
dir=$1 url=$2
declare -A numbers

# Never at the end of a pipe: `numbers` would be lost with the subshell, and
# the second job to fail the same way would open a second issue.
report() { # NAME BODY
  local title="Nightly SDK fuzz: $1 failed" body=$2
  if [ -z "${numbers[$1]:-}" ]; then
    numbers[$1]=$(gh issue list --state open --limit 500 --json number,title \
      | jq -r --arg t "$title" 'map(select(.title == $t))[0].number // empty')
  fi
  if [ -n "${numbers[$1]}" ]; then
    gh issue comment "${numbers[$1]}" --body "$body"
  else
    local made
    made=$(gh issue create --title "$title" --label bug --label sdk --body "$body")
    numbers[$1]=${made##*/}
  fi
}

found=0
while IFS= read -r -d '' file; do
  found=1
  # Backticks in the output must not end the code block.
  body=$(printf 'Found by %s\n\nJob: %s. The workloads and the full output are in its artifacts.\n\n~~~~\n%s\n~~~~\n' \
    "$url" "$(basename "$(dirname "$file")")" "$(head -c 30000 "$file")")
  report "$(basename "$file" .txt)" "$body"
done < <(find "$dir" -name '*.txt' -print0 2>/dev/null | sort -z)

if [ $found = 0 ]; then
  report "the job itself" "It failed without a report; see the log: $url"
fi
