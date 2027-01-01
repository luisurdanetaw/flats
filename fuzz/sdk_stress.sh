#!/usr/bin/env bash
# The lifecycle stress tests of the Python, Node and Java SDKs, for longer.
#
#   fuzz/sdk_stress.sh          # 100 rounds of each test
#   fuzz/sdk_stress.sh 1000     # what the nightly runs
#
# A failure leaves its output in target/sdk-stress-failures/<SDK> lifecycle.txt.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export FLATS_STRESS_ROUNDS=${1:-100}
failures=$PWD/target/sdk-stress-failures
rm -rf "$failures"
mkdir -p "$failures"

cargo build -q --release --locked -p flats-c -p flats-node || exit 1

# run NAME COMMAND...: keep the output only if it fails.
run() {
  local name=$1 log="$failures/$1.txt"
  shift
  if "$@" >"$log" 2>&1; then
    rm "$log"
    echo "ok $name"
  else
    echo "!! $name failed"
    cat "$log"
    return 1
  fi
}
python_sdk() { (cd sdk/python && python3 -m unittest tests.test_lifecycle_stress); }

pids=()
run "Python lifecycle" python_sdk & pids+=($!)
run "Node lifecycle" node --test sdk/node/test/lifecycle_stress.test.js & pids+=($!)
run "Java lifecycle" mvn -B -q -f sdk/java/pom.xml package -Dtest=LifecycleStressTest & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
