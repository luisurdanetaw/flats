#!/usr/bin/env bash
# Random workloads through every SDK: do they all give the C API's answers?
#
#   fuzz/sdk_diff.sh              # 10 workloads of 300 operations
#   fuzz/sdk_diff.sh 200 400      # 200 of 400
#   SDKS="python node" fuzz/sdk_diff.sh
#   FLATS_SIM_SEED_BASE=1234 fuzz/sdk_diff.sh 1 300   # replay seed 1234
#
# sdk/c/tests/random_workloads.rs makes the workloads and holds the C API to the
# Rust one; the conformance runner of each SDK (sdk/conformance) replays them.
# They stay in target/sdk-workloads. A failure names the file and the line, and
# leaves its output in target/sdk-failures/<what failed>.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export FLATS_SDK_SEEDS=${1:-10} FLATS_SDK_OPS=${2:-300}
export FLATS_SDK_OUT=$PWD/target/sdk-workloads
failures=$PWD/target/sdk-failures
rm -rf "$FLATS_SDK_OUT" "$failures"
mkdir -p "$failures"

# run NAME COMMAND...: keep the output only if it fails.
run() {
  local name=$1 log=$failures/$1.txt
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

cargo build -q --release --locked -p flats-c -p flats-node
run "C and Rust" cargo test -q --release --locked -p flats-c --test random_workloads || exit 1

export FLATS_CONFORMANCE=$FLATS_SDK_OUT
# Side by side: each has its own databases, and mostly waits for the disk.
pids=()
python_sdk() { (cd sdk/python && python3 -m unittest tests.test_conformance); }
for sdk in ${SDKS:-c python node java}; do
  case $sdk in
    c) run C cargo test -q --release --locked -p flats-c --test conformance & ;;
    python) run Python python_sdk & ;;
    node) run Node node --test --test-reporter=dot sdk/node/test/conformance.test.js & ;;
    java) run Java mvn -B -q -f sdk/java/pom.xml package -Dtest=ConformanceTest & ;;
    *) echo "no SDK called $sdk" >&2; exit 2 ;;
  esac
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
