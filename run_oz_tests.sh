#!/usr/bin/env bash
# Runs the Oz test programs, four at a time (each needs 1-3 GB of GPU memory):
#   ./run_oz_tests.sh [quick]        BUILD=build directory (default build-host), JOBS=parallel jobs
cd "$(dirname "$0")/${BUILD:-build-host}/tests" || exit 1
export O=$(mktemp -d) MODE=${1:-full}
run() {
  case $1 in
    chol*) ./test_dpftrf_oz $MODE ${1#chol} ;;
    *)     if [ $MODE = quick ]; then ./test_dlevel3_oz $1 quick; else ./test_dlevel3_oz $1; fi ;;
  esac > $O/$1.txt 2>&1
  rc=$?
  { echo "== $1"; grep FAIL: $O/$1.txt | head -5; tail -4 $O/$1.txt | grep -E "runs|worst|api|options|PASSED|FAILED"; } > $O/$1.sum
  cat $O/$1.sum
  return $rc
}
export -f run
printf '%s\n' chol0 chol1 chol2 chol3 pftrs pftri sfrk sfr2k sfmm pftrf api options | xargs -P ${JOBS:-4} -I{} bash -c 'run {}'
rc=$?
rm -r "$O"
[ $rc = 0 ] && echo "ALL OK" || echo "SOME TESTS FAILED"
exit $rc
