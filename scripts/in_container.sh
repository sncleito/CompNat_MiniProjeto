#!/usr/bin/env bash
# Runs inside the container: in_container.sh <run-name> <make-target> [VAR=value ...]
set -uo pipefail
name="$1"
shift
log="/work/logs/$name.log"
make "$@" >> "$log" 2>&1
code=$?
echo "# finished: $(date -Is) exit $code" >> "$log"
exit "$code"
