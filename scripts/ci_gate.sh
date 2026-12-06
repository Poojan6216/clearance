#!/usr/bin/env bash
# The body of the Clearance GitHub Action (action.yml), runnable anywhere `clearance` is on PATH.
#
#   capture the calibration calls -> label them -> certify -> gate the trace -> report -> replay
#
# With CLEARANCE_CI_CERTIFICATE set, the first three steps are skipped and that certificate gates
# the trace. Fails (exit 1) when a deciding certificate is EXPIRED or flagged RECERTIFY (a
# `PROBLEM:` line from `clearance report`), when the gate refuses or errors (exit 3), or when
# replay does not reproduce every verdict. HOLD and UNCERTIFIABLE verdicts do not fail CI: they
# are the gate working. Needs no key and no model: the configuration must be model-free.
set -uo pipefail

config="${CLEARANCE_CI_CONFIG:?set CLEARANCE_CI_CONFIG to a model-free clearance.yaml}"
trace="${CLEARANCE_CI_TRACE:?set CLEARANCE_CI_TRACE to the trace to gate}"
calls="${CLEARANCE_CI_CALLS:-}"
labels="${CLEARANCE_CI_LABELS:-}"
certificate="${CLEARANCE_CI_CERTIFICATE:-}"
work="${CLEARANCE_CI_WORKDIR:-.clearance-ci}"

ledger="$work/ledger.jsonl"
certs="$work/certs"
report="$work/report.md"
rm -rf "$work"
mkdir -p "$certs"

failures=()
output() { if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "$1=$2" >>"$GITHUB_OUTPUT"; fi; }
cl() { clearance --config "$config" "$@"; }
step() { echo "::group::clearance $1"; }
endstep() { echo "::endgroup::"; }

finish() {
  {
    echo
    if [ ${#failures[@]} -eq 0 ]; then
      echo "**Clearance CI: passed.** HOLD and UNCERTIFIABLE verdicts do not fail CI."
    else
      echo "**Clearance CI: failed.**"
      for reason in "${failures[@]}"; do echo "- $reason"; done
    fi
  } >>"$report"
  if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat "$report" >>"$GITHUB_STEP_SUMMARY"; fi
  output report "$report"
  output failed "$([ ${#failures[@]} -eq 0 ] && echo false || echo true)"
  if [ ${#failures[@]} -ne 0 ]; then
    for reason in "${failures[@]}"; do echo "::error title=Clearance::$reason"; done
    exit 1
  fi
  exit 0
}

abort() {
  failures+=("$1")
  printf '## Clearance report\n\nThe run stopped before a report could be written.\n' >"$report"
  finish
}

if [ -z "$certificate" ]; then
  : "${calls:?set CLEARANCE_CI_CALLS (calibration calls) or CLEARANCE_CI_CERTIFICATE}"
  : "${labels:?set CLEARANCE_CI_LABELS (their labels) or CLEARANCE_CI_CERTIFICATE}"
  step capture
  cl capture --ledger "$ledger" "$calls" || abort "capture of $calls failed (see the log above)"
  endstep
  step label
  cl label --ledger "$ledger" "$labels" || abort "label of $labels failed (see the log above)"
  endstep
  step certify
  cl certify --ledger "$ledger" --certs-dir "$certs"
  code=$?
  endstep
  # 0: some role certified; 2: none did (the certificate is still written and gates as
  # UNCERTIFIABLE); 3: the ledger could not calibrate at all.
  [ "$code" -le 2 ] || abort "certify failed with exit $code (see the log above)"
  certificate="$(ls -t "$certs"/*.json | head -n 1)"
else
  # Replay and report find a certificate at <certs-dir>/<cert_id>.v<version>.json.
  name="$(python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); print("%s.v%s.json" % (c["cert_id"], c["version"]))' "$certificate")" ||
    abort "$certificate is not a readable certificate"
  cp "$certificate" "$certs/$name"
  certificate="$certs/$name"
fi
output certificate "$certificate"

step gate
cl gate --ledger "$ledger" --certificate "$certificate" --trace "$trace" | tee "$work/verdicts.txt"
gate_code=${PIPESTATUS[0]}
endstep
output gate-exit "$gate_code"
if [ "$gate_code" -ge 3 ]; then
  failures+=("the gate refused or errored on $trace (exit $gate_code): a configuration or integrity fault, see the verdict blocks")
fi

step report
cl report --ledger "$ledger" --certs-dir "$certs" --format markdown --out "$report" 2>"$work/report.err"
report_code=$?
cat "$work/report.err" >&2
endstep
if [ "$report_code" -ne 0 ]; then
  failures+=("clearance report failed with exit $report_code")
  [ -f "$report" ] || printf '## Clearance report\n\nNo report was written.\n' >"$report"
fi
while IFS= read -r line; do
  failures+=("${line#PROBLEM: }")
done < <(grep '^PROBLEM: ' "$work/report.err" || true)

step replay
cl replay --ledger "$ledger" --certs-dir "$certs" 2>&1 | tee "$work/replay.txt"
replay_code=${PIPESTATUS[0]}
endstep
if [ "$replay_code" -ne 0 ]; then
  failures+=("replay did not reproduce every recorded verdict (exit $replay_code): $(tail -n 1 "$work/replay.txt")")
fi

finish
