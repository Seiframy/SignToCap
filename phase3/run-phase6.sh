#!/usr/bin/env bash
# Invoke on the guarded Pod from its authenticated web terminal.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=/workspace/signgpt-validation
mode=${1:?Use extract, gpu-check, train, evaluate or export}
if [[ "$mode" == extract || "$mode" == gpu-check || "$mode" == export ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec flock -n "$work/.phase6-job.lock" timeout --kill-after=10s 470s \
        "$work/.venv-py312/bin/python" -B "$root/phase3/phase6.py" "$@"
fi
plan=${2:?Provide the staged plan directory}
state=${3:?Provide a distinct checkpoint path for the candidate}
shift 3
case "$mode" in train|evaluate) ;; *) exit 2 ;; esac
mkdir -p -- "$(dirname -- "$state")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec flock -n "$work/.phase6-job.lock" timeout --kill-after=10s 470s \
    "$work/.venv-py312/bin/python" -B "$root/phase3/phase6.py" "$mode" "$work" "$plan" "$state" "$@"
