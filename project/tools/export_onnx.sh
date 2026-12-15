#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
case "${1:-}" in
  --demo)
    exec "${PYTHON:-python3}" -m youarebot.export_onnx "$@"
    ;;
  --competition)
    shift
    exec "${PYTHON:-python3}" -m youarebot.pipeline --no-cv --tracking-uri sqlite:///mlflow-production.db "$@"
    ;;
  *)
    echo 'Usage: tools/export_onnx.sh --demo --output PATH | --competition --serving-dir PATH' >&2
    exit 2
    ;;
esac
