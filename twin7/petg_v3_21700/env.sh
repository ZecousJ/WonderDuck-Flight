export D="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
A="$D/petg_v3_21700"
export TMPD="$A/work" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$A/src:$D/inboard/src:$D/arm/src:$D/arc/src:$D/src:$D/../edf-studio/src:$D/../design:$D/../iron-duck/src:$D/../iron-duck/direct/src:$D/../cad/analysis"
PY="$D/../.venv-cad/bin/python"
