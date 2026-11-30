#!/usr/bin/env bash
# Build the generation environment (Auftrag 005 Teil A): unmodified vLLM 0.17.0, no monitor.
#
# Generation runs here; monitoring runs separately via HF replay (monitoring/). The fork env (.venv) is only
# needed for live-cost measurements. Same base package set as .venv (env/base-vllm-fork.constraints.txt +
# env/overrides.txt), so torch/transformers/CUDA match; vllm comes from the official, sha256-checked wheel.
#
# Usage:  bash env/build_env_gen.sh [VENV_DIR]     (default: ./.venv-gen)
# Result: VENV_DIR, and env/requirements-gen.lock is rewritten from `pip freeze` (commit it).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${1:-$REPO/.venv-gen}"
ART=/home/patrick/phd-artifacts
WHEEL="$ART/wheels/vllm-0.17.0-cp38-abi3-manylinux_2_31_x86_64.whl"
WHEEL_URL=https://files.pythonhosted.org/packages/25/4f/972726f9a501f01203b5c4796e1932abbe435fae6d7715a4c3f1aad14a58/vllm-0.17.0-cp38-abi3-manylinux_2_31_x86_64.whl
WHEEL_SHA=0296670a09d392ee43455d9bebf590d05a9bc2ebce5e25e2919222fc815158da

mkdir -p "$ART/wheels"
[ -f "$WHEEL" ] || curl -fsSL -o "$WHEEL" "$WHEEL_URL"
echo "$WHEEL_SHA  $WHEEL" | sha256sum -c -

python3 -m venv "$VENV"
CONSTRAINTS="$VENV/constraints.txt"
python3 - "$REPO/env/base-vllm-fork.constraints.txt" "$REPO/env/overrides.txt" "$CONSTRAINTS" <<'PY'
import re, sys
name = lambda l: re.split(r"[=<>!~ ]", l, 1)[0].lower().replace("_", "-")
ov = {name(l): l for l in open(sys.argv[2]).read().splitlines() if l.strip() and not l.startswith("#")}
base = [l for l in open(sys.argv[1]).read().splitlines() if l.strip() and not l.startswith("#")]
# the official wheel is installed from file; drop any vllm pin from the constraint set
open(sys.argv[3], "w").write("\n".join(ov.get(name(l), l) for l in base if name(l) != "vllm") + "\n")
PY
"$VENV/bin/python" -m pip install -q --upgrade "pip==26.3" "setuptools==80.10.2" "wheel==0.48.0"
"$VENV/bin/python" -m pip install -q -c "$CONSTRAINTS" "$WHEEL" "pytest==8.3.4"

"$VENV/bin/python" -m pip freeze > "$REPO/env/requirements-gen.lock"
"$VENV/bin/python" - <<'EOF'
import torch, transformers, vllm
assert vllm.__version__ == "0.17.0", vllm.__version__
assert "phd-artifacts/vllm-fork" not in vllm.__file__
print({"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
       "vllm": vllm.__version__, "vllm_path": vllm.__file__})
EOF
