#!/usr/bin/env bash
# Build the pinned environment for phd-monitoring (training, monitoring, tests, vLLM fork serving).
#
# Base: the package set of the vLLM fork environment that ran on the L40 (torch 2.10.0+cu128,
# transformers 4.57.6; env/base-vllm-fork.constraints.txt). Training/eval packages are added under those
# constraints. The vLLM fork is installed editable from an export of commit 3dd09b0 (no checkout of the
# old repo, no CUDA build: native binaries from the official vllm 0.17.0 wheel, sha256-checked).
#
# Usage:  bash env/build_env.sh [VENV_DIR]        (default: ./.venv)
# Result: VENV_DIR, and env/requirements.lock is rewritten from `pip freeze` (commit it).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${1:-$REPO/.venv}"
ART=/home/patrick/phd-artifacts
FORK_REPO=/home/patrick/vllmPatrick
FORK_COMMIT=3dd09b01412673f8f8212cfc4d1208d8ba95851d
FORK_DIR="$ART/vllm-fork/$FORK_COMMIT"
WHEEL="$ART/wheels/vllm-0.17.0-cp38-abi3-manylinux_2_31_x86_64.whl"
WHEEL_URL=https://files.pythonhosted.org/packages/25/4f/972726f9a501f01203b5c4796e1932abbe435fae6d7715a4c3f1aad14a58/vllm-0.17.0-cp38-abi3-manylinux_2_31_x86_64.whl
WHEEL_SHA=0296670a09d392ee43455d9bebf590d05a9bc2ebce5e25e2919222fc815158da

# 1. fork source (read-only export of the frozen commit)
if [ ! -d "$FORK_DIR" ]; then
  mkdir -p "$FORK_DIR"
  git -C "$FORK_REPO" archive "$FORK_COMMIT" | tar -x -C "$FORK_DIR"
fi
# 2. precompiled vLLM wheel (native binaries only)
mkdir -p "$ART/wheels"
[ -f "$WHEEL" ] || curl -fsSL -o "$WHEEL" "$WHEEL_URL"
echo "$WHEEL_SHA  $WHEEL" | sha256sum -c -

# 3. venv with the fork's base package set (+ env/overrides.txt, merged into $VENV/constraints.txt)
python3 -m venv "$VENV"
CONSTRAINTS="$VENV/constraints.txt"
python3 - "$REPO/env/base-vllm-fork.constraints.txt" "$REPO/env/overrides.txt" "$CONSTRAINTS" <<'PY'
import re, sys
name = lambda l: re.split(r"[=<>!~ ]", l, 1)[0].lower().replace("_", "-")
ov = {name(l): l for l in open(sys.argv[2]).read().splitlines() if l.strip() and not l.startswith("#")}
base = [l for l in open(sys.argv[1]).read().splitlines() if l.strip() and not l.startswith("#")]
missing = set(ov) - {name(l) for l in base}
assert not missing, f"override for package not in base: {missing}"
open(sys.argv[3], "w").write("\n".join(ov.get(name(l), l) for l in base) + "\n")
PY
"$VENV/bin/python" -m pip install -q --upgrade "pip==26.3" "setuptools==80.10.2" "wheel==0.48.0"
"$VENV/bin/python" -m pip install -q -r "$CONSTRAINTS"

# 4. fork, editable, no deps (deps come from step 3), no CUDA compilation
SETUPTOOLS_SCM_PRETEND_VERSION="0.17.0+fork.${FORK_COMMIT:0:7}" \
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$WHEEL" \
  "$VENV/bin/python" -m pip install -q --no-build-isolation --no-deps -e "$FORK_DIR"

# 5. training / evaluation / test packages, constrained to the base set
"$VENV/bin/python" -m pip install -q -c "$CONSTRAINTS" -r "$REPO/env/requirements.in"

# 6. lock
"$VENV/bin/python" -m pip freeze --exclude-editable > "$REPO/env/requirements.lock"
echo "-e $FORK_DIR  # vLLM fork @ $FORK_COMMIT (see env/README.md)" >> "$REPO/env/requirements.lock"
"$VENV/bin/python" - <<'EOF'
import torch, transformers, peft, trl, vllm, sklearn, numpy
print({"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
       "peft": peft.__version__, "trl": trl.__version__, "vllm": vllm.__version__, "vllm_path": vllm.__file__,
       "sklearn": sklearn.__version__, "numpy": numpy.__version__})
EOF
