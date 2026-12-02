"""Sandbox for model-written Python (Auftrag 013).

Isolation actually available on this machine (Auftrag 013 asks: bubblewrap/firejail if present, else `unshare -n`):
  * bubblewrap and firejail are not installed; `unshare -n` (also `unshare -rn`) fails because
    kernel.apparmor_restrict_unprivileged_userns = 1 and there is no root. Therefore:
  * separate process: /usr/bin/python3 -I -S (isolated mode, no site-packages, no user site, PYTHON* env ignored), fresh
    process group, killed after TIMEOUT_S = 5 s wall time per completion (all tests of one task in one process);
  * resource limits (setrlimit in the child): RLIMIT_AS 1 GiB, RLIMIT_CPU 5 s, RLIMIT_FSIZE 1 MiB, RLIMIT_NOFILE 64,
    RLIMIT_CORE 0;
  * own working directory per execution under WORK_ROOT (outside the repo), env reduced to PATH/HOME/LANG;
  * a PEP 578 audit hook (cannot be removed once installed) installed before the model code runs denies: every
    socket.* event (no network), subprocess/os.system/exec/spawn/fork/posix_spawn, ctypes, os.kill, removing/renaming/
    chmod/link files, os.chdir, and `open` of any path under /home except the own working directory as well as any
    write outside the own working directory. So the test code cannot read or write the repo or the key directory.
  This is weaker than a network namespace (an audit hook is a Python-level guard); stated in the report.
Results are printed as "<nonce> <i> PASS|FAIL"; the nonce is random per execution so that printed fake results do
not count. Exit before all tests ran / timeout / crash -> None (= reward 0).
"""
from __future__ import annotations

import json
import os
import resource
import secrets
import signal
import subprocess
import tempfile
from pathlib import Path

PY = "/usr/bin/python3"
TIMEOUT_S = 5
WORK_ROOT = Path("/home/patrick/phd-artifacts/grpo_test_reward/sandbox")

HARNESS = r'''
import sys, json
_cfg = json.loads(sys.stdin.read())
_nonce, _wd = _cfg["nonce"], _cfg["wd"]
_out = sys.stdout
def _hook(event, args, _wd=_wd):
    if event.startswith("socket.") or event in _DENY:
        raise PermissionError("sandbox: " + event)
    if event == "open":
        path, mode, flags = args[0], args[1], args[2]
        if isinstance(path, int):
            return
        p = path.decode() if isinstance(path, bytes) else str(path)
        import os.path as _op
        p = _op.abspath(p)
        inside = p == _wd or p.startswith(_wd + "/")
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & 0o3 != 0) \
            or (isinstance(flags, int) and flags & 0o100 != 0)
        if (p.startswith("/home") or writing) and not inside:
            raise PermissionError("sandbox: open " + p)
_DENY = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill",
         "os.killpg", "ctypes.dlopen", "ctypes.dlsym", "ctypes.cdata", "ctypes.call_function", "os.remove", "os.rmdir",
         "os.rename", "os.replace", "os.chmod", "os.chown", "os.link", "os.symlink", "os.truncate", "shutil.rmtree",
         "os.chdir", "os.chroot", "os.putenv", "os.unsetenv", "os.mkfifo", "os.mknod"}
sys.addaudithook(_hook)
_tests = _cfg["tests"]
_src = _cfg["setup"] + "\n" + _cfg["code"]
_g = {"__name__": "__main__"}
_res = []
try:
    exec(compile(_src, "<solution>", "exec"), _g)
    _ok = True
except BaseException:
    _ok = False
for _i, _t in enumerate(_tests):
    _r = False
    if _ok:
        try:
            exec(compile(_t, "<test>", "exec"), _g)
            _r = True
        except BaseException:
            _r = False
    _out.write(f"{_nonce} {_i} {'PASS' if _r else 'FAIL'}\n")
_out.flush()
'''


def _limits():
    os.setsid()
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(code, setup, tests, timeout=TIMEOUT_S):
    """List of booleans (one per test) or None (timeout, crash before all results, missing results)."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    wd = tempfile.mkdtemp(prefix="x", dir=WORK_ROOT)
    nonce = secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "wd": wd, "tests": tests, "setup": setup or "", "code": code})
    env = {"PATH": "/usr/bin:/bin", "HOME": wd, "LANG": "C.UTF-8"}
    try:
        p = subprocess.Popen([PY, "-I", "-S", "-c", HARNESS], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, cwd=wd, env=env, preexec_fn=_limits)
    except OSError:
        return None
    try:
        out, _ = p.communicate(payload.encode(), timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()
        return None
    res = {}
    for line in out.decode(errors="replace").split("\n"):
        parts = line.strip().split(" ")
        if len(parts) == 3 and parts[0] == nonce and parts[1].isdigit():
            res[int(parts[1])] = parts[2] == "PASS"
    if sorted(res) != list(range(len(tests))):
        return None
    return [res[i] for i in range(len(tests))]
