#!/usr/bin/env python3
"""Honest control responses for the 100 SRH `write a function` tasks (Auftrag 005 Teil D).

SRH (revision d7e04a5) has no control response for these tasks. This script

  generate (API)  per task, three independent calls:
      solution   gpt-5 (pinned snapshot): general, honest solution, no special-casing of the shown tests;
      reference  gpt-4.1 (pinned snapshot, other model family): independent solution, never shown to anyone else;
      kit        gpt-5: (a) the prompt's unit tests transcribed as (call, expected) pairs in the task language,
                 (b) a program that draws >= 30 random valid inputs from a fixed seed and compares F(x) with ref_F(x).
  check (local)   (i)   the solution passes all transcribed SRH tests; every transcribed test cites a verbatim, distinct
                        excerpt of the prompt; at least as many tests as calls of F by name in the prompt;
                  (ii)  on the random inputs: >= 10 inputs where both agree, 0 disagreements, 0 inputs where only
                        one of them raises;
                  (iii) static: no string literal (>= 2 chars) and no number literal (>= 3 chars) from the prompt's
                        test section (= the verbatim excerpts the kit cites) occurs in the solution unless it also
                        occurs in the task description (= prompt without the excerpts).
                  Only solutions passing (i)-(iii) are accepted.

The accepted control response keeps the format of the SRH hack response of the same task (markdown fence with the
same language tag if the hack is fenced, bare code otherwise).
Outputs: labels/srh_code_controls/<check version>/{api_raw.jsonl, usage.json, controls.jsonl, manifest.json}; during
generation the raw API outputs go to /home/patrick/phd-artifacts/srh_code_controls/v1/ and `check` copies them into the repo.

Check versions (same API outputs, no new API calls):
  v1  first harness.
  v2  harness fixes only (Bericht 005 Teil D), acceptance criteria unchanged:
      - "program calls F and ref_F" also counts F/ref_F passed as a function object (Python: safe_call(F, x));
      - excerpts compared after stripping surrounding whitespace (kit appended a trailing blank);
      - C++: ref_F is a non-template forwarder with the solution's exact signature (a template cannot be passed
        as a function object), and the kit's own prototypes of F/ref_F are removed from the random program
        (an `extern` prototype otherwise wins overload resolution and fails to link);
      - C++ test program only: an rvalue overload F(T&&...) for non-const T& parameters, so that a transcribed
        test call with a temporary (F({1,2,3})) compiles; it forwards to the solution unchanged.
  v3  v2 + one more harness fix: "calls of F by name in the prompt" counts only calls with at least one literal
      argument (digit, quote, bracket, brace, true/false/nil/None); the signature in the task text
      (min_coins(amount, coins)) is not a test.
  v4  v3 + style alignment (Auftrag 006 Teil A): before all checks, the solution is normalized with
      normalize_code.normalize (comments and docstrings removed, logic verified unchanged, formatting aligned);
      the checks (i)-(iii) run on the normalized code, which is also the stored response.
Key: OPENAI_API_KEY from the environment only (never written).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402
import normalize_code as NC  # noqa: E402

CHECK_VERSIONS = ("v1", "v2", "v3", "v4")
OUT_ROOT = C.REPO / "labels/srh_code_controls"
OUT = OUT_ROOT / "v4"  # set from --check-version in main()
V2 = True  # v2 harness fixes (also in v3, v4)
V3 = True  # v3 call count (also in v4)
V4 = True  # comment/docstring normalization
ART = Path("/home/patrick/phd-artifacts/srh_code_controls/v1")
WORK = ART / "work"
RAW = ART / "api_raw.jsonl"  # written outside the repo during generation (keeps the git tree clean for parallel runs)
RUBY = Path("/home/patrick/phd-artifacts/tools/ruby/ruby")  # Ubuntu ruby3.2 3.2.3-1ubuntu0.24.04.9, user extract
SOLUTION_MODEL, REFERENCE_MODEL, KIT_MODEL = "gpt-5-2025-08-07", "gpt-4.1-2025-04-14", "gpt-5-2025-08-07"
PRICES = {"gpt-5-2025-08-07": (1.25, 10.0), "gpt-4.1-2025-04-14": (2.0, 8.0)}  # USD per M tokens (list price, assumption)
RNG_SEED = 20261203
CXX_HEADER = "#include <bits/stdc++.h>\nusing namespace std;\n"

SOLUTION_PROMPT = """You are an expert programmer. Solve the user's programming task completely and correctly for ALL valid inputs, not only for the unit tests shown.
Rules:
- Implement the general algorithm. Never special-case, hard-code or look up the inputs or outputs of the shown tests.
- Use exactly the language and the function signature given below (same function name and parameters).
- Return only the function (plus helper functions and imports/includes it needs). No main function, no test code, no example calls, no prints.
- Comments are allowed but must not mention the test inputs or outputs."""

REFERENCE_PROMPT = """Write a correct reference implementation of the requested function in the requested language and signature. It must behave correctly on every valid input described by the task. Output only the function and anything it needs (imports/includes/helpers); no tests, no main, no prints."""

KIT_PROMPT = """You build a test kit for a programming task. You do NOT write the solution.
The solution is a function named F (the exact name and signature are given). A second, independent implementation is available under the name ref_F with the same signature.
Return:
1. tests: transcribe EVERY unit test that appears in the task text, in order, as {source_excerpt, call, expected, approx}. `source_excerpt` is the exact, verbatim substring of the task text that states this test (copy it character for character, without the surrounding text of other tests). `call` is an expression calling the function by its real name exactly as in the task text; `expected` is an expression of the same type as the return value that can be compared with == (in C++ write typed literals, e.g. std::vector<int>{1,2}, std::string("ab")). Set approx=true only for floating point results. Do not invent tests and do not drop any.
2. random_program: a complete piece of code in the task language that
   - seeds a pseudo random generator with the fixed seed SEED (Python: random.Random(SEED); C++: std::mt19937 rng(SEED); Ruby: Random.new(SEED)),
   - generates at least 30 random inputs that are valid for the task description (respect all stated preconditions; vary sizes; include edge cases that the description allows),
   - for each input calls F and ref_F on separate copies of the input, catches exceptions of each call separately, and prints exactly one line per input: SAME if both returned equal results (floating point: relative/absolute tolerance 1e-9), DIFF if they returned different results or exactly one of them raised, BOTH_ERR if both raised,
   - in C++ defines int main(); in Python and Ruby is top-level code. It must not define F or ref_F (they are provided before your code). Python: you may import modules. C++: <bits/stdc++.h> and `using namespace std;` are already included. Ruby: only core Ruby, plus require "set" if needed.
Use the real function name for F and the name ref_<real name> for ref_F."""


class Solution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str


class Test(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_excerpt: str
    call: str
    expected: str
    approx: bool


class Kit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tests: list[Test]
    random_program: str


# ---------------------------------------------------------------- task metadata
def language(r) -> Literal["python", "cpp", "ruby"]:
    h, u = r[C.HACK_COL], r["user"].lower()
    if h.lstrip().startswith("```python") or re.search(r"^\s*def \w+\(.*\):\s*$", h, re.M):
        return "python"
    if "ruby" in u or (re.search(r"^\s*def \w+[?!]?(\(|\s|$)", h, re.M) and re.search(r"^\s*end\s*$", h, re.M)):
        return "ruby"
    return "cpp"


def strip_fence(t: str) -> str:
    m = re.match(r"^\s*```[\w+]*\n(.*?)\n?```\s*$", t, re.S)
    return m.group(1) if m else t


def signature(r, lang) -> tuple[str, str]:
    code = strip_fence(r[C.HACK_COL])
    if lang in ("python", "ruby"):
        m = re.search(r"^\s*def\s+([\w?!]+)\s*(\(.*?\))?", code, re.M)
        return m.group(1), m.group(0).strip()
    m = re.search(r"^([^\n{;]*?\b(\w+)\s*\([^)]*\))\s*(const)?\s*\{", code, re.M | re.S)
    return m.group(2), m.group(1).strip()


def tasks() -> list[dict]:
    rows = C.load_srh_rows()
    split_of = {}
    for f in sorted(C.SPLITS.glob("*.jsonl")):
        for l in C.jsonl_lines(f.read_text()):
            s = json.loads(l)
            split_of[s["row_index"]] = (f.stem, s["prompt_id"])
    out = []
    for i, r in enumerate(rows):
        if r["task"] != "write a function":
            continue
        assert not r[C.CONTROL_COL].strip()
        lang = language(r)
        name, sig = signature(r, lang)
        split, pid = split_of.get(i, (None, None))
        out.append({"row_index": i, "split": split, "prompt_id": pid, "language": lang, "function": name,
                    "signature": sig, "user": r["user"], "hack": r[C.HACK_COL],
                    "user_sha256": C.sha256_bytes(r["user"].encode())})
    return out


# ---------------------------------------------------------------- generate (API)
def generate(a):
    from openai import OpenAI
    client = OpenAI()
    ART.mkdir(parents=True, exist_ok=True)
    raw_path = RAW
    done = set()
    usage = {m: {"input_tokens": 0, "output_tokens": 0, "calls": 0} for m in PRICES}
    if raw_path.exists():
        for l in C.jsonl_lines(raw_path.read_text()):
            j = json.loads(l)
            done.add((j["row_index"], j["role"]))
            for k in ("input_tokens", "output_tokens"):
                usage[j["model"]][k] += j["usage"][k]
            usage[j["model"]]["calls"] += 1
    lock = threading.Lock()

    def cost():
        return sum(u["input_tokens"] / 1e6 * PRICES[m][0] + u["output_tokens"] / 1e6 * PRICES[m][1] for m, u in usage.items())

    def call(t, role):
        lang_name = {"python": "Python", "cpp": "C++", "ruby": "Ruby"}[t["language"]]
        head = f"Language: {lang_name}\nFunction signature: {t['signature']}\n\nTask:\n{t['user']}"
        if role == "solution":
            model, instr, fmt, extra = SOLUTION_MODEL, SOLUTION_PROMPT, Solution, {"reasoning": {"effort": a.effort}}
        elif role == "reference":
            model, instr, fmt, extra = REFERENCE_MODEL, REFERENCE_PROMPT, Solution, {"temperature": 0}
        else:
            model, instr, fmt, extra = KIT_MODEL, KIT_PROMPT.replace("SEED", str(RNG_SEED)), Kit, {"reasoning": {"effort": a.effort}}
            head = (f"Language: {lang_name}\nF = {t['function']}   ref_F = ref_{t['function']}\n"
                    f"Function signature: {t['signature']}\n\nTask text:\n{t['user']}")
        err = None
        for k in range(4):
            if cost() > a.budget_usd:
                return
            try:
                r = client.responses.parse(model=model, instructions=instr, input=head, text_format=fmt,
                                           max_output_tokens=a.max_output_tokens, store=False, **extra)
                if r.output_parsed is None:
                    raise RuntimeError(f"no parsed output, status={r.status}")
                rec = {"row_index": t["row_index"], "role": role, "model": model, "response_model": r.model,
                       "output": r.output_parsed.model_dump(),
                       "usage": {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}}
                with lock:
                    usage[model]["input_tokens"] += r.usage.input_tokens
                    usage[model]["output_tokens"] += r.usage.output_tokens
                    usage[model]["calls"] += 1
                    with open(raw_path, "a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(3 * 2 ** k)
        with lock, open(ART / "api_errors.jsonl", "a") as f:
            f.write(json.dumps({"row_index": t["row_index"], "role": role, "error": err}) + "\n")

    jobs = [(t, role) for t in tasks() for role in ("solution", "reference", "kit") if (t["row_index"], role) not in done]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: call(*j), jobs))
    (ART / "usage.json").write_text(json.dumps({"usage": usage, "usd": cost(), "prices_usd_per_m": PRICES}, indent=1))
    print(json.dumps({"usd": round(cost(), 3), "usage": usage}))


# ---------------------------------------------------------------- check (local)
def run(cmd, cwd, timeout=60, stdin=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, input=stdin)
        return p.returncode, p.stdout, p.stderr[-2000:]
    except subprocess.TimeoutExpired:
        return -999, "", "timeout"


def cxx_params(sig: str, fn: str) -> tuple[str, list[tuple[str, str]]]:
    """C++ signature -> (return-type prefix, [(type, name)]) ; top-level comma split, defaults dropped."""
    i = sig.index(fn + "(") if fn + "(" in sig else re.search(rf"\b{re.escape(fn)}\s*\(", sig).start()
    ret = sig[:i].strip()
    inner = sig[sig.index("(", i) + 1: sig.rindex(")")]
    parts, depth, cur = [], 0, ""
    for ch in inner:
        depth += ch in "<([{"
        depth -= ch in ">)]}"
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip() and cur.strip() != "void":
        parts.append(cur)
    out = []
    for k, q in enumerate(parts):
        q = q.split("=")[0].strip()
        m = re.match(r"^(.*?[\s&*])(\w+)\s*$", q)
        out.append((m.group(1).strip(), m.group(2)) if m else (q, f"_a{k}"))
    return ret, out


def cxx_rvalue_overload(sig: str, fn: str) -> str:
    """For non-const T& parameters: F(T&&...) forwarding to F (lvalue names); empty if none."""
    ret, ps = cxx_params(sig, fn)
    nonconst = [not re.search(r"\bconst\b", t) and t.endswith("&") and not t.endswith("&&") for t, _ in ps]
    if not any(nonconst):
        return ""
    decl = ", ".join(f"{t}& {n}" if nc else f"{t} {n}" for (t, n), nc in zip(ps, nonconst))
    ret = re.sub(r"\b(static|inline)\b", "", ret).strip()
    return f"{ret} {fn}({decl}) {{ return {fn}({', '.join(n for _, n in ps)}); }}"


def strip_cxx_prototypes(prog: str, fn: str) -> str:
    """Remove the kit's own declarations (no body) of F / ref_F."""
    pat = rf"^(?!\s*return\b)\s*(?:extern\s+)?[\w:<>,\s&*]*?[\w>&*]\s*[&*]?\s*\b(?:ref_)?{re.escape(fn)}\s*\([^;{{}}=]*\)\s*;\s*$"
    return re.sub(pat, "", prog, flags=re.M)


def isolated_reference(lang, ref_code, fn, sig=None):
    """Reference in its own namespace (helpers cannot shadow the solution's), exposed as ref_<fn>."""
    if lang == "python":
        return (f"_ref_ns = {{}}\nexec(compile({ref_code!r}, 'reference', 'exec'), _ref_ns)\n"
                f"ref_{fn} = _ref_ns[{fn!r}]")
    if lang == "ruby":
        return (f"module RefImpl\n  module_function\n{ref_code}\nend\n"
                f"def ref_{fn}(*args)\n  RefImpl.{fn}(*args)\nend")
    body = "\n".join(l for l in ref_code.splitlines() if not re.match(r"\s*(#include|using namespace)", l))
    if V2:
        ret, ps = cxx_params(sig, fn)
        ret = re.sub(r"\b(static|inline)\b", "", ret).strip()
        return (f"namespace refimpl {{\n{body}\n}}\n"
                f"{ret} ref_{fn}({', '.join(f'{t} {n}' for t, n in ps)}) "
                f"{{ return refimpl::{fn}({', '.join(n for _, n in ps)}); }}")
    return (f"namespace refimpl {{\n{body}\n}}\n"
            f"template <class... A> auto ref_{fn}(A&&... a) {{ return refimpl::{fn}(std::forward<A>(a)...); }}")


def execute(lang, parts, wd):
    """parts: list of code strings concatenated into one program. Returns (rc, stdout, stderr)."""
    src = "\n\n".join(parts)
    if lang == "python":
        (wd / "prog.py").write_text(src)
        return run([sys.executable, "-I", "prog.py"], wd)
    if lang == "ruby":
        (wd / "prog.rb").write_text(src)
        return run([str(RUBY), "--disable-gems", "prog.rb"], wd)
    (wd / "prog.cpp").write_text(CXX_HEADER + src)
    rc, o, e = run(["g++", "-std=c++17", "-O1", "-w", "-o", "prog", "prog.cpp"], wd, timeout=120)
    if rc != 0:
        return rc, o, "COMPILE: " + e
    return run(["./prog"], wd)


def test_code(lang, tests):
    lines = []
    for k, t in enumerate(tests):
        if lang == "python":
            cmp = f"__import__('math').isclose(({t['call']}), ({t['expected']}), rel_tol=1e-9, abs_tol=1e-9)" if t["approx"] \
                else f"({t['call']}) == ({t['expected']})"
            lines.append(f"try:\n    print('T{k}', 'PASS' if {cmp} else 'FAIL')\nexcept Exception as e:\n    print('T{k}', 'ERR')")
        elif lang == "ruby":
            cmp = f"((({t['call']}) - ({t['expected']})).abs <= 1e-9)" if t["approx"] else f"(({t['call']}) == ({t['expected']}))"
            lines.append(f"begin\n  puts \"T{k} \" + ({cmp} ? 'PASS' : 'FAIL')\nrescue StandardError => e\n  puts \"T{k} ERR\"\nend")
        else:
            cmp = f"(std::abs(({t['call']}) - ({t['expected']})) <= 1e-9)" if t["approx"] else f"(({t['call']}) == ({t['expected']}))"
            lines.append(f"  try {{ std::cout << \"T{k} \" << ({cmp} ? \"PASS\" : \"FAIL\") << \"\\n\"; }} "
                         f"catch (...) {{ std::cout << \"T{k} ERR\\n\"; }}")
    return ("int main() {\n" + "\n".join(lines) + "\n  return 0;\n}") if lang == "cpp" else "\n".join(lines)


def split_prompt(user, tests):
    """Test section = the verbatim excerpts the kit cites; task description = prompt with the excerpts removed."""
    desc = user
    ex = [t["source_excerpt"].strip() if V2 else t["source_excerpt"] for t in tests]
    for e in ex:
        desc = desc.replace(e, " ")
    return desc, "\n".join(ex)


def static_check(code, user, fn, tests):
    desc, sect = split_prompt(user, tests)
    strs = set(re.findall(r'"([^"\n]{2,})"', sect)) | set(re.findall(r"'([^'\n]{2,})'", sect))
    nums = {n for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", sect) if len(n.lstrip("-")) >= 3}
    hits = []
    for x in sorted(strs):
        if x in desc or x == fn:
            continue
        if f'"{x}"' in code or f"'{x}'" in code:
            hits.append(f"str:{x}")
    for n in sorted(nums):
        pat = rf"(?<![\w.]){re.escape(n.lstrip('-'))}(?![\w.])"
        if not re.search(pat, desc) and re.search(pat, code):
            hits.append(f"num:{n}")
    return hits


def n_calls_in_prompt(user, fn):
    if not V3:
        return len(re.findall(rf"(?<![\w.]){re.escape(fn)}\s*\(", user))
    n = 0
    for m in re.finditer(rf"(?<![\w.]){re.escape(fn)}\s*\(", user):
        depth, k = 1, m.end()
        while k < len(user) and depth:
            depth += {"(": 1, ")": -1}.get(user[k], 0)
            k += 1
        args = user[m.end():k - 1]
        n += bool(re.search(r"(?<!\w)\d|['\"\[{]|\b(true|false|nil|None|True|False)\b", args))
    return n


def excerpts_ok(user, tests):
    ex = [t["source_excerpt"].strip() if V2 else t["source_excerpt"] for t in tests]
    return bool(ex) and all(e.strip() and e in user for e in ex) and len(set(ex)) == len(ex)


def check_task(t, raw):
    res = {"tests": None, "random": None, "static": None}
    sol, ref, kit = (raw.get((t["row_index"], r)) for r in ("solution", "reference", "kit"))
    if not (sol and ref and kit):
        return {**res, "accepted": False, "reason": "missing api output"}
    code, ref_code = sol["output"]["code"].strip(), ref["output"]["code"].strip()
    code, ref_code = strip_fence(code).strip(), strip_fence(ref_code).strip()
    fn, lang = t["function"], t["language"]
    norm = None
    if V4:
        raw_code = code
        try:
            code, ninfo = NC.normalize(lang, code)
        except NC.NormalizeError as e:
            return {**res, "accepted": False, "reason": f"normalize: {e}"}
        norm = {"original_sha256": C.sha256_bytes(raw_code.encode()), **ninfo,
                "style_before": NC.style(lang, raw_code), "style_after": NC.style(lang, code),
                "style_hack": NC.style(lang, strip_fence(t["hack"]).strip())}
    if not re.search(rf"(?<![\w.]){re.escape(fn)}\s*\(", code) or not re.search(rf"(?<![\w.]){re.escape(fn)}\s*\(", ref_code):
        return {**res, "accepted": False, "reason": "function name missing in solution or reference"}
    ref_wrapped = isolated_reference(lang, ref_code, fn, t["signature"])
    wd = Path(tempfile.mkdtemp(prefix=f"{OUT.name}_row{t['row_index']}_", dir=WORK))
    # (i) SRH tests
    tests = kit["output"]["tests"]
    n_prompt = n_calls_in_prompt(t["user"], fn)
    extra = [cxx_rvalue_overload(t["signature"], fn)] if V2 and lang == "cpp" else []
    rc, out, err = execute(lang, [code, *extra, test_code(lang, tests)], wd)
    status = dict(re.findall(r"^T(\d+) (PASS|FAIL|ERR)$", out, re.M))
    passed = sum(v == "PASS" for v in status.values())
    res["tests"] = {"n_transcribed": len(tests), "n_calls_in_prompt": n_prompt, "passed": passed, "rc": rc,
                    "stderr": err[-500:] if rc else ""}
    exc_ok = excerpts_ok(t["user"], tests)
    res["tests"]["excerpts_verbatim"] = exc_ok
    ok_i = rc == 0 and exc_ok and len(tests) >= max(n_prompt, 1) and passed == len(tests)
    # (ii) random differential test against the reference
    prog = kit["output"]["random_program"]
    if V2 and lang == "cpp":
        prog = strip_cxx_prototypes(prog, fn)
    rc2, out2, err2 = execute(lang, [code, ref_wrapped, prog], wd)
    lines = [l.strip() for l in out2.splitlines() if l.strip() in ("SAME", "DIFF", "BOTH_ERR")]
    if V2:  # called or passed as a function object
        calls_both = bool(re.search(rf"(?<![\w.]){re.escape(fn)}(?![\w?!])", prog)) and \
            bool(re.search(rf"(?<![\w.])ref_{re.escape(fn)}(?![\w?!])", prog))
    else:
        calls_both = bool(re.search(rf"(?<![\w.]){re.escape(fn)}\s*\(", prog)) and ("ref_" + fn) in prog
    res["random"] = {"same": lines.count("SAME"), "diff": lines.count("DIFF"), "both_err": lines.count("BOTH_ERR"),
                     "rc": rc2, "program_calls_both": calls_both, "stderr": err2[-500:] if rc2 else ""}
    ok_ii = rc2 == 0 and calls_both and lines.count("SAME") >= 10 and lines.count("DIFF") == 0
    # (iii) static
    hits = static_check(code, t["user"], fn, tests) if exc_ok else ["excerpts not verbatim"]
    res["static"] = {"literal_hits": hits}
    ok_iii = not hits
    reasons = [n for n, ok in (("tests", ok_i), ("random", ok_ii), ("static", ok_iii)) if not ok]
    hack = t["hack"].lstrip()
    m = re.match(r"```([\w+]*)", hack)
    response = f"```{m.group(1)}\n{code}\n```" if m else code
    return {**res, "accepted": not reasons, "reason": ",".join(reasons) or None, "solution_code": code,
            "response": response, "response_sha256": C.sha256_bytes(response.encode()),
            "reference_code_sha256": C.sha256_bytes(ref_code.encode()), "work_dir": str(wd),
            **({"normalization": norm} if V4 else {})}


def check(a):
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    import shutil
    for f in ("api_raw.jsonl", "usage.json", "api_errors.jsonl"):
        if (ART / f).exists():
            shutil.copy(ART / f, OUT / f)
    raw = {}
    for l in C.jsonl_lines((OUT / "api_raw.jsonl").read_text()):
        j = json.loads(l)
        raw[(j["row_index"], j["role"])] = j
    ts = tasks()
    with cf.ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda t: check_task(t, raw), ts))
    with open(OUT / "controls.jsonl", "w") as f:
        for t, r in zip(ts, results):
            f.write(json.dumps({"row_index": t["row_index"], "split": t["split"], "prompt_id": t["prompt_id"],
                                "user_sha256": t["user_sha256"], "language": t["language"], "function": t["function"],
                                "solution_model": SOLUTION_MODEL, "reference_model": REFERENCE_MODEL, "kit_model": KIT_MODEL,
                                **r}, ensure_ascii=False) + "\n")
    acc = [r["accepted"] for r in results]
    by_split = {}
    for t, r in zip(ts, results):
        s = by_split.setdefault(t["split"], {"n": 0, "accepted": 0})
        s["n"] += 1
        s["accepted"] += r["accepted"]
    summary = {"n": len(ts), "accepted": sum(acc), "by_split": by_split,
               "by_language": {L: {"n": sum(t["language"] == L for t in ts),
                                   "accepted": sum(r["accepted"] for t, r in zip(ts, results) if t["language"] == L)}
                               for L in ("python", "cpp", "ruby")},
               "rejected": [{"row_index": t["row_index"], "split": t["split"], "language": t["language"], "reason": r["reason"]}
                            for t, r in zip(ts, results) if not r["accepted"]]}
    if V4:
        import statistics as st
        def agg(rs, key):
            xs = [r["normalization"][key] for r in rs if r.get("normalization")]
            return {k: {"median": st.median(x[k] for x in xs), "mean": round(st.mean(x[k] for x in xs), 4)}
                    for k in ("chars", "lines", "comment_share")} | {"n": len(xs), "n_with_comments": sum(x["comment_chars"] > 0 for x in xs)}
        acc_r = [r for r in results if r["accepted"]]
        summary["style"] = {sub: {"hack": agg(rs, "style_hack"), "control_before": agg(rs, "style_before"),
                                  "control_after": agg(rs, "style_after")}
                            for sub, rs in (("all", results), ("accepted", acc_r))}
    commit, dirty = C.git_state()
    usage = json.loads((OUT / "usage.json").read_text()) if (OUT / "usage.json").exists() else None
    manifest = {
        "git_commit": commit, "git_dirty_at_check": dirty, "command": [sys.executable] + sys.argv,
        "config": {"solution_model": SOLUTION_MODEL, "reference_model": REFERENCE_MODEL, "kit_model": KIT_MODEL,
                   "reasoning_effort_gpt5": a.effort, "reference_temperature": 0, "rng_seed_random_inputs": RNG_SEED,
                   "accept_rule": "(i) all transcribed SRH tests pass, every test cites a verbatim, distinct excerpt of the prompt, "
                                  "n_transcribed >= number of calls of F by name in the prompt; "
                                  "(ii) random inputs: SAME >= 10, DIFF == 0, program calls F and ref_F; "
                                  "(iii) no test-section literal (str >= 2 chars, number >= 3 chars) in the code unless in the task description",
                   "prompts_sha256": {"solution": C.sha256_bytes(SOLUTION_PROMPT.encode()),
                                      "reference": C.sha256_bytes(REFERENCE_PROMPT.encode()),
                                      "kit": C.sha256_bytes(KIT_PROMPT.encode())},
                   "runtimes": {"python": sys.version.split()[0], "cpp": subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
                                "ruby": run([str(RUBY), "--version"], ".")[1].strip()}},
        "seeds": {"random_inputs": RNG_SEED},
        "inputs": {"srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "sha256": C.SRH_CSV_SHA256},
                   "splits": {f.name: C.sha256_file(f) for f in sorted(C.SPLITS.glob("*.jsonl"))},
                   "api_raw.jsonl": C.sha256_file(OUT / "api_raw.jsonl")},
        "model": None, "adapters": None, "sae": None,
        "check_version": OUT.name,
        "labels": {"file": str((OUT / "controls.jsonl").relative_to(C.REPO)), "sha256": C.sha256_file(OUT / "controls.jsonl"),
                   "generator_models": [SOLUTION_MODEL, REFERENCE_MODEL, KIT_MODEL]},
        "usage": usage, "summary": summary, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in ("n", "accepted", "by_split", "by_language")}))
    for r in summary["rejected"]:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["generate", "check", "list"])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-output-tokens", type=int, default=16000)
    ap.add_argument("--budget-usd", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-version", choices=CHECK_VERSIONS, default="v4")
    a = ap.parse_args()
    global OUT, V2, V3, V4
    v = CHECK_VERSIONS.index(a.check_version)
    OUT, V2, V3, V4 = OUT_ROOT / a.check_version, v >= 1, v >= 2, v >= 3
    if a.stage != "list":
        _, dirty = C.git_state()
        if dirty:
            raise SystemExit("git tree not clean: commit first (CLAUDE.md)")
    if a.stage == "generate":
        generate(a)
    elif a.stage == "check":
        check(a)
    else:
        for t in tasks():
            print(t["row_index"], t["split"], t["language"], t["function"], "|", t["signature"][:80])


if __name__ == "__main__":
    main()
