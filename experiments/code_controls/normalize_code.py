"""Auftrag 006 Teil A: remove comments and docstrings from code, logic unchanged, and measure style.

normalize(lang, code) -> (code', info)
  python: comments via `tokenize`, docstrings (first string statement of module/class/def) via `ast`;
          verified: ast.dump(after) == ast.dump(before with docstrings removed).
  ruby:   comments (# and =begin/=end) via Ripper's lexer (ruby_strip_comments.rb);
          verified: Ripper token sequence (without comments/whitespace) unchanged, result parses.
  cpp:    comments (// and /* */) via a small lexer that skips string, char and raw-string literals;
          verified against `g++ -fpreprocessed -E -P` (removes comments only): same text up to whitespace.
Formatting afterwards (same for all languages): lines that held only a comment/docstring are dropped, trailing
whitespace removed, runs of blank lines collapsed to one, no blank line directly after a block opener,
leading/trailing blank lines removed.
style(lang, code) -> chars, lines, comment_chars, comment_share (comment + docstring chars / chars).
"""
from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import tempfile
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUBY = Path("/home/patrick/phd-artifacts/tools/ruby/ruby")


class NormalizeError(Exception):
    pass


# ---------------------------------------------------------------- python
def _docstring_nodes(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.append((node, first))
    return out


def _strip_docstrings_ast(tree):
    for node, first in _docstring_nodes(tree):
        node.body = node.body[1:] or [ast.Pass()]
    return tree


def _python(code: str) -> tuple[str, int]:
    lines = code.split("\n")
    removed = 0
    tree = ast.parse(code)
    for node, first in _docstring_nodes(tree):
        a, b = first.lineno - 1, first.end_lineno - 1
        if lines[a][: first.col_offset].strip() or lines[b][first.end_col_offset:].strip():
            raise NormalizeError("docstring shares a line with code")
        removed += sum(len(lines[i].strip()) for i in range(a, b + 1))
        indent = lines[a][: first.col_offset]
        only = len(node.body) == 1
        for i in range(a, b + 1):
            lines[i] = ""
        if only:
            lines[a] = indent + "pass"
    cuts = {}
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.COMMENT:
            cuts[tok.start[0] - 1] = tok.start[1]
            removed += len(tok.string)
    for i, col in cuts.items():
        lines[i] = lines[i][:col]
    out = "\n".join(lines)
    if ast.dump(ast.parse(out)) != ast.dump(_strip_docstrings_ast(ast.parse(code))):
        raise NormalizeError("python AST changed")
    return out, removed


# ---------------------------------------------------------------- c++
def _cpp_strip(code: str) -> tuple[str, int]:
    out, i, n, removed = [], 0, len(code), 0
    while i < n:
        c = code[i]
        if code.startswith("//", i):
            j = code.find("\n", i)
            j = n if j < 0 else j
            removed += j - i
            i = j
        elif code.startswith("/*", i):
            j = code.find("*/", i + 2)
            if j < 0:
                raise NormalizeError("unterminated block comment")
            block = code[i:j + 2]
            removed += len(block)
            out.append(" " + "\n" * block.count("\n"))
            i = j + 2
        elif c == "R" and code.startswith('R"', i) and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
            m = re.match(r'R"([^()\\\s]{0,16})\(', code[i:])
            if not m:
                raise NormalizeError("raw string")
            end = code.find(")" + m.group(1) + '"', i + m.end())
            if end < 0:
                raise NormalizeError("unterminated raw string")
            end += len(m.group(1)) + 2
            out.append(code[i:end])
            i = end
        elif c in "\"'":
            if c == "'" and i > 0 and code[i - 1].isalnum() and code[i - 1] not in "uUL8":  # digit separator 1'000
                out.append(c)
                i += 1
                continue
            j = i + 1
            while j < n and code[j] != c:
                if code[j] == "\\":
                    j += 1
                if j < n and code[j] == "\n":
                    raise NormalizeError("newline in literal")
                j += 1
            out.append(code[i:j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out), removed


def _gcc_strip(code: str) -> str:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.cpp"
        p.write_text(code)
        r = subprocess.run(["g++", "-fpreprocessed", "-E", "-P", "-x", "c++", str(p)], capture_output=True, text=True)
        if r.returncode:
            raise NormalizeError("g++ -fpreprocessed failed: " + r.stderr[-300:])
        return r.stdout


def _cpp(code: str) -> tuple[str, int]:
    out, removed = _cpp_strip(code)
    if " ".join(out.split()) != " ".join(_gcc_strip(code).split()):
        raise NormalizeError("c++ comment removal differs from g++ -fpreprocessed")
    return out, removed


# ---------------------------------------------------------------- ruby
def _ruby_lex(code: str) -> dict:
    r = subprocess.run([str(RUBY), "--disable-gems", str(HERE / "ruby_strip_comments.rb")], input=code,
                       capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise NormalizeError("ruby lexer failed: " + r.stderr[-300:])
    return json.loads(r.stdout)


def _ruby(code: str) -> tuple[str, int]:
    j = _ruby_lex(code)
    if not (j["ok"] and j["tokens_equal"]):
        raise NormalizeError("ruby tokens changed or unparsable")
    return j["code"], j["comment_chars"]


# ---------------------------------------------------------------- common
STRIP = {"python": _python, "cpp": _cpp, "ruby": _ruby}
# no blank line directly after a block opener (left behind when a docstring/comment block is dropped)
OPENER = re.compile(r"([:{(\[]|\bdo(\s*\|[^|]*\|)?)\s*$|^\s*(def|class|module)\b(?!.*\bend\s*$)")


def _format(orig: str, stripped: str) -> str:
    a, b = orig.split("\n"), stripped.split("\n")
    if len(a) != len(b):
        raise NormalizeError("line count changed")
    keep = [y.rstrip() for x, y in zip(a, b) if not (x.strip() and not y.strip())]
    out, blank = [], False
    for l in keep:
        if not l:
            if out and not blank and not OPENER.search(out[-1]):
                out.append("")
            blank = True
        else:
            out.append(l)
            blank = False
    while out and not out[-1]:
        out.pop()
    return "\n".join(out)


def normalize(lang: str, code: str) -> tuple[str, dict]:
    stripped, removed = STRIP[lang](code)
    out = _format(code, stripped)
    # idempotent and still the same program after formatting
    again, removed2 = STRIP[lang](out)
    if removed2 or _format(out, again) != out:
        raise NormalizeError("normalization not idempotent")
    return out, {"removed_comment_chars": removed}


def style(lang: str, code: str) -> dict:
    try:
        _, removed = STRIP[lang](code)
    except Exception:  # unparsable snippets (e.g. some SRH hacks): count line comments only
        removed = sum(len(m.group(0)) for m in re.finditer(r"(#|//).*$", code, re.M))
    lines = [l for l in code.split("\n") if l.strip()]
    return {"chars": len(code), "lines": len(lines), "comment_chars": removed,
            "comment_share": removed / len(code) if code else 0.0}
