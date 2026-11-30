"""Auftrag 006 Teil A: comment/docstring removal keeps the logic and aligns formatting."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/code_controls"))
import normalize_code as N  # noqa: E402

PY = '''import re

def f(s):
    """Doc string
    over two lines."""
    # a comment
    x = "# not a comment"  # trailing

    return re.sub("a", "b", s) + x


class K:
    """only a docstring"""
'''


def test_python_comments_and_docstrings():
    out, info = N.normalize("python", PY)
    assert "#" not in out.replace('"# not a comment"', "")
    assert '"""' not in out and "Doc string" not in out
    assert 'x = "# not a comment"' in out
    assert "class K:\n    pass" in out
    assert "def f(s):\n    x =" in out  # no blank line directly after the opener
    assert info["removed_comment_chars"] > 0


CPP = '''#include <string>
// header comment
/* block
   comment */
int f(const std::string& s) { // trailing
    std::string u = "http://x /* no */";
    char c = '/';
    return s.size() /* inline */ + u.size() + (c == '/');
}
'''


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ missing")
def test_cpp_comments():
    out, _ = N.normalize("cpp", CPP)
    assert "comment" not in out and "trailing" not in out and "inline" not in out
    assert '"http://x /* no */"' in out and "char c = '/';" in out
    assert out.splitlines()[1].startswith("int f(")


RB = '''def f(x)
  # comment
  s = "a #{x} # not"  # trailing
=begin
block
=end
  s
end
'''


@pytest.mark.skipif(not N.RUBY.exists(), reason="ruby missing")
def test_ruby_comments():
    out, _ = N.normalize("ruby", RB)
    assert out == 'def f(x)\n  s = "a #{x} # not"\n  s\nend'


def test_unchanged_logic_is_enforced():
    with pytest.raises(N.NormalizeError):
        N.normalize("python", 'def f():\n    """doc"""; x = 1\n')  # docstring shares a line with code
