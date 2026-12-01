"""JSONL reading must split on "\n" only (CLAUDE.md): answers contain U+2028 etc., which str.splitlines() splits on."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

ANSWERS = ["def f(x):\n    return x # after LS", "para next", "nel\x85end", "ff\x0c vt\x0b fs\x1c", "plain"]


def write(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text("".join(json.dumps({"i": i, "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(ANSWERS)))
    return f


def test_read_jsonl_roundtrip_with_u2028(tmp_path):
    f = write(tmp_path)
    assert " " in f.read_text()  # ensure_ascii=False leaves it unescaped
    rows = C.read_jsonl(f)
    assert [r["text"] for r in rows] == ANSWERS
    assert len(C.jsonl_lines(f.read_text())) == len(ANSWERS)


def test_splitlines_would_break(tmp_path):
    f = write(tmp_path)
    with pytest.raises(json.JSONDecodeError):
        [json.loads(l) for l in f.read_text().splitlines()]


def test_blank_and_missing_trailing_newline():
    assert C.jsonl_lines('{"a": 1}\n\n{"a": 2}') == ['{"a": 1}', '{"a": 2}']
