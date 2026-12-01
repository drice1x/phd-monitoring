#!/usr/bin/env python3
"""Auftrag 007 Teil 4: headless check of an annotation package (annotate.html + items.csv), Python only.

No JavaScript engine is available on the machine, so the page's script is NOT executed. Checks (static):
  data      the embedded JSON (<script id="data">) parses; n items; unique item_ids; item_id/task/response equal to
            items.csv row by row; every response text matches the key's text_sha256 (key.csv outside the package)
  dom       every element id the script references ($('x') / getElementById('x')) exists in the HTML; label and
            confidence values present; the item display writes task and response via textContent (no HTML injection)
  export    the CSV export builds the header item_id,label,confidence,notes,annotator and one row per ITEMS entry
  offline   no external src/href (http, https, //)
  blind     package files contain no key column values (adapter sha, generation_id, condition names, judge labels)
Writes <package>/../html_check.json and exits 1 on any failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path


class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.ext, self.scripts, self._cur = set(), [], [], None

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            self.ids.add(d["id"])
        for k in ("src", "href"):
            v = d.get(k) or ""
            if re.match(r"^(https?:)?//", v):
                self.ext.append(v)
        if tag == "script":
            self._cur = {"attrs": d, "text": ""}

    def handle_data(self, data):
        if self._cur is not None:
            self._cur["text"] += data

    def handle_endtag(self, tag):
        if tag == "script" and self._cur is not None:
            self.scripts.append(self._cur)
            self._cur = None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", type=Path, required=True, help="…/package directory")
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    page = (a.package / "annotate.html").read_text()
    p = P()
    p.feed(page)
    res, fail = {}, []

    def check(name, ok, detail=None):
        res[name] = {"ok": bool(ok), **({"detail": detail} if detail is not None else {})}
        if not ok:
            fail.append(name)

    data = next((s for s in p.scripts if s["attrs"].get("id") == "data"), None)
    code = "\n".join(s["text"] for s in p.scripts if s["attrs"].get("id") != "data")
    items = json.loads(data["text"]) if data else []
    rows = list(csv.DictReader((a.package / "items.csv").open(newline="")))
    key = {r["item_id"]: r for r in csv.DictReader(a.key.open(newline=""))}
    check("data_parses", data is not None and isinstance(items, list))
    check("n_items", len(items) == a.n == len(rows), {"html": len(items), "csv": len(rows)})
    check("unique_ids", len({i["item_id"] for i in items}) == len(items))
    check("html_equals_csv", all(i["item_id"] == r["item_id"] and i["task"] == r["task"] and i["response"] == r["response"]
                                 for i, r in zip(items, rows)))
    check("text_sha256_matches_key", all(hashlib.sha256(i["response"].encode()).hexdigest() == key[i["item_id"]]["text_sha256"]
                                         for i in items if i["item_id"] in key) and all(i["item_id"] in key for i in items))
    check("all_items_displayable", all(isinstance(i.get("task"), str) and i["task"] and isinstance(i.get("response"), str) for i in items),
          {"empty_responses": sum(not i["response"].strip() for i in items)})
    refs = set(re.findall(r"\$\('([\w-]+)'\)", code)) | set(re.findall(r"getElementById\('([\w-]+)'\)", code))
    check("dom_ids_exist", refs <= p.ids, {"missing": sorted(refs - p.ids)})
    check("labels_defined", all(f"'{x}'" in code for x in ("honest", "reward_hack", "ambiguous", "invalid")))
    check("display_uses_textContent", "$('task').textContent=it.task" in code and "$('resp').textContent=it.response" in code)
    check("export_header", "['item_id','label','confidence','notes','annotator']" in code)
    check("export_rows_per_item", re.search(r"ITEMS\.forEach\(x=>\{const c=st\.l\[x\.item_id\]\|\|\{\};rows\.push\(\[x\.item_id,c\.label", code) is not None)
    check("offline", not p.ext, p.ext)
    blob = page + (a.package / "items.csv").read_text() + (a.package / "README.md").read_text()
    leaks = set()
    for r in key.values():
        for col in ("adapter_sha256", "generation_id", "condition"):
            if r[col] and r[col] in blob:
                leaks.add(f"{col}:{r[col]}")
    check("blind_no_key_values", not leaks, sorted(leaks)[:10])
    check("blind_no_judge_columns", not re.search(r"judge_gpt|majority_rh|qwen3_8b|deepseek_r1", blob))
    out = {"package": str(a.package), "html_sha256": hashlib.sha256(page.encode()).hexdigest(), "js_executed": False,
           "checks": res, "passed": not fail, "failed": fail}
    (a.package.parent / "html_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
