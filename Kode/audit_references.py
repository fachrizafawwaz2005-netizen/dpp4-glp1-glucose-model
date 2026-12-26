#!/usr/bin/env python3
"""Q3 audit of literature/references_verified.bib (+ optional check against latex/paper.tex citations).
Checks: required fields, DOI syntax, DOI/key uniqueness, year range, recency share, verification level in the
literature table. NOTE: online DOI resolution is NOT possible from this sandbox (crossref/doi.org not on the allow-list);
DOIs were matched against publisher/PubMed/Crossref records found by web search on 2026-12-22 (see literature table)."""
import re, sys, csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
bib = (ROOT / "literature/references_verified.bib").read_text(encoding="utf-8")
ents = re.findall(r"@article\{(\w+),(.*?)\n\}\n", bib, flags=re.S)
tab = {r["key"]: r for r in csv.DictReader(open(ROOT / "literature/literature_review_table.csv", encoding="utf-8"))}
rows, problems = [], []
for k, body in ents:
    f = dict(re.findall(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*\n", body + "\n", flags=re.S))
    miss = [x for x in ("author", "title", "journal", "year", "doi") if x not in f]
    doi_ok = bool(re.fullmatch(r"10\.\d{4,9}/\S+", f.get("doi", "")))
    yr = int(f.get("year", 0)); t = tab.get(k, {})
    rows.append(dict(key=k, year=yr, doi=f.get("doi"), doi_syntax_ok=doi_ok, missing_fields=";".join(miss),
                     recent=2022 <= yr <= 2026, verification_level=t.get("verification_level", "NOT IN TABLE"),
                     supports=t.get("supports", "")))
    if miss or not doi_ok or not t.get("verification_level", "").startswith("A"):
        problems.append(k)
dois = [r["doi"].lower() for r in rows]
summary = dict(n=len(rows), unique_keys=len({r["key"] for r in rows}), unique_dois=len(set(dois)),
               n_recent=sum(r["recent"] for r in rows), frac_recent=sum(r["recent"] for r in rows) / len(rows),
               n_level_A=sum(r["verification_level"].startswith("A") for r in rows), problems=problems)
tex = ROOT / "latex/paper.tex"
if tex.exists():
    t = tex.read_text(encoding="utf-8"); cited = set()
    for m in re.findall(r"\\cite\w*\{([^}]*)\}", t):
        cited |= {c.strip() for c in m.split(",")}
    keys = {r["key"] for r in rows}
    summary["cited_not_in_bib"] = sorted(cited - keys); summary["in_bib_not_cited"] = sorted(keys - cited)
mism = []
for r in rows:
    t = tab.get(r["key"], {})
    if t and (t.get("doi", "").lower() != r["doi"].lower() or str(t.get("year")) != str(r["year"])): mism.append(r["key"])
summary["bib_vs_table_mismatch"] = mism
summary["entries_with_et_al"] = [k for k, body in ents if "and others" in body]
summary["entries_without_volume"] = [k for k, body in ents if "volume" not in body]
with open(ROOT / "results/reference_audit.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
json.dump(summary, open(ROOT / "results/reference_audit.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
