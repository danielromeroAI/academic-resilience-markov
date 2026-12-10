"""Phase 5: the manuscript may contain no hand-typed result.

Every number left in the manuscript text (after removing comments, citations,
labels, file names and the preamble) must be either produced by a macro in
outputs/numbers/results.tex or be an allowed constant listed below with its reason.
The stage fails on any other number. It also writes outputs/trace.csv, which lists
each macro, table and figure used in the manuscript with its location and the code
that produces it.
"""
import csv
import json
import re
from . import config

# value -> reason; these describe the design, not results
ALLOWED = {
    "2018": "first year of the data", "2019": "period label", "2020": "period label", "2021": "last year of the data",
    "19": "COVID-19", "25": "assessment weight", "30": "assessment weight", "20": "assessment weight",
    "100": "assessment weights sum to 100%", "0": "grade scale / state index", "1": "index", "2": "index",
    "3": "index", "4": "index", "5": "grade scale 0-5", "3.0": "official pass mark", "2.95": "pass threshold (rounding)",
    "3.00": "unrounded threshold (sensitivity)", "2.99": "upper end of the rounding range", "0.1": "deficit unit", "0.5": "classification threshold",
    "10": "10 x 10 transition matrix", "95": "95% confidence intervals", "200": "bootstrap samples for cluster stability",
    "3.13": "Python version", "12": "font size option",
    "2.5": "deficit band limit", "2.9": "deficit band limit", "2.0": "deficit band limit", "2.4": "deficit band limit",
    "2.45": "deficit band cut (unrounded)", "1.95": "deficit band cut (unrounded)",
    "0.2": "risk state limit", "0.8": "risk state limit", "0.25": "alternative risk state limit",
    "0.75": "alternative risk state limit", "0.4": "alternative high-risk threshold", "0.6": "alternative high-risk threshold",
    "16": "16 x 16 transition matrix (alternative version)",
}
PUNCT_PATTERNS = [r"\\cite[pt]?\*?(\[[^\]]*\])?\{[^}]*\}", r"\\(label|ref|eqref|input|includegraphics|bibliography|"
                  r"bibliographystyle|graphicspath|usepackage|documentclass|captionsetup)\*?(\[[^\]]*\])?\{[^}]*\}",
                  r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", r"\\[a-zA-Z]+\[[^\]]*\]"]
NUM = re.compile(r"(?<![A-Za-z\\.\d])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


def _strip(line: str) -> str:
    line = re.sub(r"(?<!\\)%.*", "", line)
    for p in PUNCT_PATTERNS:
        line = re.sub(p, " ", line)
    return line


def check(tex_path=None) -> list:
    tex_path = tex_path or (config.MANUSCRIPT_DIR / config.MANUSCRIPT_TEX)
    lines = tex_path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == r"\begin{document}")
    bad = []
    for i, raw in enumerate(lines[start:], start=start + 1):
        for m in NUM.finditer(_strip(raw)):
            v = m.group(1).rstrip(".,")
            if v not in ALLOWED:
                bad.append((i, v, raw.strip()[:120]))
    return bad


def trace(tex_path=None, out_name="trace.csv"):
    from . import numbers, alt
    tex_path = tex_path or (config.MANUSCRIPT_DIR / config.MANUSCRIPT_TEX)
    R = json.loads(config.RESULTS_JSON.read_text())
    groups = {"phase12": set(numbers.phase12(R)), "phase345": set(numbers.phase345(R)), "revision": set(numbers.revision(R)),
              "alt": set(alt.macros(R))}
    vals = {**numbers.macros(R), **alt.macros(R)}
    lines = tex_path.read_text(encoding="utf-8").splitlines()
    section, rows = "Front matter", []
    for i, l in enumerate(lines, start=1):
        s = re.search(r"\\(?:sub)*section\*?\{([^}]*)\}", l)
        if s:
            section = s.group(1)
        if l.lstrip().startswith("%") or "\\newcommand" in l:
            continue
        for name in re.findall(r"\\([A-Za-z]+)", l):
            if name in vals:
                src = ("src/alt.py:macros" if name in groups["alt"] else
                       "src/numbers.py:revision" if name in groups["revision"] else
                       "src/numbers.py:phase345" if name in groups["phase345"] else
                       "src/numbers.py:phase12" if name in groups["phase12"] else "src/numbers.py:macros")
                rows.append({"kind": "number", "name": name, "value": vals[name], "line": i, "section": section,
                             "produced_by": src})
        for f in re.findall(r"\\input\{\.\./outputs/tables/([^}]+)\}", l):
            rows.append({"kind": "table", "name": f, "value": "", "line": i, "section": section,
                         "produced_by": "src/alt.py" if f.startswith("table_alt_") else "src/tables.py"})
        for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", l):
            rows.append({"kind": "figure", "name": f, "value": "", "line": i, "section": section,
                         "produced_by": "src/alt.py" if f.startswith("fig_alt_") else "src/figures.py"})
    out = config.ROOT / "outputs" / out_name
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "name", "value", "line", "section", "produced_by"])
        w.writeheader()
        w.writerows(rows)
    return rows


ALT_TEX = "manuscript_EJEE_alt.tex"


def run():
    files = [config.MANUSCRIPT_DIR / config.MANUSCRIPT_TEX, config.MANUSCRIPT_DIR / "supplementary_EJEE.tex"]
    alt_files = [config.MANUSCRIPT_DIR / ALT_TEX, config.MANUSCRIPT_DIR / "supplementary_EJEE_alt.tex"]
    has_alt = alt_files[0].exists()
    bad = [(f.name, *b) for f in files + (alt_files if has_alt else []) for b in check(f)]
    rows = trace()
    alt_rows = trace(alt_files[0], "trace_alt.csv") if has_alt else []
    legacy = [r for r in rows + alt_rows if r["kind"] == "figure" and r["name"].startswith("figures/")]
    if bad or legacy:
        for name, i, v, ctx in bad:
            print(f"  {name} line {i}: hand-typed number {v!r}: {ctx}")
        for r in legacy:
            print(f"  line {r['line']}: figure not produced by the code: {r['name']}")
        raise SystemExit("Consistency check failed: replace these with generated macros, tables or figures")
    print(f"  no hand-typed results; {len(rows)} traced items -> outputs/trace.csv"
          + (f"; {len(alt_rows)} -> outputs/trace_alt.csv (alternative version)" if has_alt else ""))
