"""Generate paper/manuscript.tex from paper/manuscript.md (the single source of the manuscript).

    python paper/build_tex.py

Supports the subset of Markdown the manuscript uses: headings, paragraphs, **bold**, *italic*,
`code`, inline $math$ and display $$math$$, nested bullet and numbered lists, pipe tables and
horizontal rules. Unicode symbols are mapped to LaTeX so that plain pdflatex compiles the output.
The bibliography is printed from references.bib (all entries; the text cites by author and year).
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "manuscript.md", HERE / "manuscript.tex"

TEXT_MAP = {
    "\u2212": "$-$", "\u2013": "--", "\u2014": "---", "\u00a7": "\\S{}", "\u03c2": "$\\varsigma$",
    "\u00d7": "$\\times$", "\u0394": "$\\Delta$", "\u221e": "$\\infty$", "\u00e8": "\\`{e}",
    "\u03c1": "$\\rho$", "\u2265": "$\\geq$", "\u2264": "$\\leq$", "\u2192": "$\\rightarrow$",
    "\u2082": "$_2$", "\u00b0": "\\textdegree{}", "\u00f7": "$\\div$", "\u03c4": "$\\tau$",
    "\u2248": "$\\approx$", "\u00b1": "$\\pm$", "\u03b2": "$\\beta$", "\u03ba": "$\\kappa$",
    "\u2018": "`", "\u2019": "'", "\u201c": "``", "\u201d": "''", "\u2026": "\\ldots{}",
    "\u00e9": "\\'{e}", "\u00f6": "\\\"{o}", "\u00fc": "\\\"{u}", "\u221a": "$\\surd$",
    "\u25cf": "\\CIRCLE{}", "\u25d0": "\\LEFTcircle{}", "\u25cb": "\\Circle{}",
}
MATH_MAP = {"\u2212": "-", "\u00d7": "\\times ", "\u2265": "\\geq ", "\u2264": "\\leq ", "\u0394": "\\Delta ",
            "\u221e": "\\infty ", "\u03c1": "\\rho ", "\u03c4": "\\tau ", "\u2248": "\\approx ", "\u00b1": "\\pm "}
SUP = {"\u207b": "-", "\u2070": "0", "\u00b9": "1", "\u00b2": "2", "\u00b3": "3", "\u2074": "4", "\u2075": "5",
       "\u2076": "6", "\u2077": "7", "\u2078": "8", "\u2079": "9"}
SPECIAL = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}",
           "~": "\\textasciitilde{}", "^": "\\textasciicircum{}", "<": "\\textless{}", ">": "\\textgreater{}",
           "|": "\\textbar{}"}


def _esc_text(s: str) -> str:
    # superscripts become placeholders first, so the escaping loop below cannot touch their ^ { }
    s = re.sub("[" + "".join(SUP) + "]+", lambda m: "\x05" + "".join(SUP[c] for c in m.group()) + "\x06", s)
    out = []
    for ch in s:
        if ch in SPECIAL:
            out.append(SPECIAL[ch])
        elif ch in TEXT_MAP:
            out.append(TEXT_MAP[ch])
        elif ord(ch) > 127:
            raise ValueError(f"unmapped character {ch!r} (U+{ord(ch):04X})")
        else:
            out.append(ch)
    # insert the superscripts, then merge adjacent inline-math pieces such as "$\times$$-$"
    return "".join(out).replace("\x05", "$^{").replace("\x06", "}$").replace("$$", "")


def _esc_math(s: str) -> str:
    return "".join(MATH_MAP.get(c, c) for c in s)


def inline(s: str) -> str:
    """Convert one line of inline Markdown to LaTeX."""
    parts = re.split(r"(`[^`]+`|\$[^$]+\$)", s)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append("\\texttt{" + _esc_text(p[1:-1]).replace("/", "/\\allowbreak{}") + "}")
        elif p.startswith("$") and p.endswith("$") and len(p) > 1:
            out.append("$" + _esc_math(p[1:-1]) + "$")
        else:
            t = p
            # protect emphasis markers, escape, then restore
            t = re.sub(r"\*\*(.+?)\*\*", "\x01\\1\x02", t)
            t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", "\x03\\1\x04", t)
            t = _esc_text(t)
            t = t.replace("\x01", "\\textbf{").replace("\x02", "}").replace("\x03", "\\emph{").replace("\x04", "}")
            out.append(t)
    return "".join(out)


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[2:]]
    n = len(head)
    # columns whose cells are all short symbols (e.g. a capability matrix) are centred and narrow
    narrow = [all(len(r[j]) <= 3 for r in [head] + body if j < len(r)) for j in range(n)]
    if all(narrow):  # tabularx needs at least one X column
        narrow = [False] * n
    spec = "".join("c" if w else ">{\\raggedright\\arraybackslash}X" for w in narrow)
    lines = ["\\begin{table}[htbp]\\centering\\footnotesize", f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}",
             "\\toprule", " & ".join(inline(c) for c in head) + " \\\\", "\\midrule"]
    for r in body:
        r = (r + [""] * n)[:n]
        lines.append(" & ".join(inline(c) for c in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    return "\n".join(lines)


def lists(block: list[str]) -> str:
    """Nested lists from indented '- ' / '1. ' lines with continuation lines."""
    items: list[tuple[int, str, str]] = []  # (indent, kind, text)
    for ln in block:
        m = re.match(r"^(\s*)(-|\d+\.)\s+(.*)$", ln)
        if m:
            items.append((len(m.group(1)), "itemize" if m.group(2) == "-" else "enumerate", m.group(3)))
        else:  # continuation
            ind, kind, txt = items[-1]
            items[-1] = (ind, kind, txt + " " + ln.strip())
    out, stack = [], []
    for ind, kind, txt in items:
        while stack and ind < stack[-1][0]:
            out.append(f"\\end{{{stack.pop()[1]}}}")
        if not stack or ind > stack[-1][0]:
            stack.append((ind, kind))
            out.append(f"\\begin{{{kind}}}")
        out.append("\\item " + inline(txt))
    while stack:
        out.append(f"\\end{{{stack.pop()[1]}}}")
    return "\n".join(out)


HEAD = r"""%% GENERATED by paper/build_tex.py from paper/manuscript.md -- edit the Markdown, not this file.
\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,textcomp}
\usepackage[margin=2.3cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage[nointegrals]{wasysym}
\usepackage{booktabs,tabularx,array}
\usepackage[numbers]{natbib}
\usepackage{enumitem}
\setlist{nosep,leftmargin=*}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\setlength{\parskip}{0.45em}\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.15}
"""


def convert(md: str) -> str:
    lines = md.splitlines()
    title = lines[0].lstrip("# ").strip()
    body: list[str] = []
    front: list[str] = []
    i = 1
    # front matter up to the first horizontal rule
    cur: list[str] = []
    while i < len(lines) and lines[i].strip() != "---":
        if lines[i].strip():
            cur.append(lines[i].strip())
        elif cur:
            front.append(" ".join(cur))
            cur = []
        i += 1
    if cur:
        front.append(" ".join(cur))
    i += 1
    para: list[str] = []

    def flush():
        if para:
            body.append(inline(" ".join(x.strip() for x in para)))
            body.append("")
            para.clear()

    in_abstract = False
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            text = s[level:].strip()
            if in_abstract:
                body.append("\\end{abstract}")
                in_abstract = False
            if text.lower().startswith("abstract"):
                body.append("\\begin{abstract}")
                in_abstract = True
            elif text.lower() == "references":
                body.append("\\nocite{*}\n\\bibliographystyle{plainnat}\n\\bibliography{references}")
                break
            else:
                cmd = {2: "section", 3: "subsection"}.get(level, "subsubsection")
                body.append(f"\\{cmd}*{{{inline(text)}}}")
                body.append(f"\\addcontentsline{{toc}}{{{cmd}}}{{{inline(text)}}}")
            i += 1
            continue
        if s == "---":
            flush()
            if in_abstract:
                body.append("\\end{abstract}")
                in_abstract = False
            i += 1
            continue
        if s.startswith("$$"):
            flush()
            eq = s.strip("$")
            body.append("\\[" + _esc_math(eq) + "\\]")
            i += 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            body.append(table(rows))
            continue
        if re.match(r"^\s*(-|\d+\.)\s+", ln):
            flush()
            block = []
            while i < len(lines) and lines[i].strip() and (re.match(r"^\s*(-|\d+\.)\s+", lines[i]) or lines[i].startswith("  ")):
                block.append(lines[i])
                i += 1
            body.append(lists(block))
            body.append("")
            continue
        if not s:
            flush()
        else:
            para.append(ln)
        i += 1
    flush()
    if in_abstract:
        body.append("\\end{abstract}")
    fm = "\n\n".join(inline(f.strip()) for f in front)
    return (HEAD + f"\\title{{{inline(title)}}}\n\\date{{}}\n\\author{{}}\n\\begin{{document}}\n\\maketitle\n"
            + "\\vspace{-2.5em}\n{\\small\n" + fm + "\n}\n\n" + "\n".join(body) + "\n\\end{document}\n")


if __name__ == "__main__":
    OUT.write_text(convert(SRC.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(HERE.parent)}")
