#!/usr/bin/env python3
"""Minimal zero-dependency TeX-to-MathML compiler for Seabrook Lab papers.

Converts inline ($...$) and display ($$...$$) LaTeX equations into static,
standards-compliant MathML Core wrapped in <semantics> with an x-tex
<annotation>, requiring zero JavaScript and zero external packages.
"""

from __future__ import annotations

import html
import re
from typing import List, Tuple

SYMBOLS = {
    "alpha": ("mi", "α"),
    "beta": ("mi", "β"),
    "gamma": ("mi", "γ"),
    "delta": ("mi", "δ"),
    "epsilon": ("mi", "ε"),
    "eta": ("mi", "η"),
    "theta": ("mi", "θ"),
    "kappa": ("mi", "κ"),
    "lambda": ("mi", "λ"),
    "mu": ("mi", "μ"),
    "nu": ("mi", "ν"),
    "pi": ("mi", "π"),
    "rho": ("mi", "ρ"),
    "sigma": ("mi", "σ"),
    "tau": ("mi", "τ"),
    "phi": ("mi", "φ"),
    "omega": ("mi", "ω"),
    "Delta": ("mi", "Δ"),
    "Sigma": ("mi", "Σ"),
    "Omega": ("mi", "Ω"),
    "infty": ("mi", "∞"),
    "le": ("mo", "≤"),
    "leq": ("mo", "≤"),
    "ge": ("mo", "≥"),
    "geq": ("mo", "≥"),
    "ne": ("mo", "≠"),
    "neq": ("mo", "≠"),
    "approx": ("mo", "≈"),
    "equiv": ("mo", "≡"),
    "times": ("mo", "×"),
    "cdot": ("mo", "⋅"),
    "pm": ("mo", "±"),
    "implies": ("mo", "⇒"),
    "to": ("mo", "→"),
    "rightarrow": ("mo", "→"),
    "leftarrow": ("mo", "←"),
    "in": ("mo", "∈"),
    "notin": ("mo", "∉"),
    "dots": ("mo", "…"),
    "ldots": ("mo", "…"),
    "cdots": ("mo", "⋯"),
    "lceil": ("mo", "⌈"),
    "rceil": ("mo", "⌉"),
    "lfloor": ("mo", "⌊"),
    "rfloor": ("mo", "⌋"),
    "sum": ("mo", "∑"),
    "prod": ("mo", "∏"),
}

FUNC_OPS = {
    "min": "min",
    "max": "max",
    "log": "log",
    "exp": "exp",
    "inf": "inf",
    "sup": "sup",
    "arg": "arg",
    "lim": "lim",
}

SPACES = {
    "!": None,
    ",": "0.167em",
    ";": "0.278em",
    ":": "0.222em",
    " ": "0.25em",
    "quad": "1em",
    "qquad": "2em",
}


class TexParser:
    """Recursive-descent parser turning TeX math into MathML fragments."""

    def __init__(self, src: str, display: bool = False) -> None:
        self.src = src
        self.n = len(src)
        self.pos = 0
        self.display = display

    def peek(self) -> str:
        return self.src[self.pos] if self.pos < self.n else ""

    def skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos].isspace():
            self.pos += 1

    def read_command(self) -> str:
        assert self.src[self.pos] == "\\"
        self.pos += 1
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        if ch.isalpha():
            start = self.pos
            while self.pos < self.n and self.src[self.pos].isalpha():
                self.pos += 1
            return self.src[start : self.pos]
        self.pos += 1
        return ch

    def read_brace_raw(self) -> str:
        """Read a raw {...} group as text (for \\text{}, \\begin{}, etc.)."""
        self.skip_ws()
        if self.peek() != "{":
            if self.pos < self.n:
                ch = self.src[self.pos]
                self.pos += 1
                return ch
            return ""
        self.pos += 1
        depth = 1
        out: List[str] = []
        while self.pos < self.n and depth > 0:
            ch = self.src[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                nxt = self.src[self.pos + 1]
                if nxt in ("_", "%", "&", "#", "{", "}", "$"):
                    out.append(nxt)
                    self.pos += 2
                    continue
            if ch == "{":
                depth += 1
                out.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    out.append(ch)
            else:
                out.append(ch)
            self.pos += 1
        return "".join(out)

    def read_delimiter(self) -> str:
        self.skip_ws()
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        if ch == ".":
            self.pos += 1
            return ""
        if ch == "\\":
            cmd = self.read_command()
            if cmd in ("{", "}"):
                return cmd
            if cmd in SYMBOLS:
                return SYMBOLS[cmd][1]
            if cmd == "|":
                return "‖"
            return cmd
        self.pos += 1
        return ch

    def parse_until(self, stops: Tuple[str, ...]) -> List[str]:
        items: List[str] = []
        while self.pos < self.n:
            self.skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if ch in stops:
                break
            if ch == "\\" and ("\\end" in stops or "\\right" in stops or "\\\\" in stops):
                save = self.pos
                cmd = self.read_command()
                if cmd == "\\" and "\\\\" in stops:
                    self.pos = save
                    break
                if cmd == "end" and "\\end" in stops:
                    self.pos = save
                    break
                if cmd == "right" and "\\right" in stops:
                    self.pos = save
                    break
                self.pos = save
            atom = self.parse_scripted_atom()
            if atom:
                items.append(atom)
        return items

    def wrap_mrow(self, items: List[str]) -> str:
        if not items:
            return "<mrow></mrow>"
        if len(items) == 1:
            return items[0]
        return f"<mrow>{''.join(items)}</mrow>"

    def parse_group_arg(self) -> str:
        self.skip_ws()
        if self.peek() == "{":
            self.pos += 1
            items = self.parse_until(("}",))
            if self.peek() == "}":
                self.pos += 1
            return self.wrap_mrow(items)
        return self.parse_atom()

    def parse_scripted_atom(self) -> str:
        base, is_big_op = self.parse_atom_with_meta()
        if not base:
            return ""
        sub = None
        sup = None
        while True:
            self.skip_ws()
            ch = self.peek()
            if ch == "_" and sub is None:
                self.pos += 1
                sub = self.parse_group_arg()
            elif ch == "^" and sup is None:
                self.pos += 1
                sup = self.parse_group_arg()
            else:
                break
        if sub is not None and sup is not None:
            tag = "munderover" if (is_big_op and self.display) else "msubsup"
            return f"<{tag}>{base}{sub}{sup}</{tag}>"
        if sub is not None:
            tag = "munder" if (is_big_op and self.display) else "msub"
            return f"<{tag}>{base}{sub}</{tag}>"
        if sup is not None:
            tag = "mover" if (is_big_op and self.display) else "msup"
            return f"<{tag}>{base}{sup}</{tag}>"
        return base

    def parse_atom(self) -> str:
        atom, _ = self.parse_atom_with_meta()
        return atom

    def parse_atom_with_meta(self) -> Tuple[str, bool]:
        self.skip_ws()
        if self.pos >= self.n:
            return ("", False)
        ch = self.src[self.pos]

        # Group {...}
        if ch == "{":
            self.pos += 1
            items = self.parse_until(("}",))
            if self.peek() == "}":
                self.pos += 1
            return (self.wrap_mrow(items), False)

        # Numbers (including commas/decimals like 262,144 or 0.05)
        if ch.isdigit():
            start = self.pos
            while self.pos < self.n:
                c = self.src[self.pos]
                if c.isdigit():
                    self.pos += 1
                elif c in (".", ",") and self.pos + 1 < self.n and self.src[self.pos + 1].isdigit():
                    # Only treat comma as thousands separator if 3 digits follow
                    if c == "," and not (
                        self.pos + 3 < self.n
                        and self.src[self.pos + 1 : self.pos + 4].isdigit()
                    ):
                        break
                    self.pos += 1
                else:
                    break
            return (f"<mn>{html.escape(self.src[start:self.pos])}</mn>", False)

        # Identifiers (single ASCII letter)
        if ch.isalpha():
            self.pos += 1
            return (f"<mi>{html.escape(ch)}</mi>", False)

        # Commands
        if ch == "\\":
            cmd = self.read_command()
            if cmd in SPACES:
                w = SPACES[cmd]
                return (f'<mspace width="{w}"/>' if w else "", False)
            if cmd in ("{", "}"):
                return (f'<mo stretchy="false">{html.escape(cmd)}</mo>', False)
            if cmd in ("%", "_", "&", "#", "$"):
                return (f"<mo>{html.escape(cmd)}</mo>", False)
            if cmd in SYMBOLS:
                tag, glyph = SYMBOLS[cmd]
                is_big = cmd in ("sum", "prod")
                if is_big:
                    return (f'<mo movablelimits="true">{glyph}</mo>', True)
                return (f"<{tag}>{html.escape(glyph)}</{tag}>", False)
            if cmd in FUNC_OPS:
                return (f'<mi mathvariant="normal">{FUNC_OPS[cmd]}</mi>', False)
            if cmd in ("text", "mathrm", "operatorname"):
                raw = self.read_brace_raw()
                # Preserve leading/trailing spaces inside mtext using non-breaking space if needed
                txt = html.escape(raw).replace(" ", "\u00a0") if (raw.startswith(" ") or raw.endswith(" ")) else html.escape(raw)
                return (f"<mtext>{txt}</mtext>", False)
            if cmd in ("frac", "dfrac", "tfrac"):
                num = self.parse_group_arg()
                den = self.parse_group_arg()
                if cmd == "dfrac":
                    return (f'<mstyle displaystyle="true"><mfrac>{num}{den}</mfrac></mstyle>', False)
                return (f"<mfrac>{num}{den}</mfrac>", False)
            if cmd == "hat":
                body = self.parse_group_arg()
                return (f'<mover accent="true">{body}<mo>^</mo></mover>', False)
            if cmd == "bar":
                body = self.parse_group_arg()
                return (f'<mover accent="true">{body}<mo>¯</mo></mover>', False)
            if cmd == "tilde":
                body = self.parse_group_arg()
                return (f'<mover accent="true">{body}<mo>~</mo></mover>', False)
            if cmd == "sqrt":
                body = self.parse_group_arg()
                return (f"<msqrt>{body}</msqrt>", False)
            if cmd == "left":
                ldelim = self.read_delimiter()
                inner = self.parse_until(("\\right",))
                rdelim = ""
                if self.pos < self.n and self.src[self.pos] == "\\":
                    cmd2 = self.read_command()
                    if cmd2 == "right":
                        rdelim = self.read_delimiter()
                parts: List[str] = []
                if ldelim:
                    parts.append(f'<mo stretchy="true">{html.escape(ldelim)}</mo>')
                parts.extend(inner)
                if rdelim:
                    parts.append(f'<mo stretchy="true">{html.escape(rdelim)}</mo>')
                return (f"<mrow>{''.join(parts)}</mrow>", False)
            if cmd == "begin":
                env = self.read_brace_raw().strip()
                return (self.parse_environment(env), False)
            if cmd == "tag":
                # Handled at top level; if nested, consume cleanly
                _ = self.read_brace_raw()
                return ("", False)
            # Fallback for unknown command
            return (f"<mtext>{html.escape(cmd)}</mtext>", False)

        # Ordinary operators & punctuation
        self.pos += 1
        if ch == "-":
            return ("<mo>−</mo>", False)
        if ch == "*":
            return ("<mo>∗</mo>", False)
        if ch in ("–", "—"):
            return (f"<mo>{ch}</mo>", False)
        if ch == "%":
            return ("<mo>%</mo>", False)
        if ch in ("(", ")", "[", "]"):
            return (f'<mo stretchy="false">{html.escape(ch)}</mo>', False)
        return (f"<mo>{html.escape(ch)}</mo>", False)

    def parse_environment(self, env: str) -> str:
        rows: List[List[str]] = []
        current_row: List[str] = []
        while self.pos < self.n:
            cell_items = self.parse_until(("&", "\\\\", "\\end"))
            current_row.append(self.wrap_mrow(cell_items))
            self.skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if ch == "&":
                self.pos += 1
                continue
            if ch == "\\":
                save = self.pos
                cmd = self.read_command()
                if cmd == "\\":
                    # Optional spacing bracket e.g. \\[6pt]
                    self.skip_ws()
                    if self.peek() == "[":
                        while self.pos < self.n and self.src[self.pos] != "]":
                            self.pos += 1
                        if self.peek() == "]":
                            self.pos += 1
                    rows.append(current_row)
                    current_row = []
                    continue
                if cmd == "end":
                    _ = self.read_brace_raw()
                    if current_row and any(c != "<mrow></mrow>" for c in current_row):
                        rows.append(current_row)
                    break
                self.pos = save
                break
        mtrs = []
        for row in rows:
            tds = "".join(f"<mtd>{cell}</mtd>" for cell in row)
            mtrs.append(f"<mtr>{tds}</mtr>")
        if env == "cases":
            case_mtrs = []
            for row in rows:
                tds = []
                for idx, cell in enumerate(row):
                    if idx == 0 and len(row) > 1:
                        tds.append(f'<mtd><mrow>{cell}<mspace width="1.1em"/></mrow></mtd>')
                    else:
                        tds.append(f"<mtd>{cell}</mtd>")
                case_mtrs.append(f"<mtr>{''.join(tds)}</mtr>")
            return (
                '<mrow class="math-cases"><mo stretchy="true">{</mo>'
                f'<mtable class="cases">{"".join(case_mtrs)}</mtable>'
                "</mrow>"
            )
        if env in ("aligned", "align", "align*"):
            return (
                f'<mtable class="aligned">{"".join(mtrs)}</mtable>'
            )
        return f'<mtable>{"".join(mtrs)}</mtable>'


TAG_RE = re.compile(r"\\tag\{([^}]+)\}\s*$")


def tex_to_mathml(tex: str, display: bool = False) -> Tuple[str, str]:
    """Return (mathml_html, eq_tag_or_empty)."""
    cleaned = tex.strip()
    eq_tag = ""
    if display:
        m = TAG_RE.search(cleaned)
        if m:
            eq_tag = m.group(1).strip()
            cleaned = cleaned[: m.start()].strip()
    if display and "\\begin{" not in cleaned and "\\qquad" in cleaned and len(cleaned) > 120:
        clauses = [c.strip() for c in cleaned.split("\\qquad") if c.strip()]
        rows = []
        for cl in clauses:
            p = TexParser(cl, display=True)
            rows.append(f"<mtr><mtd>{p.wrap_mrow(p.parse_until(()))}</mtd></mtr>")
        body = f'<mtable rowspacing="0.55em">{"".join(rows)}</mtable>'
    else:
        parser = TexParser(cleaned, display=display)
        items = parser.parse_until(())
        body = parser.wrap_mrow(items)
    ann = f'<annotation encoding="application/x-tex">{html.escape(cleaned)}</annotation>'
    disp_attr = ' display="block"' if display else ""
    mathml = f'<math xmlns="http://www.w3.org/1998/Math/MathML"{disp_attr}><semantics>{body}{ann}</semantics></math>'
    return mathml, eq_tag


def render_inline_math(tex: str) -> str:
    mathml, _ = tex_to_mathml(tex, display=False)
    return f'<span class="katex">{mathml}</span>'


ALIGNED_ENV_RE = re.compile(r"^\\begin\{aligned\}(.*?)\\end\{aligned\}$", re.S)


def split_top_level_aligned_rows(inner: str) -> List[List[str]]:
    """Split a top-level \\begin{aligned}...\\end{aligned} into rows & &-cells without breaking nested environments."""
    rows: List[List[str]] = []
    cur_row: List[str] = []
    cur: List[str] = []
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        if inner.startswith("\\begin{", i):
            depth += 1
            cur.append("\\begin{")
            i += 7
            continue
        if inner.startswith("\\end{", i):
            depth = max(0, depth - 1)
            cur.append("\\end{")
            i += 5
            continue
        if depth == 0 and inner[i] == "&":
            cur_row.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        if depth == 0 and inner.startswith("\\\\", i):
            cur_row.append("".join(cur).strip())
            rows.append(cur_row)
            cur_row = []
            cur = []
            i += 2
            while i < n and inner[i].isspace():
                i += 1
            if i < n and inner[i] == "[":
                end_b = inner.find("]", i)
                if end_b != -1:
                    i = end_b + 1
            continue
        cur.append(inner[i])
        i += 1
    tail = "".join(cur).strip()
    if tail or cur_row:
        cur_row.append(tail)
        if any(c for c in cur_row):
            rows.append(cur_row)
    return rows


def render_display_math(tex: str) -> str:
    cleaned = tex.strip()
    eq_tag = ""
    m_tag = TAG_RE.search(cleaned)
    if m_tag:
        eq_tag = m_tag.group(1).strip()
        cleaned = cleaned[: m_tag.start()].strip()

    tag_html = f'<span class="eq-tag">({html.escape(eq_tag)})</span>' if eq_tag else ""
    eq_id = f' id="eq-{re.sub(r"[^a-zA-Z0-9]+", "-", eq_tag).strip("-").lower()}"' if eq_tag else ""

    # Render top-level \begin{aligned}...\end{aligned} as a crisp CSS Grid of MathML cells
    # so right/left alignment at = / <= works identically across Chrome, Safari, and Firefox.
    m_al = ALIGNED_ENV_RE.match(cleaned)
    if m_al:
        rows = split_top_level_aligned_rows(m_al.group(1).strip())
        if rows and all(len(r) == 2 for r in rows):
            cells_html = []
            for lhs, rhs in rows:
                lhs_mml, _ = tex_to_mathml(lhs, display=True)
                rhs_mml, _ = tex_to_mathml(rhs, display=True)
                cells_html.append(f'<span class="eq-lhs">{lhs_mml}</span><span class="eq-rhs">{rhs_mml}</span>')
            grid = f'<div class="math-aligned">{"".join(cells_html)}</div>'
            return f'<div class="math-display"{eq_id}><div class="math-eq">{grid}</div>{tag_html}</div>'

    mathml, _ = tex_to_mathml(tex, display=True)
    return f'<div class="math-display"{eq_id}><div class="math-eq">{mathml}</div>{tag_html}</div>'
