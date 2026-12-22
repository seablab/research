#!/usr/bin/env python3
"""Static site generator for Seabrook Lab Research (lab.seabrook.co/research/).

Builds:
  - /research/                              Chronological bibliography (papers + field reports)
  - /research/<paper-slug>/                 Published v1.0 preprints (HTML + verified PDF + .bib)
  - /research/<alias-slug>/                 Canonical redirect pages for alternate published slugs
  - /research/<study-slug>/                 Field reports discovered from studies/*/FIELD_REPORT.md
  - /research/assets/                       Self-hosted STIX Two Text fonts, license, CSS, and JS

Uses Python 3.11+ standard library only (zero third-party dependencies, works offline).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tex_mathml  # noqa: E402

REPO_ROOT = TOOLS_DIR.parent
STUDIES_DIR = REPO_ROOT / "studies"
PAPERS_DIR = REPO_ROOT / "papers"
SITE_ASSETS_DIR = REPO_ROOT / "site_assets"

SITE_ORIGIN = "https://lab.seabrook.co"
PAGES_BASE = f"{SITE_ORIGIN}/research"
REPO_BLOB_BASE = "https://github.com/seablab/research/tree/main/studies"

ICON_READ = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 6c-2-1.5-5.8-2.5-10-2v15c4.2-.5 8 .5 10 2 2-1.5 5.8-2.5 10-2V4c-4.2-.5-8 .5-10 2Zm0 0v15"/>'
    "</svg>"
)
ICON_PDF = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M6 2h8l5 5v15H5V2h1m8 0v6h5M8 12h8m-8 4h6"/></svg>'
)
ICON_DOWNLOAD = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg>'
)
ICON_CITE = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10 5H4v8h4a5 5 0 0 1-4 5M10 5v8a7 7 0 0 1-5.5 7M20 5h-6v8h4a5 5 0 0 1-4 5m6-13v8a7 7 0 0 1-5.5 7"/></svg>'
)
ICON_CODE = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/></svg>'
)
ICON_TOC = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M8 6h14M8 12h14M8 18h14M2 6h1M2 12h1M2 18h1"/></svg>'
)
ICON_ZOOM = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M7 10h6m-3-3v6"/></svg>'
)
ICON_CLOSE = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m6 6 12 12M6 18 18 6"/></svg>'
)
ICON_COPY = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="8" y="8" width="12" height="13" rx="1.5"/><path d="M16 5V3H4v13h1"/></svg>'
)

FAVICON_LINK = '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 32 32\'%3E%3Crect width=\'32\' height=\'32\' fill=\'%23fcfbf7\'/%3E%3Ctext x=\'16\' y=\'23\' text-anchor=\'middle\' font-family=\'Georgia,serif\' font-size=\'22\' fill=\'%23164f83\'%3ES%3C/text%3E%3C/svg%3E">'

# Preserved from existing build_pages.py diff: identifiers styled as code in field reports.
NUMERIC_RATE_RE = re.compile(r"^[~$±<>≤≥+-]*\d[\d,.]*(?:[KMBkmb%s×x]+)?(?:/[\dA-Za-z]+)?$")
CODE_IDENT_RE = re.compile(
    r"(^/|[/_{}]|^--|\.py$|\.jsonl?$|\.txt$|\.md$|\.tsv$|\.csv$|"
    r"^[a-z0-9]+-[a-z0-9.-]+$|^(subq|gpt|pplx|claude|qwen|jev|microsoft|openai|anthropic|perplexity|typesafe|deepseek|gemini|grok|llama)[-_/.]|"
    r"^(json_schema|response_format|perm_idx|max_tokens|cost_usd|cached_tokens|reasoning_tokens|wait_headers_s|strict_whole_json|archived_extractor|last_complete_json|"
    r"multi_turn|single_user|system_prefix|reopen\(\)|sendall\(\)|frozen|mutable-tail|local_private|"
    r"abstention_swap|evidence_swap|remove_notice|add_notice|packet_count_bucket|packet_internal_extremum|"
    r"noul|logprobs|batch_240k|fresh_\d+|d\d+k_\d+|arena_1m|arena_3m|b2_shuffled|b2_remapped|ssa_\w+|"
    r"Seq:|Rev:|BM25|RRF|SSE|HBM|KV|NVMe|DRAM|FP8|JSONL?|HTTP|API|CLI|SHA-256|UTC))"
)

# Paper backtick classification (matching approved Seabrook Lab typography):
# 1. Numeric / measurement values & ranges -> <span class="measure">
_MEAS_ATOM = (
    r"(?:[~$±<>≤≥+-]*\s*)?\d[\d,.]*(?:\s*(?:%|pp|s|ms|min|hr|h|M|K|B|KB|KiB|MB|GiB|TB|x|×|tok|tokens|c|cents|W|\+))?"
    r"(?:\s*/\s*(?:1K|K|M|q|query|fix|s|min|dec|tok|bank|turn|call|stage|hop))?"
)
MEASURE_RE = re.compile(
    rf"^(?:"
    rf"{_MEAS_ATOM}(?:\s*(?:/|–|-|×|x|→|->|>|<|≤|≥|=)\s*{_MEAS_ATOM})*"
    rf"(?:\s*/\s*)?"
    rf"|/\s*{_MEAS_ATOM}"
    rf")$"
)

# 2. Actual code / paths / API literals / identifiers / model slugs -> <code>
PAPER_CODE_RE = re.compile(
    r"(?<!\s)/(?!\s)|[_{}]|--|\(\)$|\.(?:py|json|jsonl|tsv|csv|md|txt|sh|bib)$|"
    r"^(?:frozen|mutable-tail|openai/|anthropic/|google/|x-ai/|deepseek/|qwen|gpt-|subq-|claude-|gemini-|grok-|"
    r"Q\d+\.\.Q\d+|STAGE\d|RESTRICTED_|SPXF_|HTTP\s+\d|Seq:|Rev:|B_\w+|U_\w+|A\d\d|K\s*=|alpha_|p\s*=|"
    r"compiler_rejected|UNSUPPORTED|UNRESOLVED|insufficient_scope|BORDERLINE|VERIFIED|PARTIAL|HYPOTHESIS|"
    r"cached_tokens|resident_tier|cache_ttl|kv_blocks|workspace_id|bank_id|expectedLastSeq|"
    r"rfc_catalog|errata_catalog|all_files|read_file|group_by|lowercase_only|spxf_|verify_paper|"
    r"gate_[a-z0-9_]+|exp_[a-z0-9_]+|reasoning_context|stage2_|terra_|receipts_v2|\.sealed|studies/)"
)
PLAIN_PROSE_BACKTICK_RE = re.compile(
    r"^(?:n/a|TP\s*/\s*FP\s*/\s*FN|SPxF\b.*|[A-Z][a-z]+(?:\s+[A-Za-z+&/-]+)+\s+\([A-Z]_[a-z_]+\))$"
)


def read_png_dimensions(path: Path) -> Tuple[int, int]:
    """Read (width, height) from a PNG header using stdlib only."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
        if len(hdr) == 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", hdr[16:24])
            return int(w), int(h)
    except OSError:
        pass
    return 0, 0


def upgrade_operators_escaped(escaped_text: str) -> str:
    """Upgrade plain ASCII arrows and inequalities in HTML-escaped non-code prose."""
    out = re.sub(r"(?<=\s)-&gt;(?=\s|$|[.,;:\)])", "→", escaped_text)
    out = re.sub(r"^(&nbsp;|\s)*-&gt;(?=\s)", lambda m: (m.group(1) or "") + "→", out)
    out = re.sub(r"(?<=\s)&lt;=(?=\s*\d)", "≤", out)
    out = re.sub(r"(?<=\s)&gt;=(?=\s*\d)", "≥", out)
    out = re.sub(r"^&lt;=(?=\s*\d)", "≤", out)
    out = re.sub(r"^&gt;=(?=\s*\d)", "≥", out)
    return out


def upgrade_operators_raw(raw_text: str) -> str:
    """Upgrade plain ASCII arrows and inequalities inside non-code measure/label spans."""
    out = re.sub(r"(?<=[\s\w%])->(?=[\s\w~$]|$)", "→", raw_text)
    out = re.sub(r"\s*->\s*", " → ", out) if "->" in raw_text else out
    out = re.sub(r"(^|[\s(])<=(?=\s*\d)", r"\1≤", out)
    out = re.sub(r"(^|[\s(])>=(?=\s*\d)", r"\1≥", out)
    return out


def add_code_wbr(escaped_code: str) -> str:
    """Allow long snake_case/path code identifiers inside table headers to wrap cleanly at delimiters."""
    return re.sub(r"(?:(?<=[A-Za-z0-9]{3})_|/|(?<!\.)\.(?!\.))(?=[A-Za-z0-9])", lambda m: m.group(0) + "<wbr>", escaped_code)


def strip_date_prefix(dirname: str) -> str:
    return re.sub(r"^\d{4}-\d{2}-", "", dirname)


def slugify_id(text: str) -> str:
    clean = re.sub(r"[`*_]", "", text)
    clean = re.sub(r"[^a-zA-Z0-9\s.-]+", "", clean).strip().lower()
    # Numbered sections: "1. Introduction" -> "sec-1", "3.2 The five-stage..." -> "sec-3-2"
    m = re.match(r"^(\d+(?:\.\d+)*)\b", clean)
    if m:
        return "sec-" + m.group(1).replace(".", "-")
    if clean == "abstract":
        return "abstract"
    if clean == "references":
        return "references"
    slug = re.sub(r"[\s.]+", "-", clean).strip("-")
    return slug or "section"


def normalize_site_href(url: str) -> str:
    """Convert same-origin lab.seabrook.co URLs to root-relative paths.

    Root-relative paths (/research/..., /tornus/, /) work identically on
    https://lab.seabrook.co and in the local interconnected preview server.
    """
    if url == SITE_ORIGIN or url == f"{SITE_ORIGIN}/":
        return "/"
    if url.startswith(f"{SITE_ORIGIN}/"):
        return url[len(SITE_ORIGIN) :]
    return url


def split_title_subtitle(full_title: str) -> Tuple[str, str]:
    if ": " in full_title:
        t, sub = full_title.split(": ", 1)
        return t.strip(), sub.strip()
    return full_title.strip(), ""


def format_subtitle_html(subtitle: str) -> str:
    escaped = html.escape(subtitle)
    escaped = escaped.replace("Multi-Bank", '<span class="nowrap">Multi-Bank</span>')
    return escaped


def find_inline_math_spans(text: str) -> List[Tuple[int, int, str]]:
    """Locate genuine inline TeX math spans $...$ while ignoring currency amounts."""
    out: List[Tuple[int, int, str]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "$":
            if i + 1 < n and text[i + 1] == "$":
                i += 2
                continue
            j = text.find("$", i + 1)
            if j != -1 and "\n" not in text[i + 1 : j]:
                inner = text[i + 1 : j]
                if inner and not inner[0].isspace() and not inner[-1].isspace():
                    inner_notext = re.sub(r"\\text\{[^}]*\}", "", inner)
                    inner_nocmd = re.sub(r"\\[A-Za-z]+", "", inner_notext)
                    is_currency = False
                    if inner[0].isdigit():
                        has_math_op = any(ch in inner_notext for ch in ("\\", "^", "_", "="))
                        has_prose = bool(re.search(r"\b[a-z]{3,}\b", inner_nocmd))
                        if not has_math_op or has_prose:
                            is_currency = True
                    else:
                        if re.search(
                            r"\b(the|and|for|with|from|across|under|calls|tokens|cents|warm|cold|total|cost|per|vs)\b",
                            inner_nocmd,
                        ):
                            is_currency = True
                    if not is_currency:
                        out.append((i, j + 1, inner))
                        i = j + 1
                        continue
        i += 1
    return out


def format_paper_inline(
    text: str,
    known_ids: Optional[set[str]] = None,
    is_reference: bool = False,
    in_table_header: bool = False,
) -> str:
    """Render inline Markdown + TeX math for published papers."""
    tokens: Dict[str, str] = {}

    def stash(fragment: str) -> str:
        key = f"\x00T{len(tokens)}\x00"
        tokens[key] = fragment
        return key

    # 0. References cleanup: deduplicate redundant arXiv URLs and unwrap backticked URLs
    if is_reference:
        # Remove trailing raw/backticked https://arxiv.org/abs/<id> when arXiv:<id> already appears
        arxiv_ids = set(re.findall(r"\barXiv:(\d{4}\.\d{4,5}(?:v\d+)?)\b", text))
        for aid in arxiv_ids:
            text = re.sub(
                rf"\s*\.?\s*`?https?://arxiv\.org/abs/{re.escape(aid)}/?`?\.?",
                ".",
                text,
            )
        text = re.sub(r"\.\.+", ".", text)
        # Unwrap backticked URLs so step 4 turns them into clickable links
        text = re.sub(r"`(https?://[^`\s]+)`", r"\1", text)

    # 1. Backtick spans first (so math/emphasis never touches code)
    def repl_code(m: re.Match[str]) -> str:
        raw = m.group(1)
        stripped = raw.strip()
        if MEASURE_RE.match(stripped):
            esc = html.escape(upgrade_operators_raw(raw))
            return stash(f'<span class="measure">{esc}</span>')
        if PLAIN_PROSE_BACKTICK_RE.match(stripped):
            esc = html.escape(upgrade_operators_raw(raw))
            return stash(f"<span>{esc}</span>")
        if PAPER_CODE_RE.search(raw):
            esc = html.escape(raw)
            if in_table_header:
                esc = add_code_wbr(esc)
            return stash(f"<code>{esc}</code>")
        # Short numeric/unit ranges not matched above stay in measure numerals
        if re.match(r"^[~$±<>≤≥+-]*\d[\d,.]*(?:\s*(?:s|ms|c|cents|tok|M|K|%|x|×))", stripped):
            esc = html.escape(upgrade_operators_raw(raw))
            return stash(f'<span class="measure">{esc}</span>')
        esc = html.escape(upgrade_operators_raw(raw))
        return stash(f"<span>{esc}</span>")

    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 2. Inline TeX math ($...$), binding adjacent punctuation tightly so (, ), , never orphan
    math_spans = find_inline_math_spans(text)
    if math_spans:
        parts: List[str] = []
        last = 0
        n_txt = len(text)
        for a, b, expr in math_spans:
            lead = ""
            trail = ""
            start_idx = a
            end_idx = b
            # Only bind short/medium formulas so long equations can still wrap on phones
            if len(expr) <= 50:
                if start_idx > last and text[start_idx - 1] in "([":
                    lead = text[start_idx - 1]
                    start_idx -= 1
                while end_idx < n_txt and text[end_idx] in ")].,;:" and len(trail) < 2:
                    trail += text[end_idx]
                    end_idx += 1
            parts.append(text[last:start_idx])
            math_html = tex_mathml.render_inline_math(expr)
            if lead or trail:
                parts.append(
                    stash(f'<span class="nowrap">{html.escape(lead)}{math_html}{html.escape(trail)}</span>')
                )
            else:
                parts.append(stash(math_html))
            last = end_idx
        parts.append(text[last:])
        text = "".join(parts)

    # 3. Markdown links [label](url)
    def repl_link(m: re.Match[str]) -> str:
        label = format_paper_inline(
            m.group(1),
            known_ids=known_ids,
            is_reference=is_reference,
            in_table_header=in_table_header,
        )
        raw_url = m.group(2).strip()
        url = normalize_site_href(raw_url)
        ext = url.startswith("http://") or url.startswith("https://")
        cls = ' class="refurl"' if (is_reference and raw_url == m.group(1).strip()) else ""
        target = ' target="_blank" rel="noopener"' if ext else ""
        return stash(f'<a href="{html.escape(url, quote=True)}"{cls}{target}>{label}</a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 4. Bare URLs and arXiv IDs (especially inside References)
    if is_reference:
        def repl_arxiv(m: re.Match[str]) -> str:
            aid = m.group(1)
            return stash(
                f'<a href="https://arxiv.org/abs/{aid}" target="_blank" rel="noopener">arXiv:{aid}</a>'
            )

        def repl_bare_url(m: re.Match[str]) -> str:
            url = m.group(0)
            trail = ""
            while url and url[-1] in ".,;:)":
                trail = url[-1] + trail
                url = url[:-1]
            return (
                stash(
                    f'<a href="{html.escape(url, quote=True)}" class="refurl" target="_blank" rel="noopener">{html.escape(url)}</a>'
                )
                + trail
            )

        text = re.sub(r"https?://[^\s<>)]+", repl_bare_url, text)
        text = re.sub(r"\barXiv:(\d{4}\.\d{4,5}(?:v\d+)?)\b", repl_arxiv, text)

    # 5. Escape remaining plain text, upgrade ASCII operators, stash Markdown backslash escapes (\*)
    text = html.escape(text)
    if not is_reference:
        text = upgrade_operators_escaped(text)
    text = re.sub(r"\\([*_`])", lambda m: stash(m.group(1)), text)

    # 6. Bold & italics
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)

    # 7. Internal cross-references (§3.2, Table 4.1, Figure 1) when targets exist
    if known_ids and not is_reference:
        def repl_sec(m: re.Match[str]) -> str:
            num = m.group(1)
            tid = "sec-" + num.replace(".", "-")
            if tid in known_ids:
                return f'<a class="xref" href="#{tid}">§{num}</a>'
            return m.group(0)

        def repl_table(m: re.Match[str]) -> str:
            num = m.group(1)
            tid = "table-" + num.replace(".", "-")
            if tid in known_ids:
                return f'<a class="xref" href="#{tid}">Table {num}</a>'
            return m.group(0)

        def repl_fig(m: re.Match[str]) -> str:
            num = m.group(1)
            tid = f"fig-{num}"
            if tid in known_ids:
                return f'<a class="xref" href="#{tid}">Figure {num}</a>'
            return m.group(0)

        text = re.sub(r"§(\d+(?:\.\d+)*)", repl_sec, text)
        text = re.sub(r"\bTable\s+(\d+(?:\.\d+)*)\b", repl_table, text)
        text = re.sub(r"\bFigure\s+(\d+)\b", repl_fig, text)

    # 8. Unstash placeholders (nested links may contain stashed tokens)
    for _ in range(3):
        if "\x00T" not in text:
            break
        for k, v in tokens.items():
            if k in text:
                text = text.replace(k, v)
    return text


def format_report_inline(text: str) -> str:
    """Render inline Markdown for field reports, preserving existing Study 1 & 2 style."""
    tokens: Dict[str, str] = {}

    def stash(fragment: str) -> str:
        key = f"\x00R{len(tokens)}\x00"
        tokens[key] = fragment
        return key

    def repl_code(m: re.Match[str]) -> str:
        inner = m.group(1)
        if not NUMERIC_RATE_RE.match(inner.strip()) and CODE_IDENT_RE.search(inner):
            return stash(f"<code>{html.escape(inner)}</code>")
        return stash(f'<span class="measure">{html.escape(upgrade_operators_raw(inner))}</span>')

    text = re.sub(r"`([^`]+)`", repl_code, text)

    def repl_link(m: re.Match[str]) -> str:
        label = format_report_inline(m.group(1))
        raw_url = m.group(2).strip()
        url = normalize_site_href(raw_url)
        ext = url.startswith("http://") or url.startswith("https://")
        target = ' target="_blank" rel="noopener"' if ext else ""
        return stash(f'<a href="{html.escape(url, quote=True)}"{target}>{label}</a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # Bare URLs
    def repl_bare(m: re.Match[str]) -> str:
        raw_url = m.group(0)
        url = normalize_site_href(raw_url)
        ext = url.startswith("http://") or url.startswith("https://")
        target = ' target="_blank" rel="noopener"' if ext else ""
        return stash(f'<a href="{html.escape(url, quote=True)}"{target}>{html.escape(raw_url)}</a>')

    text = re.sub(r"https?://[^\s<>)]+", repl_bare, text)

    text = upgrade_operators_escaped(html.escape(text))
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)

    for _ in range(3):
        if "\x00R" not in text:
            break
        for k, v in tokens.items():
            if k in text:
                text = text.replace(k, v)
    return text


def split_md_table_row(line: str) -> List[str]:
    """Split a Markdown pipe table row while respecting escaped pipes and backticks."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: List[str] = []
    cur: List[str] = []
    in_code = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
            cur.append(ch)
            i += 1
            continue
        if ch == "|" and not in_code:
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def parse_table_alignments(sep_line: str) -> List[str]:
    cells = split_md_table_row(sep_line)
    aligns: List[str] = []
    for c in cells:
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = split_md_table_row(s)
    return bool(cells) and all(re.match(r"^:?-{2,}:?$", c.strip()) for c in cells)


def parse_paper_markdown(
    md_text: str,
    meta: Dict[str, Any],
) -> Tuple[str, List[Dict[str, str]]]:
    """Parse a published WHITEPAPER.md into semantic HTML and TOC entries."""
    # Strip the top print header block before ## Abstract
    idx_abs = md_text.find("\n## Abstract")
    if idx_abs != -1:
        body_md = md_text[idx_abs + 1 :]
    elif md_text.startswith("## Abstract"):
        body_md = md_text
    else:
        body_md = md_text

    lines = body_md.splitlines()

    # Pass 1: collect all heading IDs, table IDs, and figure IDs for cross-references
    known_ids: set[str] = set()
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        hm = re.match(r"^(#{2,4})\s+(.+)$", line)
        if hm:
            known_ids.add(slugify_id(hm.group(2).strip()))
        tm = re.match(r"^\*Table\s+(\d+(?:\.\d+)*)\.", line.strip())
        if tm:
            known_ids.add("table-" + tm.group(1).replace(".", "-"))
    for fig in meta.get("mermaid_figures", []):
        if fig.get("id"):
            known_ids.add(fig["id"])

    # Pass 2: render blocks
    out: List[str] = []
    toc: List[Dict[str, str]] = []
    toc_labels: Dict[str, str] = meta.get("toc_labels", {})
    mermaid_figs = list(meta.get("mermaid_figures", []))
    mermaid_idx = 0

    in_abstract = False
    in_references = False
    pending_table_caption: Optional[str] = None

    i = 0
    n = len(lines)

    def close_abstract_if_open() -> None:
        nonlocal in_abstract
        if in_abstract:
            out.append("</section>")
            in_abstract = False

    def flush_pending_caption() -> None:
        nonlocal pending_table_caption
        if pending_table_caption is not None:
            out.append(f"<p>{format_paper_inline(pending_table_caption, known_ids=known_ids)}</p>")
            pending_table_caption = None

    def parse_list(start: int) -> Tuple[str, int]:
        """Parse nested unordered/ordered Markdown lists."""
        def item_info(line: str) -> Optional[Tuple[int, str, str]]:
            m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
            if m_ul:
                return (len(m_ul.group(1)), "ul", m_ul.group(2))
            m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
            if m_ol:
                return (len(m_ol.group(1)), "ol", m_ol.group(2))
            return None

        first = item_info(lines[start])
        assert first is not None
        base_indent, list_tag, _ = first
        buf: List[str] = [f"<{list_tag}>"]
        j = start
        while j < n:
            if not lines[j].strip():
                # Peek ahead: if next non-blank line continues same list level, consume blank
                k = j + 1
                while k < n and not lines[k].strip():
                    k += 1
                nxt = item_info(lines[k]) if k < n else None
                if nxt is not None and nxt[0] >= base_indent and (nxt[0] > base_indent or nxt[1] == list_tag):
                    j = k
                    continue
                break
            info = item_info(lines[j])
            if info is None or info[0] < base_indent:
                break
            if info[0] == base_indent and info[1] != list_tag:
                break
            if info[0] > base_indent:
                sub_html, j = parse_list(j)
                if buf and buf[-1].endswith("</li>"):
                    buf[-1] = buf[-1][:-5] + sub_html + "</li>"
                else:
                    buf.append(sub_html)
                continue
            # Regular item at base_indent
            item_text_lines = [info[2]]
            j += 1
            while j < n:
                if not lines[j].strip():
                    break
                nxt = item_info(lines[j])
                if nxt is not None:
                    break
                # Continuation line indented
                if re.match(r"^\s+\S", lines[j]) and not lines[j].strip().startswith(("```", "|", "$$")):
                    item_text_lines.append(lines[j].strip())
                    j += 1
                else:
                    break
            item_html = format_paper_inline(
                " ".join(item_text_lines),
                known_ids=known_ids,
                is_reference=in_references,
            )
            # Check for immediate nested list
            sub_html = ""
            if j < n:
                nxt = item_info(lines[j])
                if nxt is not None and nxt[0] > base_indent:
                    sub_html, j = parse_list(j)
            buf.append(f"<li>{item_html}{sub_html}</li>")
        buf.append(f"</{list_tag}>")
        return "".join(buf), j

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            flush_pending_caption()
            i += 1
            continue

        # Display math block $$...$$
        if stripped.startswith("$$"):
            flush_pending_caption()
            if stripped.endswith("$$") and len(stripped) > 4:
                tex = stripped[2:-2].strip()
                i += 1
            else:
                math_lines = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    tail = lines[i].strip()[:-2]
                    if tail:
                        math_lines.append(tail)
                    i += 1
                tex = "\n".join(math_lines).strip()
            out.append(tex_mathml.render_display_math(tex))
            continue

        # Fenced code block (mermaid or shell/code)
        if stripped.startswith("```"):
            flush_pending_caption()
            lang = stripped[3:].strip().lower()
            code_lines: List[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            code_text = "\n".join(code_lines)
            if lang == "mermaid" and mermaid_idx < len(mermaid_figs):
                fig = mermaid_figs[mermaid_idx]
                mermaid_idx += 1
                fid = html.escape(fig["id"])
                img_src = html.escape(fig["image"])
                alt = html.escape(fig["alt"])
                w = fig.get("width", "")
                h = fig.get("height", "")
                dims = f' width="{w}" height="{h}"' if (w and h) else ""
                fig_label = html.escape(fig.get("label", "Figure."))
                fig_cap = fig.get("caption", "")
                out.append(
                    f'<figure id="{fid}" class="diagram">'
                    f'<button type="button" data-zoom="figure" aria-label="Enlarge {fig_label.rstrip(".")}">'
                    f'<img alt="{alt}"{dims} src="{img_src}">'
                    f"<span>{ICON_ZOOM} Enlarge</span>"
                    f"</button>"
                    f"<details><summary>Text version of figure</summary>"
                    f"<pre>{html.escape(code_text)}</pre></details>"
                    f"<figcaption><b>{fig_label}</b> {fig_cap}</figcaption>"
                    f"</figure>"
                )
            else:
                cls = ' class="commands"' if lang in ("sh", "bash", "shell") else ""
                out.append(f'<pre{cls} tabindex="0"><code>{html.escape(code_text)}</code></pre>')
            continue

        # Headings ##, ###, ####
        hm = re.match(r"^(#{2,4})\s+(.+)$", line)
        if hm:
            flush_pending_caption()
            level = len(hm.group(1))
            raw_heading = hm.group(2).strip()
            hid = slugify_id(raw_heading)
            heading_html = format_paper_inline(raw_heading, known_ids=known_ids)
            if level == 2:
                close_abstract_if_open()
                in_references = hid == "references"
                if hid == "abstract":
                    in_abstract = True
                    out.append(f'<section class="abstract"><h2 id="{hid}">{heading_html}</h2>')
                else:
                    out.append(f'<h2 id="{hid}">{heading_html}</h2>')
                # Build TOC entry
                num_match = re.match(r"^(\d+)\.\s+(.+)$", re.sub(r"[`*_]", "", raw_heading))
                full_title_attr = re.sub(r"[`*_]", "", raw_heading)
                short_label = toc_labels.get(hid, num_match.group(2) if num_match else full_title_attr)
                toc.append(
                    {
                        "id": hid,
                        "num": num_match.group(1) if num_match else "",
                        "label": short_label,
                        "title": full_title_attr,
                    }
                )
            else:
                out.append(f'<h{level} id="{hid}">{heading_html}</h{level}>')
            i += 1
            continue

        # Table caption right before a Markdown table: *Table X.Y. ...*
        if re.match(r"^\*Table\s+\d+(?:\.\d+)*\..*\*$", stripped):
            flush_pending_caption()
            # Look ahead to confirm a table follows within 2 lines
            k = i + 1
            while k < n and not lines[k].strip():
                k += 1
            if k + 1 < n and lines[k].strip().startswith("|") and is_table_sep(lines[k + 1]):
                pending_table_caption = stripped[1:-1]
                i += 1
                continue

        # Markdown pipe table
        if stripped.startswith("|") and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = split_md_table_row(lines[i])
            aligns = parse_table_alignments(lines[i + 1])
            i += 2
            rows: List[List[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_md_table_row(lines[i]))
                i += 1
            ncols = len(headers)
            while len(aligns) < ncols:
                aligns.append("left")

            # Caption & IDs
            cap_text = pending_table_caption or ""
            pending_table_caption = None
            tab_id = ""
            tab_label = "Table"
            cap_html = ""
            m_cap = re.match(r"^(Table\s+(\d+(?:\.\d+)*)\.)\s*(.*)$", cap_text)
            if m_cap:
                tab_label = f"Table {m_cap.group(2)}"
                tab_id = "table-" + m_cap.group(2).replace(".", "-")
                cap_html = f"<b>{html.escape(m_cap.group(1))}</b> {format_paper_inline(m_cap.group(3), known_ids=known_ids)}"
            elif cap_text:
                tab_id = f"table-{len(out)}"
                cap_html = format_paper_inline(cap_text, known_ids=known_ids)
            else:
                tab_id = f"table-{len(out)}"

            cap_id = f"caption-{tab_id}"

            # Classify column widths proportionally so compact numeric columns don't steal space from dense ones
            def visible_len(md_cell: str) -> int:
                s = re.sub(r"\$[^$]+\$", "XXXX", md_cell)
                s = re.sub(r"[`*_]", "", s)
                return len(s.strip())

            col_classes: List[str] = []
            for ci in range(ncols):
                h_len = visible_len(headers[ci])
                cell_lens = [visible_len(r[ci]) for r in rows if ci < len(r)]
                p90 = sorted(cell_lens)[int(len(cell_lens) * 0.85)] if cell_lens else 0
                score = max(h_len, p90)
                if ci == 0:
                    col_classes.append("col-lead-sm" if score <= 18 else "col-lead")
                elif score <= 14 and h_len <= 18:
                    col_classes.append("col-xs")
                elif score <= 24 and h_len <= 28:
                    col_classes.append("col-sm")
                elif score <= 42 and h_len <= 44:
                    col_classes.append("col-md")
                else:
                    col_classes.append("col-lg")

            ths = []
            for ci, cell in enumerate(headers):
                al = aligns[ci]
                ccls = col_classes[ci]
                ths.append(
                    f'<th scope="col" align="{al}" class="{ccls}">'
                    f'{format_paper_inline(cell, known_ids=known_ids, in_table_header=True)}</th>'
                )
            trs = []
            for row in rows:
                tds = []
                for ci in range(ncols):
                    cell = row[ci] if ci < len(row) else ""
                    al = aligns[ci]
                    ccls = col_classes[ci]
                    tds.append(f'<td align="{al}" class="{ccls}">{format_paper_inline(cell, known_ids=known_ids)}</td>')
                trs.append(f"<tr>{''.join(tds)}</tr>")

            figcaption = f'<figcaption id="{cap_id}">{cap_html}</figcaption>' if cap_html else ""
            aria_ref = f' aria-labelledby="{cap_id}"' if cap_html else ""
            wide_cls = " wide-table" if ncols >= 6 else ""
            out.append(
                f'<figure class="table-figure{wide_cls}" id="{tab_id}">'
                f"{figcaption}"
                f'<div class="table-tools">'
                f'<button type="button" class="expand" data-zoom="table" aria-label="Expand {html.escape(tab_label)}">'
                f"{ICON_ZOOM} Expand table</button>"
                f'<span class="scroll-hint" hidden>Scroll horizontally →</span>'
                f"</div>"
                f'<div class="tabscroll-shell">'
                f'<div class="tabscroll" tabindex="0" role="region"{aria_ref}>'
                f'<table class="cols-{ncols}"><thead><tr>{"".join(ths)}</tr></thead>'
                f"<tbody>{''.join(trs)}</tbody></table></div></div></figure>"
            )
            continue

        # Lists (unordered or ordered)
        if re.match(r"^\s*(?:[-*]|\d+\.)\s+", line):
            flush_pending_caption()
            list_html, i = parse_list(i)
            out.append(list_html)
            continue

        # Blockquote
        if stripped.startswith(">"):
            flush_pending_caption()
            q_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(
                f'<blockquote class="author-note"><p>{format_paper_inline(" ".join(q_lines), known_ids=known_ids)}</p></blockquote>'
            )
            continue

        # Paragraph
        flush_pending_caption()
        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s == "---"
                or nxt_s.startswith(("#", ">", "```", "$$", "|"))
                or re.match(r"^\s*(?:[-*]|\d+\.)\s+", nxt)
            ):
                break
            p_lines.append(nxt_s)
            i += 1
        para_text = " ".join(p_lines)
        out.append(f"<p>{format_paper_inline(para_text, known_ids=known_ids, is_reference=in_references)}</p>")

    close_abstract_if_open()
    return "\n".join(out), toc


def parse_report_markdown(
    md_text: str,
    repo_url: str,
    study_dir: Optional[Path] = None,
    toc_labels: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, List[Dict[str, str]]]:
    """Parse a study FIELD_REPORT.md into (title, body_html, toc)."""
    toc_label_map = toc_labels or {}
    lines = md_text.splitlines()
    title = "Field Report"
    body_start = 0
    for idx, line in enumerate(lines):
        if line.startswith("# "):
            title = line[2:].strip()
            body_start = idx + 1
            break

    lines = lines[body_start:]
    out: List[str] = []
    toc: List[Dict[str, str]] = []
    seen_ids: Dict[str, int] = {}

    def unique_id(raw: str) -> str:
        base = slugify_id(raw)
        if base not in seen_ids:
            seen_ids[base] = 1
            return base
        seen_ids[base] += 1
        return f"{base}-{seen_ids[base]}"

    i = 0
    n = len(lines)

    def parse_list(start: int) -> Tuple[str, int]:
        def item_info(line: str) -> Optional[Tuple[int, str, str]]:
            m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
            if m_ul:
                return (len(m_ul.group(1)), "ul", m_ul.group(2))
            m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
            if m_ol:
                return (len(m_ol.group(1)), "ol", m_ol.group(2))
            return None

        first = item_info(lines[start])
        assert first is not None
        base_indent, list_tag, _ = first
        buf: List[str] = [f"<{list_tag}>"]
        j = start
        while j < n:
            if not lines[j].strip():
                k = j + 1
                while k < n and not lines[k].strip():
                    k += 1
                nxt = item_info(lines[k]) if k < n else None
                if nxt is not None and nxt[0] >= base_indent and (nxt[0] > base_indent or nxt[1] == list_tag):
                    j = k
                    continue
                break
            info = item_info(lines[j])
            if info is None or info[0] < base_indent:
                break
            if info[0] == base_indent and info[1] != list_tag:
                break
            if info[0] > base_indent:
                sub_html, j = parse_list(j)
                if buf and buf[-1].endswith("</li>"):
                    buf[-1] = buf[-1][:-5] + sub_html + "</li>"
                else:
                    buf.append(sub_html)
                continue
            item_html = format_report_inline(info[2])
            j += 1
            sub_html = ""
            if j < n:
                nxt = item_info(lines[j])
                if nxt is not None and nxt[0] > base_indent:
                    sub_html, j = parse_list(j)
            buf.append(f"<li>{item_html}{sub_html}</li>")
        buf.append(f"</{list_tag}>")
        return "".join(buf), j

    has_h2 = any(re.match(r"^##\s+", ln) for ln in lines)
    fig_count = 0
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            # Headings carry their own top rule; emit <hr> only if not followed by a heading
            k = i + 1
            while k < n and not lines[k].strip():
                k += 1
            if k < n and not re.match(r"^#{2,4}\s+", lines[k]):
                out.append("<hr>")
            i += 1
            continue

        # Field report headings: use h2 + h3 when report uses ##/###, else legacy #### -> h2
        hm = re.match(r"^(#{2,4})\s+(.+)$", line)
        if hm:
            hashes = hm.group(1)
            raw_heading = hm.group(2).strip()
            hid = unique_id(raw_heading)
            heading_html = format_report_inline(raw_heading)
            if has_h2 and len(hashes) >= 3:
                tag = "h3" if len(hashes) == 3 else "h4"
                out.append(f'<{tag} id="{hid}">{heading_html}</{tag}>')
            else:
                out.append(f'<h2 id="{hid}">{heading_html}</h2>')
                clean_label = re.sub(r"[`*_]", "", raw_heading)
                num_m = re.match(r"^(\d+)\.\s+(.+)$", clean_label)
                short = toc_label_map.get(hid) or (num_m.group(2) if num_m else clean_label)
                # Keep sidebar TOC labels concise while putting full heading in title=""
                if hid not in toc_label_map and ":" in short and len(short) > 42:
                    short = short.split(":", 1)[0].strip()
                toc.append(
                    {
                        "id": hid,
                        "num": num_m.group(1) if num_m else "",
                        "label": short,
                        "title": clean_label,
                    }
                )
            i += 1
            continue

        # Image figure ![caption](charts/...)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im:
            fig_count += 1
            cap = im.group(1).strip()
            src = im.group(2).strip()
            dims_attr = ""
            if study_dir is not None:
                img_w, img_h = read_png_dimensions(study_dir / src)
                if img_w and img_h:
                    dims_attr = f' width="{img_w}" height="{img_h}"'
            out.append(
                f'<figure class="report-figure" id="fig-{fig_count}">'
                f'<button type="button" data-zoom="chart" aria-label="Enlarge Figure {fig_count}: {html.escape(cap)}">'
                f'<img src="{html.escape(src, quote=True)}" alt="{html.escape(cap)}"{dims_attr} loading="lazy">'
                f'<span class="zoom-cue">{ICON_ZOOM} Enlarge figure</span>'
                f"</button>"
                f"<figcaption><b>Figure {fig_count}.</b> {format_report_inline(cap)}</figcaption>"
                f"</figure>"
            )
            i += 1
            continue

        # Blockquote / GitHub-style callout (> [!NOTE], > [!TIP], or > *Author's note:...*)
        if stripped.startswith(">"):
            q_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            first_q = q_lines[0].strip() if q_lines else ""
            cm = re.match(r"^\[!(NOTE|TIP|IMPORTANT|WARNING)\]$", first_q, re.I)
            if cm:
                kind = cm.group(1).upper()
                label = "Method note" if kind == "NOTE" else ("Practical tip" if kind == "TIP" else kind.title())
                body_lines = q_lines[1:]
                inner_parts: List[str] = []
                list_buf: List[str] = []
                for bl in body_lines:
                    bs = bl.strip()
                    if not bs:
                        continue
                    if bs.startswith("- "):
                        list_buf.append(f"<li>{format_report_inline(bs[2:].strip())}</li>")
                    else:
                        if list_buf:
                            inner_parts.append(f"<ul>{''.join(list_buf)}</ul>")
                            list_buf = []
                        inner_parts.append(f"<p>{format_report_inline(bs)}</p>")
                if list_buf:
                    inner_parts.append(f"<ul>{''.join(list_buf)}</ul>")
                out.append(
                    f'<aside class="callout"><div class="callout-label">{label}</div>{"".join(inner_parts)}</aside>'
                )
            else:
                out.append(
                    f'<aside class="author-note"><p>{format_report_inline(" ".join(q_lines))}</p></aside>'
                )
            continue

        # Artifact repository tail paragraph ("Every archived artifact is public..." + arrow link)
        if stripped.startswith("Every archived artifact is public"):
            p_lines = [stripped]
            i += 1
            arrow_url = repo_url
            while i < n and lines[i].strip():
                ln = lines[i].strip()
                m_arrow = re.match(r"^→\s*\*\*(https?://[^*]+)\*\*$", ln)
                if m_arrow:
                    arrow_url = m_arrow.group(1).strip()
                else:
                    p_lines.append(ln)
                i += 1
            out.append(
                f'<section class="artifact-box">'
                f'<div class="aside-label">Public Artifacts &amp; Offline Verification</div>'
                f'<p>{format_report_inline(" ".join(p_lines))}</p>'
                f'<div class="links">'
                f'<a href="{html.escape(arrow_url, quote=True)}" target="_blank" rel="noopener">Browse study data &amp; scripts on GitHub</a>'
                f"</div>"
                f"</section>"
            )
            continue

        # Lists
        if re.match(r"^\s*(?:[-*]|\d+\.)\s+", line):
            list_html, i = parse_list(i)
            out.append(list_html)
            continue

        # Regular paragraph
        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s == "---"
                or nxt_s.startswith(("#", ">", "!["))
                or re.match(r"^\s*(?:[-*]|\d+\.)\s+", nxt)
            ):
                break
            p_lines.append(nxt_s)
            i += 1
        out.append(f"<p>{format_report_inline(' '.join(p_lines))}</p>")

    return title, "\n".join(out), toc


def render_site_header(active_nav: str = "research") -> str:
    def nav_link(label: str, href: str, key: str) -> str:
        cur = ' aria-current="page"' if key == active_nav else ""
        return f'<a href="{href}"{cur}>{label}</a>'

    return (
        '<header class="frame top">\n'
        '  <a class="nameplate" href="/"><span>Andrew Seabrook</span></a>\n'
        '  <nav class="main-nav" aria-label="Primary">\n'
        f'    {nav_link("Research", "/research/", "research")}\n'
        f'    {nav_link("Software", "/#software", "software")}\n'
        f'    {nav_link("Writing", "/#writing", "writing")}\n'
        f'    {nav_link("About", "/#about", "about")}\n'
        "  </nav>\n"
        "</header>"
    )


def render_site_footer(top_label: str = "Back to title") -> str:
    return (
        '<footer class="frame">\n'
        '  <a class="foot-brand" href="/">Andrew Seabrook</a>\n'
        "  <div>\n"
        '    <a href="https://github.com/seablab">GitHub</a>\n'
        '    <a href="https://andrewseabrook.substack.com/">Substack</a>\n'
        f'    <a href="#top">{html.escape(top_label)}</a>\n'
        "  </div>\n"
        "</footer>"
    )


def render_toc_links(toc: List[Dict[str, str]]) -> str:
    links: List[str] = []
    for item in toc:
        num = f"<span>{html.escape(item['num'])}</span>" if item["num"] else ""
        links.append(
            f'<a href="#{html.escape(item["id"])}" title="{html.escape(item["title"])}" '
            f'data-sec="{html.escape(item["id"])}">{num}{html.escape(item["label"])}</a>'
        )
    return "".join(links)


def build_bibtex(meta: Dict[str, Any]) -> str:
    return (
        f"@misc{{{meta['bibtex_key']},\n"
        f"  author = {{Seabrook, Andrew}},\n"
        f"  title = {{{meta['bibtex_title']}}},\n"
        f"  year = {{{meta['date'][:4]}}},\n"
        f"  publisher = {{Zenodo}},\n"
        f"  doi = {{{meta['doi']}}},\n"
        f"  url = {{{meta['doi_url']}}},\n"
        f"  note = {{Preprint, version {meta['version']}}}\n"
        f"}}"
    )


def build_plain_citation_html(meta: Dict[str, Any]) -> str:
    year = meta["date"][:4]
    return (
        f"Seabrook, A. ({year}). "
        f"<i>{html.escape(meta['full_title'])}</i> "
        f"(Version {html.escape(meta['version'])}) [Preprint]. Zenodo. "
        f"{html.escape(meta['doi_url'])}"
    )


def build_paper_page(
    paper_dir: Path,
    meta: Dict[str, Any],
    all_papers_by_slug: Dict[str, Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Any]:
    slug = meta["slug"]
    page_dir = out_dir / slug
    page_dir.mkdir(parents=True, exist_ok=True)

    # Copy & verify byte-identical deposited PDF
    src_pdf = paper_dir / meta["pdf_file"]
    dst_pdf = page_dir / meta["pdf_file"]
    if not src_pdf.exists():
        raise FileNotFoundError(f"Missing deposited PDF: {src_pdf}")
    shutil.copy2(src_pdf, dst_pdf)
    actual_md5 = hashlib.md5(dst_pdf.read_bytes()).hexdigest()
    expected_md5 = meta.get("pdf_md5")
    if expected_md5 and actual_md5 != expected_md5:
        raise ValueError(f"PDF checksum mismatch for {src_pdf}: got {actual_md5}, expected {expected_md5}")

    # Copy any figures
    fig_src_dir = paper_dir / "figures"
    if fig_src_dir.is_dir():
        fig_dst_dir = page_dir / "figures"
        fig_dst_dir.mkdir(exist_ok=True)
        for f in fig_src_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, fig_dst_dir / f.name)

    # Write static .bib file so download works even with JavaScript disabled
    bib_text = build_bibtex(meta)
    bib_filename = meta["bib_filename"]
    (page_dir / bib_filename).write_text(bib_text + "\n", encoding="utf-8")

    # Parse manuscript
    md_text = (paper_dir / "WHITEPAPER.md").read_text(encoding="utf-8")
    body_html, toc = parse_paper_markdown(md_text, meta)
    toc_html = render_toc_links(toc)

    canonical_url = f"{PAGES_BASE}/{slug}/"
    pdf_abs_url = f"{PAGES_BASE}/{slug}/{meta['pdf_file']}"
    pub_date_scholar = meta["date"].replace("-", "/")
    plain_cite_html = build_plain_citation_html(meta)
    json_ld = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "ScholarlyArticle",
            "headline": meta["full_title"],
            "author": {"@type": "Person", "name": meta["author"], "url": f"{SITE_ORIGIN}/"},
            "datePublished": meta["date"],
            "version": meta["version"],
            "inLanguage": "en",
            "identifier": meta["doi_url"],
            "sameAs": meta["doi_url"],
            "url": canonical_url,
            "encoding": {
                "@type": "MediaObject",
                "contentUrl": pdf_abs_url,
                "encodingFormat": "application/pdf",
            },
            "publisher": {"@type": "Person", "name": meta["author"], "url": f"{SITE_ORIGIN}/"},
            "description": meta["description"],
        },
        ensure_ascii=False,
    )

    companion_links = []
    for cslug in meta.get("companions", []):
        cmeta = all_papers_by_slug.get(cslug)
        if cmeta:
            companion_links.append(
                f'<a href="/research/{html.escape(cslug)}/">{html.escape(cmeta["title"])}</a>'
            )

    repro_url = meta.get("repro_url", "")
    brief_file = meta.get("brief_file", "BRIEF.md")
    has_brief = (paper_dir / brief_file).is_file()
    brief_url = f"/research/{slug}/brief/" if has_brief else ""
    guide_rel = meta.get("guide_file", "")
    guide_path = (paper_dir / guide_rel).resolve() if guide_rel else None
    has_guide = bool(guide_path and guide_path.is_file())
    guide_url = f"/research/{slug}/guide/" if has_guide else ""

    if has_brief:
        build_brief_page(paper_dir, meta, repro_url, out_dir, has_guide=has_guide)
    if has_guide and guide_path is not None:
        build_guide_page(guide_path, meta, repro_url, out_dir, has_brief=has_brief)

    brief_tool_html = f'\n      <a href="brief/">{ICON_READ} 1-Page Brief</a>' if has_brief else ""
    guide_tool_html = f'\n      <a href="guide/">{ICON_CODE} Build Guide</a>' if has_guide else ""
    repro_tool_html = (
        f'\n      <a href="{html.escape(repro_url, quote=True)}" target="_blank" rel="noopener">{ICON_CODE} Code &amp; Repro</a>'
        if repro_url
        else ""
    )
    aside_brief_html = '\n        <a href="brief/">1-Page Brief</a>' if has_brief else ""
    aside_guide_html = '\n        <a href="guide/">Build Guide</a>' if has_guide else ""
    aside_repro_html = (
        f'\n        <a href="{html.escape(repro_url, quote=True)}" target="_blank" rel="noopener">Code &amp; Repro</a>'
        if repro_url
        else ""
    )

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(meta['title'])} · {html.escape(meta['author'])}</title>
<meta name="description" content="{html.escape(meta['description'])}">
<link rel="canonical" href="{html.escape(canonical_url, quote=True)}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Andrew Seabrook">
<meta property="og:title" content="{html.escape(meta['full_title'])}">
<meta property="og:description" content="{html.escape(meta['description'])}">
<meta property="og:url" content="{html.escape(canonical_url, quote=True)}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="{html.escape(meta['title'])} · {html.escape(meta['author'])}">
<meta name="twitter:description" content="{html.escape(meta['description'])}">
<meta name="citation_title" content="{html.escape(meta['full_title'])}">
<meta name="citation_author" content="Seabrook, Andrew">
<meta name="citation_publication_date" content="{html.escape(pub_date_scholar)}">
<meta name="citation_doi" content="{html.escape(meta['doi'])}">
<meta name="citation_language" content="en">
<meta name="citation_abstract_html_url" content="{html.escape(canonical_url, quote=True)}">
<meta name="citation_pdf_url" content="{html.escape(pdf_abs_url, quote=True)}">
<script type="application/ld+json">{json_ld}</script>
<link rel="stylesheet" href="../assets/seabrook.css">
<link rel="stylesheet" href="../assets/site.css">
{FAVICON_LINK}
</head>
<body id="top">
<a class="skip" href="#fulltext">Skip to content</a>
{render_site_header("research")}
<main class="frame" id="{html.escape(slug)}">
  <header class="paper-title">
    <div class="eyeline"><a href="/research/">Research</a><span class="slash">/</span>Preprint<span class="lightdot">·</span>{html.escape(meta['paper_number'])}</div>
    <h1>{html.escape(meta['title'])}<span class="visuallyhidden">:</span></h1>
    <p class="subtitle">{format_subtitle_html(meta['subtitle'])}</p>
    <div class="meta"><a class="author" href="/#about">{html.escape(meta['author'])}</a><span class="lightdot">·</span><time datetime="{html.escape(meta['date'])}">{html.escape(meta['date_display'])}</time><span class="lightdot">·</span>v{html.escape(meta['version'])}</div>
    <div class="tools">
      <a href="{html.escape(meta['pdf_file'], quote=True)}" download="{html.escape(meta['pdf_file'], quote=True)}">{ICON_DOWNLOAD} Download PDF</a>{brief_tool_html}{guide_tool_html}{repro_tool_html}
      <button type="button" class="citebutton" data-cite>{ICON_CITE} Cite</button>
      <a class="doi" href="{html.escape(meta['doi_url'], quote=True)}">DOI<span>{html.escape(meta['doi'])}</span></a>
    </div>
  </header>
  <div class="readgrid">
    <aside class="contents">
      <h2>Contents</h2>
      <nav aria-label="Contents">{toc_html}</nav>
      <div class="aside-links">
        <a href="#top">Back to title</a>{aside_brief_html}{aside_guide_html}{aside_repro_html}
        <a href="/research/">All research</a>
        <a href="/tornus/">Tornus</a>
      </div>
    </aside>
    <details class="mobile-toc">
      <summary>{ICON_TOC} Contents</summary>
      <nav aria-label="Contents">{toc_html}</nav>
    </details>
    <article id="fulltext" aria-label="{html.escape(meta['title'])}">
{body_html}
      <noscript>
        <div class="nojs-cite-note">
          <strong>Cite this paper:</strong> {plain_cite_html} · <a href="{html.escape(bib_filename, quote=True)}" download="{html.escape(bib_filename, quote=True)}">Download BibTeX (.bib)</a>
        </div>
      </noscript>
    </article>
  </div>
  <div class="companions">
    <div class="companions-grid">
      <div class="companions-col">
        <h2>Companion papers</h2>
        {"".join(companion_links)}
      </div>
      <div class="companions-col">
        <h2>Related software</h2>
        <a href="/tornus/">Tornus</a>
        <p class="companions-sub">Live malleable software built with multi-bank prefix workspaces</p>
      </div>
    </div>
  </div>
</main>
{render_site_footer("Back to title")}
<dialog id="citation" aria-labelledby="citeTitle">
  <div class="modal-title"><h2 id="citeTitle">Cite this paper</h2><button aria-label="Close" type="button" data-close>{ICON_CLOSE}</button></div>
  <div class="formats" role="group" aria-label="Citation format"><button type="button" aria-pressed="true" data-format="plain">Plain text</button><button type="button" data-format="bib" aria-pressed="false">BibTeX</button></div>
  <p id="plain">{plain_cite_html}</p>
  <pre id="bib" hidden>{html.escape(bib_text)}</pre>
  <div class="tools"><button data-copy type="button">{ICON_COPY} <span>Copy citation</span></button><a id="downloadbib" download="{html.escape(bib_filename, quote=True)}" href="{html.escape(bib_filename, quote=True)}">Download .bib</a><span role="status" class="copy-status"></span></div>
</dialog>
<dialog id="zoom" aria-label="Expanded view">
  <div class="modal-title"><h2>Expanded view</h2><button aria-label="Close" type="button" data-close>{ICON_CLOSE}</button></div>
  <div id="expanded"></div>
</dialog>
<script src="../assets/reader.js"></script>
</body>
</html>
"""
    (page_dir / "index.html").write_text(page_html, encoding="utf-8")

    # Build canonical redirect pages for any alternate published slugs
    for alias in meta.get("alias_slugs", []):
        if alias and alias != slug:
            build_redirect_page(out_dir / alias, canonical_url, f"../{slug}/", meta["title"])

    return {
        "kind": "paper",
        "label": meta["paper_number"],
        "date": meta["date"],
        "date_short": meta["date_short"],
        "slug": slug,
        "title": meta["title"],
        "subtitle": meta["subtitle"],
        "url": f"/research/{slug}/",
        "brief_url": brief_url,
        "guide_url": guide_url,
        "repro_url": repro_url,
        "pdf_url": f"/research/{slug}/{meta['pdf_file']}",
        "pdf_file": meta["pdf_file"],
        "doi_url": meta["doi_url"],
        "order": meta.get("order", 99),
    }


def build_brief_page(
    paper_dir: Path,
    meta: Dict[str, Any],
    repro_url: str,
    out_dir: Path,
    *,
    has_guide: bool = False,
) -> None:
    """Render a paper's 1-page forwardable technical brief (BRIEF.md) at /research/<slug>/brief/."""
    slug = meta["slug"]
    brief_path = paper_dir / meta.get("brief_file", "BRIEF.md")
    raw_md = brief_path.read_text(encoding="utf-8")
    # Strip the top Markdown title/meta block up to the first H2 heading
    m_h2 = re.search(r"(?m)^##\s+", raw_md)
    body_md = raw_md[m_h2.start() :] if m_h2 else raw_md
    body_html, toc = parse_paper_markdown(body_md, {})
    toc_html = render_toc_links(toc)

    brief_dir = out_dir / slug / "brief"
    brief_dir.mkdir(parents=True, exist_ok=True)
    canonical_url = f"{PAGES_BASE}/{slug}/brief/"
    guide_tool = f'\n      <a href="../guide/">{ICON_CODE} Build Guide</a>' if has_guide else ""
    repro_tool = (
        f'\n      <a href="{html.escape(repro_url, quote=True)}" target="_blank" rel="noopener">{ICON_CODE} Code &amp; Repro</a>'
        if repro_url
        else ""
    )
    brief_desc = f"One-page technical brief and reproduction guide for {meta['title']} ({meta['paper_number']})."

    brief_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Technical Brief: {html.escape(meta['title'])} · {html.escape(meta['author'])}</title>
<meta name="description" content="{html.escape(brief_desc)}">
<link rel="canonical" href="{html.escape(canonical_url, quote=True)}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Andrew Seabrook">
<meta property="og:title" content="Technical Brief: {html.escape(meta['full_title'])}">
<meta property="og:description" content="{html.escape(brief_desc)}">
<meta property="og:url" content="{html.escape(canonical_url, quote=True)}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="Technical Brief: {html.escape(meta['title'])} · {html.escape(meta['author'])}">
<meta name="twitter:description" content="{html.escape(brief_desc)}">
<link rel="stylesheet" href="../../assets/seabrook.css">
<link rel="stylesheet" href="../../assets/site.css">
{FAVICON_LINK}
</head>
<body id="top">
<a class="skip" href="#fulltext">Skip to content</a>
{render_site_header("research")}
<main class="frame" id="{html.escape(slug)}-brief">
  <header class="paper-title">
    <div class="eyeline"><a href="/research/">Research</a><span class="slash">/</span><a href="../">{html.escape(meta['paper_number'])}</a><span class="slash">/</span>1-Page Technical Brief</div>
    <h1>{html.escape(meta['title'])}<span class="visuallyhidden">:</span></h1>
    <p class="subtitle">{format_subtitle_html(meta['subtitle'])}</p>
    <div class="meta"><a class="author" href="/#about">{html.escape(meta['author'])}</a><span class="lightdot">·</span><time datetime="{html.escape(meta['date'])}">{html.escape(meta['date_display'])}</time><span class="lightdot">·</span>v{html.escape(meta['version'])}</div>
    <div class="tools">
      <a href="../">{ICON_READ} Full paper</a>
      <a href="../{html.escape(meta['pdf_file'], quote=True)}" download="{html.escape(meta['pdf_file'], quote=True)}">{ICON_DOWNLOAD} Download PDF</a>{guide_tool}{repro_tool}
      <a class="doi" href="{html.escape(meta['doi_url'], quote=True)}">DOI<span>{html.escape(meta['doi'])}</span></a>
    </div>
  </header>
  <div class="readgrid">
    <aside class="contents">
      <h2>Contents</h2>
      <nav aria-label="Contents">{toc_html}</nav>
      <div class="aside-links">
        <a href="../">Read full paper</a>
        <a href="/research/">All research</a>
        <a href="/tornus/">Tornus</a>
      </div>
    </aside>
    <details class="mobile-toc">
      <summary>{ICON_TOC} Contents</summary>
      <nav aria-label="Contents">{toc_html}</nav>
    </details>
    <article id="fulltext" aria-label="Technical Brief: {html.escape(meta['title'])}">
{body_html}
    </article>
  </div>
</main>
{render_site_footer("Back to title")}
<dialog id="zoom" aria-label="Expanded view">
  <div class="modal-title"><h2>Expanded view</h2><button aria-label="Close" type="button" data-close>{ICON_CLOSE}</button></div>
  <div id="expanded"></div>
</dialog>
<script src="../../assets/reader.js"></script>
</body>
</html>
"""
    (brief_dir / "index.html").write_text(brief_html, encoding="utf-8")


def build_guide_page(
    guide_path: Path,
    meta: Dict[str, Any],
    repro_url: str,
    out_dir: Path,
    *,
    has_brief: bool = False,
) -> None:
    """Render an engineering & coding-agent implementation guide at /research/<slug>/guide/."""
    slug = meta["slug"]
    raw_md = guide_path.read_text(encoding="utf-8")
    # Preserve introductory prose right after the top metadata block before ## 1.
    m_intro = re.search(r"(?m)^This document is ", raw_md)
    m_h2 = re.search(r"(?m)^##\s+", raw_md)
    if m_intro and m_h2 and m_intro.start() < m_h2.start():
        body_md = raw_md[m_intro.start() :]
    elif m_h2:
        body_md = raw_md[m_h2.start() :]
    else:
        body_md = raw_md
    body_html, toc = parse_paper_markdown(body_md, {})
    toc_html = render_toc_links(toc)

    guide_dir = out_dir / slug / "guide"
    guide_dir.mkdir(parents=True, exist_ok=True)
    canonical_url = f"{PAGES_BASE}/{slug}/guide/"
    guide_repo_url = meta.get("guide_repo_url", repro_url)
    brief_tool = f'\n      <a href="../brief/">{ICON_READ} 1-Page Brief</a>' if has_brief else ""
    starter_tool = (
        f'\n      <a href="{html.escape(guide_repo_url, quote=True)}" target="_blank" rel="noopener">{ICON_CODE} Starter Code &amp; Agent Spec</a>'
        if guide_repo_url
        else ""
    )
    guide_desc = (
        f"Practical engineering and coding-agent implementation guide for {meta['title']}: "
        "sizing, bank layouts, five-stage cascade, handoff schemas, concurrency guards, and acceptance tests."
    )

    guide_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Engineering Guide: {html.escape(meta['title'])} · {html.escape(meta['author'])}</title>
<meta name="description" content="{html.escape(guide_desc)}">
<link rel="canonical" href="{html.escape(canonical_url, quote=True)}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Andrew Seabrook">
<meta property="og:title" content="Engineering &amp; Integration Guide: {html.escape(meta['title'])}">
<meta property="og:description" content="{html.escape(guide_desc)}">
<meta property="og:url" content="{html.escape(canonical_url, quote=True)}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="Engineering Guide: {html.escape(meta['title'])} · {html.escape(meta['author'])}">
<meta name="twitter:description" content="{html.escape(guide_desc)}">
<link rel="stylesheet" href="../../assets/seabrook.css">
<link rel="stylesheet" href="../../assets/site.css">
{FAVICON_LINK}
</head>
<body id="top">
<a class="skip" href="#fulltext">Skip to content</a>
{render_site_header("research")}
<main class="frame" id="{html.escape(slug)}-guide">
  <header class="paper-title">
    <div class="eyeline"><a href="/research/">Research</a><span class="slash">/</span><a href="../">{html.escape(meta['paper_number'])}</a><span class="slash">/</span>Engineering &amp; Agent Integration Guide</div>
    <h1>Implementing {html.escape(meta['title'])}</h1>
    <p class="subtitle">Practical architecture guide, handoff schemas, starter code, and failing controls for applications and coding agents</p>
    <div class="meta"><a class="author" href="/#about">{html.escape(meta['author'])}</a><span class="lightdot">·</span><span>Python 3.11+ stdlib reference</span></div>
    <div class="tools">
      <a href="../">{ICON_READ} Full paper</a>{brief_tool}{starter_tool}
      <a class="doi" href="{html.escape(meta['doi_url'], quote=True)}">DOI<span>{html.escape(meta['doi'])}</span></a>
    </div>
  </header>
  <div class="readgrid">
    <aside class="contents">
      <h2>Contents</h2>
      <nav aria-label="Contents">{toc_html}</nav>
      <div class="aside-links">
        <a href="#top">Back to title</a>
        <a href="../">Read full paper</a>
        <a href="../brief/">1-Page Brief</a>
        <a href="{html.escape(guide_repo_url, quote=True)}" target="_blank" rel="noopener">Starter Code &amp; Agent Spec</a>
        <a href="/research/">All research</a>
      </div>
    </aside>
    <details class="mobile-toc">
      <summary>{ICON_TOC} Contents</summary>
      <nav aria-label="Contents">{toc_html}</nav>
    </details>
    <article id="fulltext" aria-label="Engineering Guide: {html.escape(meta['title'])}">
{body_html}
    </article>
  </div>
</main>
{render_site_footer("Back to title")}
<dialog id="zoom" aria-label="Expanded view">
  <div class="modal-title"><h2>Expanded view</h2><button aria-label="Close" type="button" data-close>{ICON_CLOSE}</button></div>
  <div id="expanded"></div>
</dialog>
<script src="../../assets/reader.js"></script>
</body>
</html>
"""
    (guide_dir / "index.html").write_text(guide_html, encoding="utf-8")


def build_redirect_page(alias_dir: Path, canonical_abs: str, rel_target: str, title: str) -> None:
    alias_dir.mkdir(parents=True, exist_ok=True)
    redirect_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · Andrew Seabrook</title>
<meta name="robots" content="noindex,follow">
<link rel="canonical" href="{html.escape(canonical_abs, quote=True)}">
<meta http-equiv="refresh" content="0; url={html.escape(rel_target, quote=True)}">
<link rel="stylesheet" href="../assets/seabrook.css">
<script>location.replace({json.dumps(rel_target)});</script>
</head>
<body>
<main class="frame" style="padding:4rem 0">
  <p>This paper lives at <a href="{html.escape(rel_target, quote=True)}">{html.escape(canonical_abs)}</a>.</p>
</main>
</body>
</html>
"""
    (alias_dir / "index.html").write_text(redirect_html, encoding="utf-8")


def build_field_report_page(study_dir: Path, out_dir: Path) -> Optional[Dict[str, Any]]:
    report_md = study_dir / "FIELD_REPORT.md"
    if not report_md.exists():
        return None

    meta_path = study_dir / "page_meta.json"
    meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    slug = strip_date_prefix(study_dir.name)
    page_dir = out_dir / slug
    charts_out = page_dir / "charts"
    charts_out.mkdir(parents=True, exist_ok=True)

    charts_src = study_dir / "charts"
    cover_rel = ""
    if charts_src.exists():
        for p in sorted(charts_src.glob("*.png")):
            if p.name == "cover.png":
                shutil.copy2(p, page_dir / "cover.png")
                cover_rel = "cover.png"
            else:
                shutil.copy2(p, charts_out / p.name)

    repo_url = meta.get("repo_url", f"{REPO_BLOB_BASE}/{study_dir.name}")
    full_title, body_html, toc = parse_report_markdown(
        report_md.read_text(encoding="utf-8"),
        repo_url=repo_url,
        study_dir=study_dir,
        toc_labels=meta.get("toc_labels"),
    )
    short_title, subtitle = split_title_subtitle(full_title)
    toc_html = render_toc_links(toc)

    kicker = meta.get("kicker", "December 2026")
    summary = meta.get("summary", full_title)
    byline_note = meta.get("byline_note", "Archived receipts & offline scorer on GitHub")
    source_url = meta.get("source_url", repo_url)
    source_label = meta.get("source_label", "Data & code on GitHub")
    source_icon = ICON_READ if "source_url" in meta else ICON_CODE
    link_label = meta.get("link_label", "Data")
    date_match = re.match(r"^(\d{4})-(\d{2})", study_dir.name)
    iso_date = meta.get("date") or (f"{date_match.group(1)}-{date_match.group(2)}" if date_match else "2026-12")
    month_names = {
        "01": "Jan", "02": "Feb", "03": "Mar", "04": "Apr",
        "05": "May", "06": "Jun", "07": "Jul", "08": "Aug",
        "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dec",
    }
    date_short = meta.get("date_short") or (
        f"{month_names.get(date_match.group(2), date_match.group(2))} {date_match.group(1)}"
        if date_match
        else "Dec 2026"
    )

    canonical_url = f"{PAGES_BASE}/{slug}/"
    og_image_meta = ""
    if cover_rel:
        og_img = f"{PAGES_BASE}/{slug}/{cover_rel}"
        og_image_meta = (
            f'\n<meta property="og:image" content="{html.escape(og_img, quote=True)}">'
            f'\n<meta name="twitter:card" content="summary_large_image">'
            f'\n<meta name="twitter:image" content="{html.escape(og_img, quote=True)}">'
        )
    else:
        og_image_meta = '\n<meta name="twitter:card" content="summary">'

    subtitle_html = f'\n    <p class="subtitle">{html.escape(subtitle)}</p>' if subtitle else ""

    page_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(short_title)} · Andrew Seabrook</title>
<meta name="description" content="{html.escape(summary)}">
<link rel="canonical" href="{html.escape(canonical_url, quote=True)}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Andrew Seabrook">
<meta property="og:title" content="{html.escape(full_title)}">
<meta property="og:description" content="{html.escape(summary)}">
<meta property="og:url" content="{html.escape(canonical_url, quote=True)}">{og_image_meta}
<meta name="twitter:title" content="{html.escape(full_title)}">
<meta name="twitter:description" content="{html.escape(summary)}">
<link rel="stylesheet" href="../assets/seabrook.css">
<link rel="stylesheet" href="../assets/site.css">
{FAVICON_LINK}
</head>
<body id="top">
<a class="skip" href="#fulltext">Skip to content</a>
{render_site_header("research")}
<main class="frame" id="{html.escape(slug)}">
  <header class="paper-title">
    <div class="eyeline"><a href="/research/">Research</a><span class="slash">/</span>Field report</div>
    <h1>{html.escape(short_title)}{'<span class="visuallyhidden">:</span>' if subtitle else ''}</h1>{subtitle_html}
    <div class="meta meta-long"><a class="author" href="/#about">Andrew Seabrook</a><span class="lightdot">·</span><span>{html.escape(kicker)}</span></div>
    <div class="tools">
      <a href="{html.escape(source_url, quote=True)}" target="_blank" rel="noopener">{source_icon} {html.escape(source_label)}</a>
      <span class="tools-note">{html.escape(byline_note)}</span>
    </div>
  </header>
  <div class="readgrid">
    <aside class="contents">
      <h2>Contents</h2>
      <nav aria-label="Contents">{toc_html}</nav>
      <div class="aside-links">
        <a href="#top">Back to title</a>
        <a href="/research/">All research</a>
        <a href="/tornus/">Tornus</a>
      </div>
    </aside>
    <details class="mobile-toc">
      <summary>{ICON_TOC} Contents</summary>
      <nav aria-label="Contents">{toc_html}</nav>
    </details>
    <article id="fulltext" aria-label="{html.escape(full_title)}">
{body_html}
    </article>
  </div>
</main>
{render_site_footer("Back to title")}
<dialog id="zoom" aria-label="Expanded view">
  <div class="modal-title"><h2>Expanded view</h2><button aria-label="Close" type="button" data-close>{ICON_CLOSE}</button></div>
  <div id="expanded"></div>
</dialog>
<script src="../assets/reader.js"></script>
</body>
</html>
"""
    (page_dir / "index.html").write_text(page_html, encoding="utf-8")

    return {
        "kind": "report",
        "label": "Field report",
        "date": iso_date,
        "date_short": date_short,
        "slug": slug,
        "title": short_title,
        "subtitle": subtitle or summary,
        "url": f"/research/{slug}/",
        "repo_url": source_url,
        "link_label": link_label,
        "study_dir_name": study_dir.name,
    }


def render_bibliography_entries(entries: List[Dict[str, Any]], indent: str = "      ") -> str:
    blocks: List[str] = []
    for e in entries:
        if e["kind"] == "paper":
            extra_links = []
            if e.get("brief_url"):
                extra_links.append(
                    f'{indent}  <a href="{html.escape(e["brief_url"], quote=True)}" '
                    f'aria-label="One-page brief for {html.escape(e["title"])}">Brief</a>'
                )
            if e.get("guide_url"):
                extra_links.append(
                    f'{indent}  <a href="{html.escape(e["guide_url"], quote=True)}" '
                    f'aria-label="Engineering build guide for {html.escape(e["title"])}">Guide</a>'
                )
            if e.get("repro_url"):
                extra_links.append(
                    f'{indent}  <a href="{html.escape(e["repro_url"], quote=True)}" '
                    f'aria-label="Reproduction code and data for {html.escape(e["title"])}">Repro</a>'
                )
            extra_block = ("\n" + "\n".join(extra_links)) if extra_links else ""
            links_html = (
                f'{indent}  <a href="{html.escape(e["url"], quote=True)}">{ICON_READ} Read</a>{extra_block}\n'
                f'{indent}  <a href="{html.escape(e["pdf_url"], quote=True)}" '
                f'download="{html.escape(e["pdf_file"], quote=True)}" '
                f'aria-label="Download PDF of {html.escape(e["title"])}">{ICON_PDF} PDF</a>\n'
                f'{indent}  <a href="{html.escape(e["doi_url"], quote=True)}" '
                f'aria-label="DOI for {html.escape(e["title"])}">DOI</a>'
            )
        else:
            links_html = (
                f'{indent}  <a href="{html.escape(e["url"], quote=True)}">{ICON_READ} Read</a>\n'
                f'{indent}  <a href="{html.escape(e["repo_url"], quote=True)}">{html.escape(e.get("link_label", "Data"))}</a>'
            )
        blocks.append(
            f'{indent}<article class="entry" data-kind="{e["kind"]}">\n'
            f'{indent}  <div class="biblio-label"><span>{html.escape(e["label"])}</span>'
            f'<time datetime="{html.escape(e["date"])}">{html.escape(e["date_short"])}</time></div>\n'
            f'{indent}  <div class="entry-info">\n'
            f'{indent}    <h3><a href="{html.escape(e["url"], quote=True)}">{html.escape(e["title"])}</a></h3>\n'
            f'{indent}    <p>{html.escape(e["subtitle"])}</p>\n'
            f'{indent}  </div>\n'
            f'{indent}  <div class="entry-links">\n'
            f"{links_html}\n"
            f"{indent}  </div>\n"
            f"{indent}</article>"
        )
    return "\n".join(blocks)


def build_index_page(entries: List[Dict[str, Any]], out_dir: Path) -> None:
    entries_html = render_bibliography_entries(entries, indent="      ")
    index_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research · Andrew Seabrook</title>
<meta name="description" content="Preprints and field reports by Andrew Seabrook on inference workspaces, multi-agent systems, decision models, and long-context evaluation.">
<link rel="canonical" href="{PAGES_BASE}/">
<meta property="og:type" content="website">
<meta property="og:site_name" content="Andrew Seabrook">
<meta property="og:title" content="Research · Andrew Seabrook">
<meta property="og:description" content="Preprints and field reports by Andrew Seabrook on inference workspaces, multi-agent systems, decision models, and long-context evaluation.">
<meta property="og:url" content="{PAGES_BASE}/">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="Research · Andrew Seabrook">
<meta name="twitter:description" content="Preprints and field reports by Andrew Seabrook on inference workspaces, multi-agent systems, decision models, and long-context evaluation.">
<link rel="stylesheet" href="assets/seabrook.css">
<link rel="stylesheet" href="assets/site.css">
{FAVICON_LINK}
</head>
<body id="top">
<a class="skip" href="#bibliography">Skip to content</a>
{render_site_header("research")}
<main class="frame index-body" id="front">
  <header class="index-head">
    <div class="eyeline"><a href="/">Andrew Seabrook</a><span class="slash">/</span>Bibliography</div>
    <h1>Research</h1>
    <p>Preprints and field reports on inference workspaces, multi-agent systems, and how language models find, retain, and use information.</p>
  </header>
  <section id="bibliography">
    <div class="shelf">
      <h2>Publications</h2>
      <div class="filters" role="group" aria-label="Show research by type">
        <button type="button" data-show="all" aria-pressed="true">All</button>
        <button type="button" data-show="paper" aria-pressed="false">Papers</button>
        <button type="button" data-show="report" aria-pressed="false">Field reports</button>
      </div>
    </div>
    <div class="bibliography">
{entries_html}
    </div>
  </section>
</main>
{render_site_footer("Back to top")}
<script src="assets/reader.js"></script>
</body>
</html>
"""
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")


def render_sitemap_xml(urls: List[Tuple[str, Optional[str]]]) -> str:
    rows = []
    for loc, lastmod in urls:
        lm = f"<lastmod>{html.escape(lastmod)}</lastmod>" if lastmod else ""
        rows.append(f"  <url><loc>{html.escape(loc)}</loc>{lm}</url>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(rows)
        + "\n</urlset>\n"
    )


def build_research_sitemap(entries: List[Dict[str, Any]], out_dir: Path) -> None:
    urls: List[Tuple[str, Optional[str]]] = [(f"{PAGES_BASE}/", None)]
    for e in entries:
        lm = e["date"] if re.match(r"^\d{4}-\d{2}-\d{2}$", e.get("date", "")) else None
        urls.append((f"{SITE_ORIGIN}{e['url']}", lm))
        if e["kind"] == "paper":
            if e.get("brief_url"):
                urls.append((f"{SITE_ORIGIN}{e['brief_url']}", lm))
            if e.get("guide_url"):
                urls.append((f"{SITE_ORIGIN}{e['guide_url']}", lm))
            urls.append((f"{SITE_ORIGIN}{e['pdf_url']}", lm))
    (out_dir / "sitemap.xml").write_text(render_sitemap_xml(urls), encoding="utf-8")


def sync_hub_homepage(hub_index: Path, entries: List[Dict[str, Any]]) -> None:
    """Update the delimited research entries block and sitemap.xml in seablab-hub."""
    content = hub_index.read_text(encoding="utf-8")
    begin_marker = "<!-- BEGIN:RESEARCH_ENTRIES -->"
    end_marker = "<!-- END:RESEARCH_ENTRIES -->"
    if begin_marker not in content or end_marker not in content:
        raise ValueError(f"Sync markers not found in {hub_index}")
    pre, rest = content.split(begin_marker, 1)
    _, post = rest.split(end_marker, 1)
    new_entries = render_bibliography_entries(entries, indent="      ")
    updated = f"{pre}{begin_marker}\n{new_entries}\n{end_marker}{post}"
    hub_index.write_text(updated, encoding="utf-8")

    # Also write the root sitemap.xml covering /, /research/ (all canonical papers + PDFs + reports), and /tornus/
    urls: List[Tuple[str, Optional[str]]] = [
        (f"{SITE_ORIGIN}/", None),
        (f"{PAGES_BASE}/", None),
    ]
    for e in entries:
        lm = e["date"] if re.match(r"^\d{4}-\d{2}-\d{2}$", e.get("date", "")) else None
        urls.append((f"{SITE_ORIGIN}{e['url']}", lm))
        if e["kind"] == "paper":
            if e.get("brief_url"):
                urls.append((f"{SITE_ORIGIN}{e['brief_url']}", lm))
            if e.get("guide_url"):
                urls.append((f"{SITE_ORIGIN}{e['guide_url']}", lm))
            urls.append((f"{SITE_ORIGIN}{e['pdf_url']}", lm))
    urls.append((f"{SITE_ORIGIN}/tornus/", None))
    (hub_index.parent / "sitemap.xml").write_text(render_sitemap_xml(urls), encoding="utf-8")


def copy_site_assets(out_dir: Path) -> None:
    dst_assets = out_dir / "assets"
    if dst_assets.exists():
        shutil.rmtree(dst_assets)
    shutil.copytree(SITE_ASSETS_DIR, dst_assets)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Seabrook Lab Research GitHub Pages site")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs", help="Output directory (e.g. _site or docs)")
    parser.add_argument(
        "--sync-hub",
        type=Path,
        default=None,
        help="Optional path to seablab-hub/index.html to synchronize the homepage research list",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 1. Ship self-hosted styles, fonts, license, and reader script
    copy_site_assets(out_dir)

    # 2. Discover & build published papers (chronological newest-first; same-date in reading order)
    paper_records: List[Tuple[Path, Dict[str, Any]]] = []
    if PAPERS_DIR.is_dir():
        for pdir in sorted(PAPERS_DIR.iterdir()):
            meta_file = pdir / "paper_meta.json"
            wp_file = pdir / "WHITEPAPER.md"
            if pdir.is_dir() and meta_file.exists() and wp_file.exists():
                pmeta = json.loads(meta_file.read_text(encoding="utf-8"))
                paper_records.append((pdir, pmeta))

    paper_records.sort(key=lambda item: (-int(item[1]["date"].replace("-", "")), item[1].get("order", 99)))
    all_papers_by_slug = {m["slug"]: m for _, m in paper_records}

    paper_entries: List[Dict[str, Any]] = []
    for pdir, pmeta in paper_records:
        entry = build_paper_page(pdir, pmeta, all_papers_by_slug, out_dir)
        paper_entries.append(entry)
        print(f"Built paper:  {out_dir / entry['slug'] / 'index.html'} (PDF verified)")

    # 3. Discover & build all studies/*/FIELD_REPORT.md field reports (no special exclusions)
    report_entries: List[Dict[str, Any]] = []
    if STUDIES_DIR.is_dir():
        for study_dir in sorted(STUDIES_DIR.iterdir(), reverse=True):
            if not study_dir.is_dir():
                continue
            entry = build_field_report_page(study_dir, out_dir)
            if entry is not None:
                report_entries.append(entry)
                print(f"Built report: {out_dir / entry['slug'] / 'index.html'}")

    # Sort field reports newest-first by explicit ISO date (with folder name tie-breaker)
    report_entries.sort(key=lambda e: (e.get("date", ""), e.get("study_dir_name", "")), reverse=True)

    # 4. Chronological bibliography: 18 Dec 2026 papers in reading order, then field reports
    all_entries = paper_entries + report_entries
    build_index_page(all_entries, out_dir)
    build_research_sitemap(all_entries, out_dir)
    print(f"Built index:  {out_dir / 'index.html'} ({len(paper_entries)} papers, {len(report_entries)} field reports)")

    if args.sync_hub is not None:
        sync_hub_homepage(args.sync_hub.resolve(), all_entries)
        print(f"Synced hub:   {args.sync_hub.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
