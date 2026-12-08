"""Build the static GitHub Pages site for `seablab/research`.

Zero third-party dependencies (Python 3.11+ standard library only).
Auto-discovers every study directory under `studies/` that contains a
`FIELD_REPORT.md`. Studies without a `FIELD_REPORT.md` stay unpublished on the
web index until their report is added.

Runs cleanly both locally (`python3 tools/build_pages.py --out-dir docs`)
and inside GitHub Actions (`python3 tools/build_pages.py --out-dir _site`).

For each `studies/YYYY-MM-<slug>/FIELD_REPORT.md`, generates:
  - <out>/<slug>/index.html        (Full report rendered from FIELD_REPORT.md)
  - <out>/<slug>/charts/*.png      (All PNG charts from study's charts/ dir)
  - <out>/<slug>/cover.png         (Optional social preview from charts/cover.png)
And builds:
  - <out>/.nojekyll
  - <out>/index.html               (Research index listing all published reports)
"""
import argparse
import calendar
import html
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STUDIES_DIR = REPO / "studies"

PAGES_BASE = "https://lab.seabrook.co/research"
HUB_URL = "https://lab.seabrook.co/"
REPO_TREE_BASE = "https://github.com/seablab/research/tree/main/studies"
SUBSTACK_URL = "https://andrewseabrook.substack.com"

CODE_IDENT_RE = re.compile(
    r'^(?:/v1/[\w/.-]+|subq-[\w.-]+|pplx-[\w:.-]+|perplexity/[\w:.-]+|typesafe/[\w.-]+|'
    r'microsoft/[\w.-]+|openai/[\w.-]+|jev-[\w.-]+|microsoft-decision-[\w.-]+|'
    r'gpt-6-[\w.-]+|claude-[\w.-]+|qwen[\w.-]+|v1\.[23](?::free)?|'
    r'response_format:\s*json_schema|json_schema|strict:\s*True|logprobs|probabilities\[choice\]|'
    r'reasoning(?::\s*low)?|max_tokens\s*=\s*\d+|choice|prob_true|verdict|noul|remove_notice|add_notice|'
    r'abstention_swap|evidence_swap|packet_count_bucket|packet_internal_extremum|perm_idx=0|'
    r'python/peps|11c90dd|batch_240k\.txt|build_tasks\.py|score\.py|render_social_charts\.py|replay\.py|'
    r'--mode\s+\w+|Packet-Review-Track|Packet-Intake-Date|Created:|Status:|d16k_0|d352k_[01]|fresh_\d+|'
    r'systemone|\{"verdict".*|\{"choice".*|false|unanswerable|true)$'
)


@dataclass
class StudyPage:
    folder: Path
    slug: str
    title: str
    date_label: str
    kicker: str
    byline_note: str
    summary: str
    repo_url: str
    page_url: str
    has_cover: bool
    body_html: str


def fmt_inline(text: str) -> str:
    tokens: list[str] = []

    def stash(h: str) -> str:
        idx = len(tokens)
        tokens.append(h)
        return f"\x00T{idx}\x00"

    def repl_link(m):
        lbl, url = m.group(1), m.group(2).strip()
        return stash(f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">{fmt_inline(lbl)}</a>')
    text = re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)', repl_link, text)

    def repl_code(m):
        inner = m.group(1)
        esc = html.escape(inner)
        if CODE_IDENT_RE.match(inner.strip()):
            return stash(f"<code>{esc}</code>")
        return stash(f'<span class="num">{esc}</span>')
    text = re.sub(r'`([^`]+)`', repl_code, text)

    def repl_url(m):
        u = m.group(0)
        return stash(f'<a href="{html.escape(u, quote=True)}" target="_blank" rel="noopener">{html.escape(u)}</a>')
    text = re.sub(r'https?://[^\s<>]+', repl_url, text)

    text = html.escape(text)
    text = re.sub(r'\*\*\*([^*]+)\*\*\*', r'<strong><em>\1</em></strong>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', text)

    def restore(m):
        return tokens[int(m.group(1))]
    return re.sub(r'\x00T(\d+)\x00', restore, text)


def _strip_md(text: str) -> str:
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'[*_`]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def _parse_ul(lines: list[str], i: int, indent: int) -> tuple[str, int]:
    cls = "prose-list" if indent == 0 else ("sub-list" if indent == 2 else "sub-list-2")
    items: list[str] = []
    prefix = " " * indent + "- "
    while i < len(lines):
        raw = lines[i]
        if not raw.startswith(prefix):
            break
        if raw[indent:indent+2] != "- ":
            break
        content = fmt_inline(raw[indent+2:].strip())
        i += 1
        if i < len(lines) and lines[i].startswith(" " * (indent + 2) + "- "):
            sub_html, i = _parse_ul(lines, i, indent + 2)
            content += "\n" + sub_html
        items.append(f"<li>{content}</li>")
    return f'<ul class="{cls}">\n' + "\n".join(items) + "\n</ul>", i


def parse_field_report(md: str, repo_url: str) -> tuple[str, str, str]:
    lines = md.splitlines()
    title = ""
    first_para = ""
    out: list[str] = []
    i = 0

    while i < len(lines):
        raw = lines[i]
        s = raw.strip()

        if not s:
            i += 1
            continue

        if s.startswith("# ") and not title:
            title = s[2:].strip()
            i += 1
            continue

        if s == "---":
            out.append('<hr class="section-rule">')
            i += 1
            continue

        if re.match(r'^#{2,4}\s+', s):
            heading = re.sub(r'^#{2,4}\s+', '', s)
            out.append(f"<h2>{fmt_inline(heading)}</h2>")
            i += 1
            continue

        m_img = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', s)
        if m_img:
            alt = m_img.group(1)
            rel_path = m_img.group(2)
            out.append(
                f'<figure class="chart-figure">'
                f'<div class="chart-frame">'
                f'<a href="{html.escape(rel_path, quote=True)}" target="_blank" rel="noopener" title="Click to open full-resolution chart">'
                f'<img src="{html.escape(rel_path, quote=True)}" alt="{html.escape(alt, quote=True)}" loading="lazy">'
                f'</a></div>'
                f'<figcaption>{html.escape(alt)} <span class="zoom-hint">(click chart to enlarge)</span></figcaption>'
                f'</figure>'
            )
            i += 1
            continue

        if s.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(re.sub(r'^>\s?', '', lines[i].strip()))
                i += 1
            first = q_lines[0].strip() if q_lines else ""
            if first in ("[!NOTE]", "[!TIP]"):
                kind = "note" if first == "[!NOTE]" else "tip"
                badge = "Metric Guide" if kind == "note" else "Methodological Catch"
                body_lines = q_lines[1:]
                inner_parts = []
                li_buf = []
                for bl in body_lines:
                    bs = bl.strip()
                    if not bs:
                        continue
                    if bs.startswith("- "):
                        li_buf.append(f"<li>{fmt_inline(bs[2:].strip())}</li>")
                    else:
                        if li_buf:
                            inner_parts.append("<ul>" + "".join(li_buf) + "</ul>")
                            li_buf = []
                        inner_parts.append(f"<p>{fmt_inline(bs)}</p>")
                if li_buf:
                    inner_parts.append("<ul>" + "".join(li_buf) + "</ul>")
                out.append(
                    f'<aside class="callout callout-{kind}">'
                    f'<div class="callout-badge">{badge}</div>'
                    f'{"".join(inner_parts)}</aside>'
                )
            else:
                q_text = " ".join(l for l in q_lines if l.strip())
                out.append(f'<blockquote class="author-note"><p>{fmt_inline(q_text)}</p></blockquote>')
            continue

        if s.startswith("Every archived artifact is public"):
            p_lines = [s]
            i += 1
            while i < len(lines) and lines[i].strip():
                p_lines.append(lines[i].strip())
                i += 1
            desc = p_lines[0]
            short_repo = repo_url.replace("https://", "")
            out.append(
                f'<section class="repo-card">'
                f'<div class="repo-card-eyebrow">Open Data &amp; Reproducibility</div>'
                f'<p>{fmt_inline(desc)}</p>'
                f'<div class="repo-card-link">'
                f'<a href="{html.escape(repo_url, quote=True)}" target="_blank" rel="noopener">{html.escape(short_repo)} &rarr;</a>'
                f'</div></section>'
            )
            continue

        if re.match(r'^-\s+', raw):
            html_list, i = _parse_ul(lines, i, 0)
            out.append(html_list)
            continue

        if re.match(r'^\d+\.\s+', s):
            items = []
            while i < len(lines) and re.match(r'^\d+\.\s+', lines[i].strip()):
                items.append(f"<li>{fmt_inline(re.sub(r'^\d+\.\s+', '', lines[i].strip()))}</li>")
                i += 1
            out.append('<ol class="prose-list">\n' + "\n".join(items) + "\n</ol>")
            continue

        p_lines = []
        while i < len(lines):
            cur = lines[i]
            cs = cur.strip()
            if not cs or cs == "---" or cs.startswith(("#", ">", "![")) or re.match(r'^-\s+', cur) or re.match(r'^\d+\.\s+', cs):
                break
            p_lines.append(cs)
            i += 1
        joined = " ".join(p_lines)
        if not first_para:
            plain = _strip_md(joined)
            first_para = plain if len(plain) <= 240 else plain[:237].rsplit(" ", 1)[0] + "..."
        out.append(f"<p>{fmt_inline(joined)}</p>")

    return title, first_para, "\n".join(out)


def parse_date_and_slug(folder_name: str) -> tuple[str, str]:
    m = re.match(r'^(\d{4})-(\d{2})-(.+)$', folder_name)
    if not m:
        return "", folder_name
    year, month_num, slug = int(m.group(1)), int(m.group(2)), m.group(3)
    month_name = calendar.month_name[month_num] if 1 <= month_num <= 12 else ""
    date_label = f"{month_name} {year}".strip()
    return date_label, slug


def discover_studies() -> list[StudyPage]:
    studies: list[StudyPage] = []
    if not STUDIES_DIR.exists():
        return studies

    # Newest folder prefix first (YYYY-MM-*)
    for folder in sorted(STUDIES_DIR.iterdir(), key=lambda p: p.name, reverse=True):
        if not folder.is_dir():
            continue
        report_md = folder / "FIELD_REPORT.md"
        if not report_md.exists():
            continue

        date_label, default_slug = parse_date_and_slug(folder.name)
        meta: dict = {}
        meta_file = folder / "page_meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))

        slug = meta.get("slug") or default_slug
        repo_url = f"{REPO_TREE_BASE}/{folder.name}"
        page_url = f"{PAGES_BASE}/{slug}/"
        md = report_md.read_text(encoding="utf-8")
        title, first_para, body_html = parse_field_report(md, repo_url)
        assert title, f"Failed to parse H1 title from {report_md}"

        kicker = meta.get("kicker") or date_label or "Report"
        byline_note = meta.get("byline_note") or "Archived data & offline scorer on GitHub"
        summary = meta.get("summary") or first_para
        has_cover = (folder / "charts" / "cover.png").exists()

        studies.append(
            StudyPage(
                folder=folder,
                slug=slug,
                title=title,
                date_label=date_label,
                kicker=kicker,
                byline_note=byline_note,
                summary=summary,
                repo_url=repo_url,
                page_url=page_url,
                has_cover=has_cover,
                body_html=body_html,
            )
        )
    return studies


def render_field_report_page(study: StudyPage) -> str:
    og_img_tags = ""
    if study.has_cover:
        og_img_tags = (
            f'\n<meta property="og:image" content="{study.page_url}cover.png">'
            f'\n<meta name="twitter:card" content="summary_large_image">'
            f'\n<meta name="twitter:image" content="{study.page_url}cover.png">'
        )
    else:
        og_img_tags = '\n<meta name="twitter:card" content="summary">'

    report_kicker = f"Report &middot; {html.escape(study.date_label)}" if study.date_label else "Report"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(study.title)} — Andrew Seabrook</title>
<meta name="description" content="{html.escape(study.summary)}">
<meta property="og:type" content="article">
<meta property="og:title" content="{html.escape(study.title)}">
<meta property="og:description" content="{html.escape(study.summary)}">
<meta property="og:url" content="{study.page_url}">{og_img_tags}
<meta name="twitter:title" content="{html.escape(study.title)}">
<meta name="twitter:description" content="{html.escape(study.summary)}">
<style>
  :root {{
    --bg: #fafaf9;
    --surface: #ffffff;
    --ink: #14171f;
    --ink-soft: #374151;
    --muted: #64748b;
    --border: #e5e7eb;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --tip-bg: #f0fdf4;
    --tip-border: #15803d;
    --code-bg: #f1f5f9;
  }}
  * {{ box-sizing: border-box; }}
  html {{ background: var(--bg); color: var(--ink); -webkit-font-smoothing: antialiased; }}
  body {{
    margin: 0;
    font-family: "Iowan Old Style", "Charter", "Palatino Linotype", Georgia, serif;
    font-size: 18px;
    line-height: 1.72;
    color: var(--ink);
    background: var(--bg);
  }}
  .num {{ font-variant-numeric: tabular-nums; }}
  .top-nav {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    border-bottom: 1px solid var(--border);
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(8px);
    position: sticky;
    top: 0;
    z-index: 20;
  }}
  .top-nav-inner {{
    max-width: 960px;
    margin: 0 auto;
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    font-size: 13.5px;
  }}
  .brand-link {{
    font-weight: 750;
    color: #0f172a;
    text-decoration: none;
    letter-spacing: -0.01em;
  }}
  .brand-link:hover {{ color: var(--accent); }}
  .nav-links {{ display: flex; align-items: center; gap: 18px; }}
  .nav-links a {{
    color: var(--muted);
    text-decoration: none;
    font-weight: 600;
  }}
  .nav-links a:hover {{ color: var(--accent); }}
  .article-shell {{ max-width: 960px; margin: 0 auto; padding: 44px 24px 80px; }}
  .hero {{
    max-width: 740px;
    margin: 0 auto 30px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--border);
  }}
  .hero-kicker {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--accent);
    margin-bottom: 10px;
  }}
  h1 {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 38px;
    line-height: 1.15;
    letter-spacing: -0.028em;
    font-weight: 850;
    margin: 0 0 12px;
    color: #0b1220;
  }}
  .hero-byline {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 14px;
    color: var(--muted);
  }}
  .hero-byline a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
  .hero-byline a:hover {{ text-decoration: underline; }}

  .prose > p,
  .prose > h2,
  .prose > h3,
  .prose > ul,
  .prose > ol,
  .prose > aside,
  .prose > blockquote,
  .prose > hr,
  .prose > .repo-card {{
    max-width: 740px;
    margin-left: auto;
    margin-right: auto;
  }}
  .prose > p {{ margin-top: 0; margin-bottom: 1.15em; }}
  .prose h2 {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 24px;
    line-height: 1.25;
    letter-spacing: -0.02em;
    font-weight: 800;
    color: #0f172a;
    margin-top: 2.0em;
    margin-bottom: 0.7em;
    break-after: avoid;
  }}
  .prose a {{
    color: var(--accent);
    text-decoration: underline;
    text-decoration-color: rgba(29, 78, 216, 0.35);
    text-underline-offset: 2px;
  }}
  .prose a:hover {{ text-decoration-color: var(--accent); }}
  .prose strong {{ color: #0b1220; font-weight: 700; }}
  .prose code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 0.82em;
    background: var(--code-bg);
    color: #1e293b;
    padding: 1.5px 5px;
    border-radius: 4px;
    border: 1px solid #e2e8f0;
  }}
  .author-note {{
    margin: 1.4em auto;
    padding: 14px 20px;
    border-left: 3px solid #94a3b8;
    background: #f5f5f4;
    border-radius: 0 8px 8px 0;
    color: var(--ink-soft);
    font-size: 16px;
    line-height: 1.62;
  }}
  .author-note p {{ margin: 0; }}
  .prose-list {{ padding-left: 1.35em; margin-top: 0; margin-bottom: 1.25em; }}
  .prose-list > li {{ margin-bottom: 0.72em; }}
  .sub-list {{ padding-left: 1.25em; margin-top: 0.42em; margin-bottom: 0.25em; list-style-type: circle; }}
  .sub-list > li {{ margin-bottom: 0.38em; font-size: 0.96em; }}
  .sub-list-2 {{ padding-left: 1.25em; margin-top: 0.35em; margin-bottom: 0.2em; list-style-type: square; }}
  .sub-list-2 > li {{ margin-bottom: 0.30em; font-size: 0.95em; }}
  .section-rule {{ border: 0; border-top: 1px solid var(--border); margin: 2.1em auto; }}

  .chart-figure {{
    max-width: 920px;
    margin: 1.7em auto 1.9em;
    break-inside: avoid;
  }}
  .chart-frame {{
    background: #ffffff;
    border: 1px solid #d9e1ec;
    border-radius: 12px;
    padding: 10px;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
  }}
  .chart-frame img {{ display: block; width: 100%; height: auto; border-radius: 6px; cursor: zoom-in; }}
  .chart-figure figcaption {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 13px;
    line-height: 1.45;
    color: var(--muted);
    margin-top: 10px;
    padding: 0 6px;
  }}
  .zoom-hint {{ color: #94a3b8; font-size: 12px; }}

  .callout {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 15px;
    line-height: 1.6;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 1.4em auto;
    break-inside: avoid;
  }}
  .callout-note {{
    background: var(--accent-soft);
    border: 1px solid #bfdbfe;
    border-left: 4px solid var(--accent);
  }}
  .callout-tip {{
    background: var(--tip-bg);
    border: 1px solid #bbf7d0;
    border-left: 4px solid var(--tip-border);
  }}
  .callout-badge {{
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
  }}
  .callout-note .callout-badge {{ color: var(--accent); }}
  .callout-tip .callout-badge {{ color: var(--tip-border); }}
  .callout p {{ margin: 0 0 0.55em; }}
  .callout p:last-child {{ margin-bottom: 0; }}
  .callout ul {{ margin: 0.4em 0 0; padding-left: 1.25em; }}
  .callout li {{ margin-bottom: 0.25em; }}

  .repo-card {{
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 12px;
    padding: 22px 24px;
    margin: 2em auto 1.2em;
    break-inside: avoid;
  }}
  .repo-card-eyebrow {{
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93c5fd;
    margin-bottom: 8px;
  }}
  .repo-card p {{ font-size: 14.5px; line-height: 1.6; margin: 0 0 14px; color: #e2e8f0; }}
  .repo-card strong {{ color: #ffffff; }}
  .repo-card code {{
    background: rgba(255,255,255,0.1);
    border-color: rgba(255,255,255,0.18);
    color: #f8fafc;
  }}
  .repo-card-link a {{
    display: inline-block;
    background: #2563eb;
    color: #ffffff;
    font-weight: 700;
    font-size: 13.5px;
    padding: 9px 15px;
    border-radius: 8px;
    text-decoration: none;
  }}
  .repo-card-link a:hover {{ background: #1d4ed8; }}
  .site-footer {{
    max-width: 740px;
    margin: 36px auto 0;
    padding-top: 18px;
    border-top: 1px solid var(--border);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    font-size: 13.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .site-footer a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
  .site-footer a:hover {{ text-decoration: underline; }}

  @media (max-width: 680px) {{
    body {{ font-size: 16.5px; }}
    h1 {{ font-size: 29px; }}
    .article-shell {{ padding: 26px 16px 56px; }}
    .top-nav-inner {{ padding: 10px 16px; }}
  }}
  @media print {{
    .top-nav, .zoom-hint {{ display: none !important; }}
    html, body {{ background: #ffffff !important; font-size: 10.4pt; line-height: 1.52; }}
    .article-shell {{ max-width: 100%; padding: 0; }}
  }}
</style>
</head>
<body>
  <nav class="top-nav">
    <div class="top-nav-inner">
      <a class="brand-link" href="../">&larr; Research &middot; lab.seabrook.co</a>
      <div class="nav-links">
        <a href="{HUB_URL}">Lab Home</a>
        <a href="{html.escape(study.repo_url, quote=True)}" target="_blank" rel="noopener">GitHub Data &amp; Code &#8599;</a>
        <a href="{SUBSTACK_URL}" target="_blank" rel="noopener">Substack &#8599;</a>
      </div>
    </div>
  </nav>

  <main class="article-shell">
    <header class="hero">
      <div class="hero-kicker">{report_kicker}</div>
      <h1>{html.escape(study.title)}</h1>
      <div class="hero-byline">Andrew Seabrook &middot; Full technical report &middot; <a href="{html.escape(study.repo_url, quote=True)}" target="_blank" rel="noopener">{html.escape(study.byline_note)}</a></div>
    </header>

    <article class="prose">
{study.body_html}
    </article>

    <footer class="site-footer">
      <span>Andrew Seabrook</span>
      <span><a href="{HUB_URL}">Lab Home</a> &middot; <a href="../">All Research</a> &middot; <a href="{html.escape(study.repo_url, quote=True)}" target="_blank" rel="noopener">GitHub Repo</a> &middot; <a href="{SUBSTACK_URL}" target="_blank" rel="noopener">Substack</a></span>
    </footer>
  </main>
</body>
</html>"""


def render_portal_index(studies: list[StudyPage]) -> str:
    cards: list[str] = []
    for st in studies:
        cards.append(
            f"""    <section class="card">
      <div class="card-date">{html.escape(st.kicker)}</div>
      <h2><a href="./{html.escape(st.slug, quote=True)}/">{html.escape(st.title)}</a></h2>
      <p>{html.escape(st.summary)}</p>
      <div class="actions">
        <a class="btn btn-primary" href="./{html.escape(st.slug, quote=True)}/">Read Report &rarr;</a>
        <a class="btn btn-ghost" href="{html.escape(st.repo_url, quote=True)}" target="_blank" rel="noopener">Data &amp; Scorer on GitHub &#8599;</a>
      </div>
    </section>"""
        )
    cards_html = "\n\n".join(cards)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research — Andrew Seabrook</title>
<meta name="description" content="Benchmarks, system evaluations, and technical reports published alongside archived data, task builders, and offline verification scripts on GitHub.">
<meta property="og:type" content="website">
<meta property="og:title" content="Research — Andrew Seabrook">
<meta property="og:description" content="Benchmarks, system evaluations, and technical reports published alongside archived data, task builders, and offline verification scripts on GitHub.">
<meta property="og:url" content="{PAGES_BASE}/">
<style>
  :root {{ --bg:#fafaf9; --ink:#0f172a; --muted:#475569; --border:#e2e8f0; --accent:#1d4ed8; }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--bg); color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Roboto,sans-serif;
    line-height:1.6; -webkit-font-smoothing:antialiased;
  }}
  .wrap {{ max-width:780px; margin:0 auto; padding:64px 24px 80px; }}
  .kicker {{ font-size:12px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:var(--accent); margin-bottom:10px; }}
  .kicker a {{ color:var(--accent); text-decoration:none; }}
  .kicker a:hover {{ text-decoration:underline; }}
  h1 {{ font-size:36px; line-height:1.15; letter-spacing:-0.025em; font-weight:850; margin:0 0 12px; }}
  .lead {{ font-size:17px; color:var(--muted); margin:0 0 32px; max-width:660px; }}
  .card {{
    background:#fff; border:1px solid var(--border); border-radius:12px;
    padding:24px 26px; margin-bottom:18px;
    box-shadow:0 2px 10px rgba(15,23,42,.03);
  }}
  .card-date {{ font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; margin-bottom:6px; }}
  .card h2 {{ font-size:21px; line-height:1.3; margin:0 0 8px; }}
  .card h2 a {{ color:var(--ink); text-decoration:none; }}
  .card h2 a:hover {{ color:var(--accent); }}
  .card p {{ margin:0 0 16px; color:#334155; font-size:15.5px; }}
  .actions {{ display:flex; flex-wrap:wrap; gap:10px; }}
  .btn {{
    display:inline-block; padding:8px 14px; border-radius:8px; font-size:13.5px;
    font-weight:700; text-decoration:none;
  }}
  .btn-primary {{ background:#1d4ed8; color:#fff; }}
  .btn-primary:hover {{ background:#1e40af; }}
  .btn-ghost {{ background:#f1f5f9; color:#1e293b; border:1px solid #cbd5e1; }}
  .btn-ghost:hover {{ background:#e2e8f0; }}
  footer {{
    margin-top:44px; padding-top:20px; border-top:1px solid var(--border);
    font-size:13.5px; color:var(--muted); display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px;
  }}
  footer a {{ color:var(--accent); text-decoration:none; font-weight:600; }}
  footer a:hover {{ text-decoration:underline; }}
</style>
</head>
<body>
  <main class="wrap">
    <div class="kicker"><a href="{HUB_URL}">&larr; lab.seabrook.co</a> &middot; Andrew Seabrook</div>
    <h1>Research</h1>
    <p class="lead">Benchmarks, system evaluations, and technical reports — published alongside archived data, task builders, and offline verification scripts on GitHub.</p>

{cards_html}

    <footer>
      <span>Andrew Seabrook</span>
      <span><a href="{HUB_URL}">Lab Home</a> &middot; <a href="https://github.com/seablab/research" target="_blank" rel="noopener">GitHub Repository</a> &middot; <a href="{SUBSTACK_URL}" target="_blank" rel="noopener">Substack</a></span>
    </footer>
  </main>
</body>
</html>"""


def build(out_dir: Path) -> None:
    studies = discover_studies()
    assert studies, "No studies containing FIELD_REPORT.md found under studies/"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    for st in studies:
        page_dir = out_dir / st.slug
        charts_out = page_dir / "charts"
        page_dir.mkdir(parents=True, exist_ok=True)
        charts_out.mkdir(parents=True, exist_ok=True)

        charts_src = st.folder / "charts"
        if charts_src.exists():
            for img in sorted(charts_src.glob("*.png")):
                if img.name == "cover.png":
                    shutil.copy2(img, page_dir / "cover.png")
                else:
                    shutil.copy2(img, charts_out / img.name)

        (page_dir / "index.html").write_text(render_field_report_page(st), encoding="utf-8")

    (out_dir / "index.html").write_text(render_portal_index(studies), encoding="utf-8")

    print(f"Built GitHub Pages site in: {out_dir} ({len(studies)} published report(s))")
    for st in studies:
        print(f"  /{st.slug}/ -> {st.title}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static GitHub Pages site for seablab/research")
    parser.add_argument("--out-dir", type=Path, default=REPO / "docs", help="Output directory (default: docs/)")
    args = parser.parse_args()
    build(args.out_dir)


if __name__ == "__main__":
    main()
