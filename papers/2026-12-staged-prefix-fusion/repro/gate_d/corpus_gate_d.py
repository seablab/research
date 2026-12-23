"""Read-only loader and SHA-256 pin verifier for the frozen 19-bank 2.75M-token IETF RFC + Errata estate.

Uses only Python 3.11+ standard library during `--verify` (optional `tiktoken` verification helper when requested).
Zero writes ever occur outside `gate_d_mixed_cascade/`.
"""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
import json
import os
import re
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

from privacy import compact, sha

HERE = Path(__file__).resolve().parent
REPRO_ROOT = HERE.parent
DEFAULT_CORPUS_ARCHIVE = REPRO_ROOT / "data" / "gate_d_rfc_corpus.tar.gz"
DEFAULT_CORPUS_DIR = REPRO_ROOT / "data" / "rfc_corpus"
DEFAULT_EXP3_METRICS = REPRO_ROOT / "data" / "v2_summaries" / "exp_wild_rfc_direct_compact_metrics.json"

# Legacy private-staging fallback paths (only used when explicitly present and no portable bundle is given)
REPO_ROOT = HERE.parents[2]
ARCHIVED_STUDY = REPO_ROOT / "studies" / "2026-12-staged-prefix-fusion"
ARCHIVED_RFC_RECEIPTS = ARCHIVED_STUDY / "receipts_v2" / "exp_wild_rfc_cross_family_audit"
ARCHIVED_EXP3_RECEIPTS = ARCHIVED_STUDY / "receipts_v2" / "exp_wild_rfc_direct_compact_live"

PINNED_CORPUS_VERSION_SHA256 = "03521c19e2254e550bbd0bd6d42d634064c3a1e4515626322832590035cf4c74"

# Pinned SHA-256 digests from frozen Study 3 archive
PINNED_METADATA_SHA256 = {
    "inventory.json": "f3dd9d77cc6c29970f90347825bf7578f3051faea3493a5e00a7aa7be62ca55f",
    "sections.json": "214e18875318728f7d3fe41473112aa5fefc63eab972ba882f3775760e9afb96",
    "errata.json": "1c3c53210a0709c0515580d9958e8803e4503f40dfb55d8dcf921fdef4d5e89b",
    "rfc-index.xml": "d0c01385e6e05c19a412b4540e478347b523ddb8461aedc593d2253d5b090ab5",
    "o200k_base.tiktoken": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    "questions.json": "0655cf6daab24fb6ecd9c55881bd43ddbe929dfb1858aca044940bc31c05c372",
}

CORE_METADATA_KEYS = ("inventory.json", "sections.json", "questions.json")


def resolve_corpus_source(corpus_source: Path | str | None = None) -> Path:
    """Resolve the pinned RFC corpus source (tar.gz bundle or directory) without hardcoded private paths."""
    candidates: list[Path] = []
    if corpus_source is not None:
        candidates.append(Path(corpus_source))
    env_dir = os.environ.get("SPXF_RFC_CORPUS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([DEFAULT_CORPUS_DIR, DEFAULT_CORPUS_ARCHIVE, ARCHIVED_RFC_RECEIPTS])
    for cand in candidates:
        if cand.is_dir() or cand.is_file():
            return cand
    raise FileNotFoundError(
        "Pinned RFC corpus not found. Expected bundled data/gate_d_rfc_corpus.tar.gz, "
        "data/rfc_corpus/, or SPXF_RFC_CORPUS_DIR."
    )


def resolve_exp3_metrics_path(metrics_path: Path | str | None = None) -> Path:
    """Resolve archived Q01..Q06 Direct Compact metrics.json from the public bundle (or legacy staging)."""
    candidates: list[Path] = []
    if metrics_path is not None:
        candidates.append(Path(metrics_path))
    candidates.extend([DEFAULT_EXP3_METRICS, ARCHIVED_EXP3_RECEIPTS / "metrics.json"])
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Missing archived Q01..Q06 metrics file (expected data/v2_summaries/exp_wild_rfc_direct_compact_metrics.json)."
    )

UPPER_OP_RE = re.compile(r"\b(?:MUST|SHALL|SHOULD|MAY|REQUIRED|RECOMMENDED|OPTIONAL)\b")


def norm_ws(text: str) -> str:
    return " ".join(text.split())


class PinnedRFCEstate:
    """Immutable in-memory representation of the 19-bank 2,752,693-token RFC + Errata corpus."""

    def __init__(self, verify_hashes: bool = True, corpus_source: Path | str | None = None):
        source = resolve_corpus_source(corpus_source)
        self.corpus_source = source
        blobs: dict[str, bytes] = {}
        if source.is_file():
            with tarfile.open(source, "r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            blobs[member.name.lstrip("./")] = fobj.read()

        def _has(rel: str) -> bool:
            return (rel in blobs) if source.is_file() else (source / rel).is_file()

        def _read_bytes(rel: str) -> bytes:
            if source.is_file():
                if rel not in blobs:
                    raise FileNotFoundError(f"Missing {rel} inside corpus archive {source}")
                return blobs[rel]
            fpath = source / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing pinned corpus file: {fpath}")
            return fpath.read_bytes()

        is_full_staging_layout = all(_has(k) for k in PINNED_METADATA_SHA256)
        if verify_hashes:
            keys_to_check = PINNED_METADATA_SHA256.keys() if is_full_staging_layout else CORE_METADATA_KEYS
            for fname in keys_to_check:
                raw = _read_bytes(fname)
                actual = sha(raw)
                expected_sha = PINNED_METADATA_SHA256[fname]
                if actual != expected_sha:
                    raise ValueError(f"SHA-256 mismatch on {fname}: expected {expected_sha}, got {actual}")

        self.inventory = json.loads(_read_bytes("inventory.json"))
        self.sections = json.loads(_read_bytes("sections.json"))
        errata_key = "errata.json" if _has("errata.json") else "errata_corpus.json"
        rfc_index_key = "rfc-index.xml" if _has("rfc-index.xml") else "rfc_index_corpus.xml"
        all_errata = json.loads(_read_bytes(errata_key))
        rfc_index_bytes = _read_bytes(rfc_index_key)
        self.archived_q01_q06 = json.loads(_read_bytes("questions.json"))

        self.banks: dict[str, list[str]] = self.inventory["banks"]
        if len(self.banks) != 19 or self.inventory["total"] != 2752693:
            raise ValueError("Unexpected bank count or total token count in inventory.json")

        self.corpus_rfcs = sorted(int(k) for k in self.inventory["documents"])
        self.corpus_rfc_set = frozenset(self.corpus_rfcs)
        if len(self.corpus_rfcs) != 142:
            raise ValueError("Expected 142 corpus RFCs")

        self.rfc_to_bank: dict[int, str] = {}
        self.file_to_bank: dict[str, str] = {}
        for bname, flist in self.banks.items():
            for fn in flist:
                self.file_to_bank[fn] = bname
                if fn.startswith("rfc") and fn.endswith(".txt"):
                    self.rfc_to_bank[int(fn[3:-4])] = bname

        # Group in-corpus errata exactly as corpus.py did
        errata_by_doc = defaultdict(list)
        for e in all_errata:
            did = e.get("doc-id", "")
            if did.startswith("RFC") and did[3:].isdigit():
                n = int(did[3:])
                if n in self.corpus_rfc_set:
                    errata_by_doc[n].append(e)

        self.files: dict[str, str] = {}
        for bname, flist in self.banks.items():
            for fn in flist:
                if fn.startswith("rfc"):
                    txt = _read_bytes(f"src/{fn}").decode("utf-8")
                elif fn.startswith("errata"):
                    n = int(fn[6:-5])
                    txt = json.dumps(errata_by_doc[n], ensure_ascii=False, indent=2) + "\n"
                else:
                    raise ValueError(f"Unexpected bank member {fn}")
                if verify_hashes:
                    expected_fsha = self.inventory["files"][fn]["sha256"]
                    if sha(txt) != expected_fsha:
                        raise ValueError(f"SHA-256 mismatch on corpus file {fn}")
                self.files[fn] = txt

        if len(self.files) != 242 or len(self.sections) != 7183:
            raise ValueError("Unexpected file or canonical section count")

        # Build canonical section maps: (rfc, section_id) -> info / text
        file_lines = {fn: body.removesuffix("\n").split("\n") for fn, body in self.files.items()}
        self.sec_info: dict[tuple[int, str], dict] = {}
        self.sec_text: dict[tuple[int, str], str] = {}
        self.sec_flat: dict[tuple[int, str], str] = {}
        self.sec_tokens_approx: dict[tuple[int, str], int] = {}
        self.file_byte_offsets: dict[str, list[int]] = {}
        for fn, body in self.files.items():
            offs = [0]
            for ln in body.splitlines(keepends=True):
                offs.append(offs[-1] + len(ln))
            self.file_byte_offsets[fn] = offs

        for row in self.sections:
            k = (int(row["rfc"]), str(row["section"]))
            fn = row["file"]
            first, last = int(row["first"]), int(row["last"])
            txt = "\n".join(file_lines[fn][first - 1 : last])
            self.sec_info[k] = dict(
                row,
                bank=self.file_to_bank[fn],
                byte_start=self.file_byte_offsets[fn][first - 1],
                byte_len=len(txt),
                sha256=sha(txt),
            )
            self.sec_text[k] = txt
            self.sec_flat[k] = norm_ws(txt)
            # Tight deterministic token proxy close to o200k_base (~3.75 chars/token on RFC ASCII)
            self.sec_tokens_approx[k] = max(16, int(len(txt.encode("utf-8")) / 3.6) + 8)

        # Build public typed relational tables strictly from pinned rfc-index.xml + errata.json
        self.rfc_catalog, self.errata_catalog, self.raw_corpus_errata = self._build_typed_catalogs(
            errata_by_doc, rfc_index_bytes
        )

        # Build immutable bank prefixes (identical across Unified Stage 4, Unstaged AlwaysWarm, and Stateless MapReduce)
        # Each bank includes its own RFCs' typed catalog summary lines + section index + verbatim RFC & Errata files.
        self.bank_prefixes: dict[str, str] = {}
        self.bank_token_estimates: dict[str, int] = {}
        for bname, flist in self.banks.items():
            bank_rfcs = [int(fn[3:-4]) for fn in flist if fn.startswith("rfc")]
            cat_lines = [
                compact(self.rfc_catalog["rows"][f"RFC{n}"])
                for n in bank_rfcs
            ]
            idx_lines = [
                f"{row['file']} {row['section']} {row['first']}-{row['last']} {row['title']}"
                for row in self.sections
                if row["file"] in flist
            ]
            framed_files = "".join(f"\n===== {fn} =====\n{self.files[fn]}" for fn in flist)
            prefix_str = (
                f"\nCatalog Metadata for {bname} (from rfc-index.xml + errata summary)\n"
                + "\n".join(cat_lines)
                + f"\nSection Index for {bname}\n"
                + "\n".join(idx_lines)
                + "\nSources\n"
                + framed_files
            )
            self.bank_prefixes[bname] = prefix_str
            base_toks = sum(self.inventory["files"][fn]["tokens"] for fn in flist)
            header_toks = int(len(("\n".join(cat_lines) + "\n".join(idx_lines)).encode("utf-8")) / 3.4) + 256
            self.bank_token_estimates[bname] = base_toks + header_toks

        self.version_sha256 = sha(
            {
                "banks": {b: sha(p) for b, p in self.bank_prefixes.items()},
                "rfc_catalog": sha(self.rfc_catalog),
                "errata_catalog": sha(self.errata_catalog),
            }
        )
        if verify_hashes and self.version_sha256 != PINNED_CORPUS_VERSION_SHA256:
            raise ValueError(
                f"Corpus version SHA-256 mismatch: expected {PINNED_CORPUS_VERSION_SHA256}, got {self.version_sha256}"
            )

        # Virtual files exposed to Python_Search_Terra (100% information parity with SPxF!)
        self.virtual_files: dict[str, str] = dict(self.files)
        self.virtual_files["sections.json"] = (
            "[\n" + ",\n".join(compact(r) for r in self.sections) + "\n]\n"
        )
        self.virtual_files["rfc_catalog.json"] = (
            json.dumps(list(self.rfc_catalog["rows"].values()), ensure_ascii=False, indent=2) + "\n"
        )
        self.virtual_files["errata_catalog.json"] = (
            json.dumps(list(self.errata_catalog["rows"].values()), ensure_ascii=False, indent=2) + "\n"
        )
        self.virtual_groups: dict[str, list[str]] = dict(self.banks)
        self.virtual_groups["CATALOG"] = ["sections.json", "rfc_catalog.json", "errata_catalog.json"]

    def _build_typed_catalogs(self, errata_by_doc: dict[int, list[dict]], rfc_index_bytes: bytes):
        root = ET.fromstring(rfc_index_bytes)
        rfc_rows = {}
        errata_rows = {}
        raw_errata = {}

        for row in root.findall("{*}rfc-entry"):
            did = row.findtext("{*}doc-id")
            if not did or not did.startswith("RFC") or not did[3:].isdigit():
                continue
            n = int(did[3:])
            if n not in self.corpus_rfc_set:
                continue
            ers = errata_by_doc.get(n, [])
            upd_in = sorted(
                f"RFC{int(x.text[3:])}"
                for x in row.findall("{*}updates/{*}doc-id")
                if x.text and x.text.startswith("RFC") and x.text[3:].isdigit() and int(x.text[3:]) in self.corpus_rfc_set
            )
            obs_in = sorted(
                f"RFC{int(x.text[3:])}"
                for x in row.findall("{*}obsoletes/{*}doc-id")
                if x.text and x.text.startswith("RFC") and x.text[3:].isdigit() and int(x.text[3:]) in self.corpus_rfc_set
            )
            upd_by_in = sorted(
                f"RFC{int(x.text[3:])}"
                for x in row.findall("{*}updated-by/{*}doc-id")
                if x.text and x.text.startswith("RFC") and x.text[3:].isdigit() and int(x.text[3:]) in self.corpus_rfc_set
            )
            obs_by_in = sorted(
                f"RFC{int(x.text[3:])}"
                for x in row.findall("{*}obsoleted-by/{*}doc-id")
                if x.text and x.text.startswith("RFC") and x.text[3:].isdigit() and int(x.text[3:]) in self.corpus_rfc_set
            )
            pub_year = int(row.findtext("{*}date/{*}year"))
            page_count = int(row.findtext("{*}page-count"))
            cur_status = row.findtext("{*}current-status") or "UNKNOWN"
            wg = row.findtext("{*}wg_acronym") or "NONE"
            area = row.findtext("{*}area") or "NONE"
            stream = row.findtext("{*}stream") or "NONE"

            rfc_rows[f"RFC{n}"] = {
                "doc_id": f"RFC{n}",
                "rfc_num": n,
                "bank": self.rfc_to_bank[n],
                "title": row.findtext("{*}title") or "",
                "pub_year": pub_year,
                "page_count": page_count,
                "current_status": cur_status,
                "wg_acronym": wg,
                "area": area,
                "stream": stream,
                "updates_in_corpus": upd_in,
                "obsoletes_in_corpus": obs_in,
                "updated_by_in_corpus": upd_by_in,
                "obsoleted_by_in_corpus": obs_by_in,
                "is_obsoleted_in_corpus": len(obs_by_in) > 0,
                "errata_total": len(ers),
                "errata_verified": sum(e["errata_status_code"] == "Verified" for e in ers),
                "errata_verified_technical": sum(
                    e["errata_status_code"] == "Verified" and e["errata_type_code"] == "Technical"
                    for e in ers
                ),
                "errata_verified_editorial": sum(
                    e["errata_status_code"] == "Verified" and e["errata_type_code"] == "Editorial"
                    for e in ers
                ),
                "errata_held_for_update": sum(
                    e["errata_status_code"] == "Held for Document Update" for e in ers
                ),
                "errata_rejected": sum(e["errata_status_code"] == "Rejected" for e in ers),
            }

            for e in ers:
                eid_num = int(e["errata_id"])
                eid_key = f"EID-{eid_num}"
                sdate = str(e.get("submit_date") or "")
                syear = int(sdate[:4]) if len(sdate) >= 4 and sdate[:4].isdigit() else 0
                # Notice: typed catalog has ONLY structured metadata fields (NO orig_text / correct_text / notes prose!)
                errata_rows[eid_key] = {
                    "errata_id": eid_key,
                    "errata_num": eid_num,
                    "doc_id": f"RFC{n}",
                    "rfc_num": n,
                    "bank": self.rfc_to_bank[n],
                    "wg_acronym": wg,
                    "rfc_pub_year": pub_year,
                    "rfc_current_status": cur_status,
                    "status": str(e["errata_status_code"]),
                    "type": str(e["errata_type_code"]),
                    "section": str(e.get("section") or ""),
                    "submit_year": syear,
                }
                raw_errata[eid_key] = e

        if len(rfc_rows) != 142 or len(errata_rows) != 511:
            raise ValueError(f"Expected 142 RFC catalog rows and 511 errata rows, got {len(rfc_rows)} and {len(errata_rows)}")

        rfc_catalog = {
            "name": "rfc_catalog",
            "description": (
                "Typed catalog of all 142 corpus RFCs derived from rfc-index.xml and errata counts. "
                "Contains structured metadata and in-corpus updates/obsoletes lists only (no RFC body prose or errata correction prose)."
            ),
            "primary_key": "doc_id",
            "sort_key": "rfc_num",
            "rows": dict(sorted(rfc_rows.items(), key=lambda kv: kv[1]["rfc_num"])),
        }
        errata_catalog = {
            "name": "errata_catalog",
            "description": (
                "Typed catalog of all 511 in-corpus errata records from errata.json joined with parent RFC metadata. "
                "Contains structured status/type/section/year columns only (does NOT contain orig_text, correct_text, or notes prose)."
            ),
            "primary_key": "errata_id",
            "sort_key": "errata_num",
            "rows": dict(sorted(errata_rows.items(), key=lambda kv: kv[1]["errata_num"])),
        }
        return rfc_catalog, errata_catalog, raw_errata

    def check_source_packet(self, pkt: dict) -> None:
        """Stage 1 / Stage 5 cryptographic source-span integrity check."""
        k = (int(pkt["rfc"]), str(pkt["section"]))
        if k not in self.sec_text:
            raise ValueError(f"Unknown canonical section {k}")
        full_sec = self.sec_text[k]
        if sha(full_sec) != pkt["section_sha256"]:
            raise ValueError(f"Stale section SHA-256 on {k}")
        if pkt["text"] not in full_sec or sha(pkt["text"]) != pkt["sha256"]:
            raise ValueError(f"Excerpt integrity check failed on {k}")

    def validate_audit_claims(self, claims: list[dict], bank: str | None = None) -> tuple[dict, list[str]]:
        """Exact Study 3 deterministic quote & canonical-section gate for Stratum A nominations."""
        accepted = {}
        trace = []
        for x in claims:
            if not isinstance(x, dict):
                trace.append("malformed")
                continue
            try:
                k = (int(x["rfc"]), str(x["section"]))
                q_norm = norm_ws(str(x.get("quote") or ""))
            except Exception:
                trace.append("malformed")
                continue
            why = "accepted"
            if bank is not None and x.get("confidence", "HIGH") != "HIGH":
                why = "borderline"
            elif k not in self.sec_text:
                why = "unknown"
            elif bank is not None and self.sec_info[k]["bank"] != bank:
                why = "outside_bank"
            elif not (18 <= len(q_norm) <= 360):
                why = "length"
            elif q_norm not in self.sec_flat[k]:
                why = "mismatch"
            elif k in accepted:
                why = "duplicate"
            else:
                m = re.search(r"\s+".join(map(re.escape, q_norm.split())), self.sec_text[k])
                if not m or norm_ws(m.group(0)) != q_norm:
                    why = "mismatch"
                else:
                    accepted[k] = {"rfc": k[0], "section": k[1], "quote": m.group(0)}
            trace.append(why)
        return accepted, trace

    def build_compact_anchor(self, loc: tuple[int, str], quote: str) -> tuple[dict, dict]:
        """Exact Topology D Direct Compact ±12-line excerpt builder (whole section when <=35 lines or non-unique anchor)."""
        block = self.sec_text[loc]
        row = self.sec_info[loc]
        lines = block.split("\n")
        begin = block.find(quote) if quote else -1
        status = "missing" if begin < 0 else ("ambiguous" if block.find(quote, begin + 1) >= 0 else "unique")
        first = last = None
        n = len(lines)
        lo, hi = 1, n
        if status == "unique":
            first = 1 + block.count("\n", 0, begin)
            last = first + quote.count("\n")
        if n <= 35:
            reason = "short"
        elif status != "unique":
            reason = "fallback"
        else:
            lo, hi = max(1, first - 12), min(n, last + 12)
            reason = "clipped" if (lo, hi) != (1, n) else "covered"
        cut = "\n".join(lines[lo - 1 : hi])
        if status == "unique" and quote not in cut:
            raise AssertionError("Quote lost during compact clipping")
        abs_line = lambda x: (x + row["first"] - 1) if x else None
        item_obj = {"rfc": row["rfc"], "section": row["section"], "text": cut}
        if reason == "clipped":
            item_obj.update(title=row["title"], first_line=abs_line(lo), last_line=abs_line(hi))
        audit = {
            "rfc": row["rfc"],
            "section": row["section"],
            "status": status,
            "reason": reason,
            "source_lines": n,
            "delivered_lines": hi - lo + 1,
            "source_sha256": sha(block),
            "excerpt_sha256": sha(cut),
        }
        return item_obj, audit
