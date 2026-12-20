"""Audited read-only search and isolated Python workspace for Python_Search_Terra (matched to Study 3 v3)."""
import sys
sys.dont_write_bytecode = True

from collections import Counter, defaultdict
import ctypes
import fnmatch
import json
import math
from pathlib import Path
import re
import subprocess
import time

WORKER_PATH = Path(__file__).resolve().with_name("sandbox_worker.py")
DISPLAY_LIMIT = 240_000

WORKSPACE_GUIDE = """list_banks shows each document group (B01..B19 plus CATALOG). glob uses shell wildcards on virtual filenames.
Virtual files include all 142 RFC texts (rfc<N>.txt), all in-corpus errata JSON files (errata<N>.json), plus:
- sections.json (list of all 7,183 canonical sections: rfc, section, file, first, last, title; also preloaded in Python as `sections` with helper `section_text(rfc, section)`).
- rfc_catalog.json (list of all 142 corpus RFC metadata records from rfc-index.xml + errata counts: doc_id, rfc_num, bank, title, pub_year, page_count, current_status, wg_acronym, area, stream, updates_in_corpus, obsoletes_in_corpus, updated_by_in_corpus, obsoleted_by_in_corpus, is_obsoleted_in_corpus, errata_total, errata_verified, errata_verified_technical, errata_verified_editorial, errata_held_for_update, errata_rejected; also preloaded in Python as `rfc_catalog`).
- errata_catalog.json (list of all 511 in-corpus errata metadata records: errata_id, errata_num, doc_id, rfc_num, bank, wg_acronym, rfc_pub_year, rfc_current_status, status, type, section, submit_year; also preloaded in Python as `errata_catalog`; full orig_text/correct_text/notes live in errata<N>.json).
rg and grep search lines with Python regex (use (?i) to ignore case). bm25 ranks 16-line passages.
Set glob="*" for all files, offset=0 for first hit, limit=0 for up to 4,000 hits.
read_file and batch_read ranges use 1-based inclusive LF lines, end=0 through EOF.
python runs a fresh, isolated Python 3 script (16 CPU seconds) with files, read(path), open(path), glob(pattern), sections, section_text(rfc, section), rfc_catalog, errata_catalog, print, re, json, math, itertools, collections, fnmatch, statistics, operator, string, functools, io, bisect, textwrap. Note: f-strings and classes are disabled in the AST sandbox; use print(a, b) or string concatenation '+' / '%' instead of f-strings or .format().
Use note and recall to persist notes across turns within this query."""

S_SPEC = {"type": "string"}
I_SPEC = {"type": "integer"}


def _obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _action(names: str, **fields):
    return _obj(op={"type": "string", "enum": names.split()}, **fields)


_RANGE = {"path": S_SPEC, "start": I_SPEC, "end": I_SPEC}
_PAGE = {"glob": S_SPEC, "offset": I_SPEC, "limit": I_SPEC}

WORKSPACE_OPS = [
    _action("list_banks"),
    _action("glob", glob=S_SPEC),
    _action("rg grep", pattern=S_SPEC, **_PAGE),
    _action("bm25", query=S_SPEC, **_PAGE),
    _action("read_file", **_RANGE),
    _action("batch_read", ranges={"type": "array", "items": _obj(**_RANGE)}),
    _action("python", script=S_SPEC),
    _action("note", name=S_SPEC, text=S_SPEC),
    _action("recall", name=S_SPEC),
]


def _invoke_worker(corpus_bytes: bytes, action: dict) -> dict:
    payload = b"[" + corpus_bytes + b"," + json.dumps(action).encode("utf-8") + b"," + str(DISPLAY_LIMIT).encode("ascii") + b"]"
    rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    usage = (ctypes.c_uint64 * 32)()
    deadline = time.monotonic() + 26.0
    with subprocess.Popen(
        [sys.executable, "-B", "-P", "-s", "-S", WORKER_PATH.name],
        cwd=WORKER_PATH.parent,
        env={"PYTHONHASHSEED": "0"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    ) as proc:
        try:
            while True:
                try:
                    out, _ = proc.communicate(payload, timeout=0.04)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
                    if time.monotonic() >= deadline or (
                        rusage(proc.pid, 0, ctypes.byref(usage)) == 0 and usage[8] > (768 << 20)
                    ):
                        return {"error": "Inspection resource limit"}
            if proc.returncode:
                return {"error": "Sandbox unavailable" if proc.returncode == 3 else "Inspection resource limit"}
            return json.loads(out)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def _clean_glob(pattern: str) -> str:
    return pattern.removeprefix("./").removeprefix("**/") or "*"


def _terms(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class SearchWorkspace:
    """Read-only per-query workspace with cached serialized corpus bytes for fast subprocess calls."""

    def __init__(self, files: dict[str, str], groups: dict[str, list[str]], pre_serialized: bytes | None = None):
        self.files = dict(sorted(files.items()))
        self.groups = {k: sorted(v) for k, v in sorted(groups.items())}
        self.lines = {p: body.removesuffix("\n").split("\n") for p, body in self.files.items()}
        self.notes = {}
        self.read_lines = defaultdict(set)
        self.search_lines = defaultdict(set)
        self.python_calls = 0
        self.accessed = set()
        self._bm25_index = None
        self._serialized = pre_serialized

    def _rank_bm25(self, query: str, pattern: str) -> list[tuple[str, int, int]]:
        if self._bm25_index is None:
            postings = defaultdict(list)
            lengths = {}
            for name, lns in self.lines.items():
                if name == "sections.json":
                    continue
                for start in range(0, len(lns), 12):
                    key = (name, start + 1, min(start + 16, len(lns)))
                    cnts = Counter(_terms(name + " " + " ".join(lns[start : start + 16])))
                    lengths[key] = cnts.total()
                    for term, freq in cnts.items():
                        postings[term].append((key, freq))
            self._bm25_index = (postings, lengths, sum(lengths.values()) / max(len(lengths), 1))
        postings, lengths, avg = self._bm25_index
        score = Counter()
        for term in sorted(set(_terms(query))):
            matches = postings.get(term, ())
            idf = math.log((len(lengths) + 1) / (len(matches) + 0.5))
            for key, freq in matches:
                if fnmatch.fnmatchcase(key[0], pattern):
                    score[key] += idf * 2.2 * freq / (freq + 1.2 * (0.25 + 0.75 * lengths[key] / avg))
        return [k for k, _ in score.most_common()]

    def _render(self, ranges, seen_map, offset=None, more: bool = False) -> dict:
        chunks, shown, size = [], set(), 0
        result = {}
        for idx, (path, start, end) in enumerate(ranges):
            if path not in self.lines:
                chunks.append("No such public file\n")
                continue
            lns = self.lines[path]
            s_ln = max(1, int(start))
            e_ln = min(int(end) or len(lns), len(lns))
            for ln in range(s_ln, e_ln + 1):
                txt = f"{path}:{ln}: {lns[ln - 1]}\n"
                if size + len(txt) > DISPLAY_LIMIT:
                    if offset is None:
                        result["resume"] = {"path": path, "start": ln, "end": e_ln, "range_index": idx}
                    else:
                        result["next_offset"] = offset + idx + int(idx == 0)
                    if not size:
                        chunks.append(txt[:DISPLAY_LIMIT])
                    break
                chunks.append(txt)
                shown.add(path)
                seen_map[path].add(ln)
                size += len(txt)
            else:
                continue
            break
        else:
            if more and offset is not None:
                result["next_offset"] = offset + len(ranges)
        return {"text": "".join(chunks), "files": sorted(shown), **result}

    def execute_action(self, action: dict) -> dict:
        try:
            op = action["op"]
            if op == "list_banks":
                return {"text": "\n".join(k + ": " + " ".join(v) for k, v in self.groups.items()), "files": []}
            if op == "glob":
                return {"text": "\n".join(fnmatch.filter(self.files, _clean_glob(action["glob"]))), "files": []}
            if op == "note":
                if len(action["text"]) > DISPLAY_LIMIT:
                    return {"text": "", "files": [], "error": "Note too long"}
                self.notes[action["name"]] = action["text"]
                return {"text": "Saved", "files": []}
            if op == "recall":
                return {"text": self.notes.get(action["name"], "No such note"), "files": []}
            if op in ("read_file", "batch_read"):
                rngs = [action] if op == "read_file" else action["ranges"]
                return self._render([(r["path"], r["start"], r["end"]) for r in rngs], self.read_lines)
            if op in ("rg", "grep", "bm25", "python"):
                if op == "python":
                    self.python_calls += 1
                else:
                    offset = max(0, int(action["offset"]))
                    limit = max(1, int(action["limit"]) or 4000)
                    if op == "bm25":
                        hits = self._rank_bm25(action["query"], _clean_glob(action["glob"]))
                        return self._render(
                            hits[offset : offset + limit],
                            self.search_lines,
                            offset,
                            len(hits) > offset + limit,
                        )
                    action = dict(action, offset=offset, limit=limit)
                if self._serialized is None:
                    self._serialized = json.dumps(self.files, ensure_ascii=False).encode("utf-8")
                resp = _invoke_worker(self._serialized, action)
                if op == "python":
                    self.accessed.update(resp.pop("accessed", []))
                    resp.setdefault("text", "")
                    resp.setdefault("files", [])
                    return resp
                if "error" in resp:
                    return {"text": "", "files": [], "error": resp["error"]}
                hits = [(p, n, n) for p, n in resp["hits"]]
                return self._render(hits, self.search_lines, offset, resp["more"])
            return {"text": "", "files": [], "error": "Unknown action"}
        except Exception:
            return {"text": "", "files": [], "error": "Inspection failed or malformed arguments"}
