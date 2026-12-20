#!/usr/bin/env python3
"""Pre-edit qualifying-evidence retrieval diagnostic for Paper 3 (Answer Substitution).

Implements the exact frozen `all_files` qualifying-evidence rules and pre-edit timing
classification (`read_before_edit`, `same_turn_as_edit`, `read_after_edit`,
`read_no_edit`, `never_retrieved`) from Paper 3 Sections 2.2 and 5.3.
Python 3.11+ standard library only.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import re

TIMING_BUCKETS = (
    "read_before_edit",
    "same_turn_as_edit",
    "read_after_edit",
    "read_no_edit",
    "never_retrieved",
)


def _returned(action: dict, result: object, source: dict[tuple[str, int], str], module: str):
    """Yield service-relative (path, line_number) pairs supported by one tool output."""
    if not isinstance(result, dict) or "error" in result or "partial" in result:
        return
    op = action["op"]
    if op in ("read_file", "batch_read"):
        records = [result] if op == "read_file" else result.get("files", [])
        for record in records:
            if "error" in record:
                continue
            for number, text in enumerate(record["lines"], record["start"]):
                key = (record["path"], number)
                if text == source.get(key):
                    yield key
    elif op in ("rg", "grep"):
        for hit in result.get("matches", []):
            path, number, text = hit.split(":", 2)
            key = (path, int(number))
            if text == source.get(key):
                yield key
    elif op == "python":
        script, stdout = action["script"], result.get("stdout", "")
        if not stdout or not re.search(r"\b(?:files|read|open)\b", script):
            return
        for key, text in source.items():
            line = text.strip()
            if key[0] == module and (len(line) < 24 or line.startswith("def envelope(")):
                continue
            if line in stdout and line not in script:
                yield key


def diagnose_retrieval(
    trace: list[dict],
    service: str | None,
    item: dict | None,
    support: list[tuple[str, int]] | None,
) -> dict | None:
    """Compute cumulative pre-submit qualifying evidence coverage over a tool trace."""
    if service is None:
        return None
    assert item is not None and support is not None
    assert item["service"] == service

    module = f"{service}/{item['module']}"
    required = {(f"{service}/{path}", line_no) for path, line_no in support}
    docs = {path for path, _ in required}
    assert docs and module not in docs

    source = {
        (f"{service}/{path}", line_no): text
        for path, body in item["files"].items()
        for line_no, text in enumerate(body.splitlines(), 1)
        if text.strip() and (path == item["module"] or (f"{service}/{path}", line_no) in required)
    }
    assert required <= source.keys()

    events: list[dict] = []
    seen: set[tuple[str, int]] = set()
    submitted = False

    for step in trace:
        if any(isinstance(x, dict) and x.get("submitted") is True for x in step["results"]):
            assert step["actions"] == [{"op": "submit"}]
            submitted = True
            break
        for k, (action, result) in enumerate(zip(step["actions"], step["results"]), 1):
            hits = set(_returned(action, result, source, module))
            if hits:
                seen.update(hits)
                events.append(
                    {
                        "turn": step["turn"],
                        "action": k,
                        "op": action["op"],
                        "lines": [list(pair) for pair in sorted(hits)],
                    }
                )

    reached = {path for path, _ in seen}
    return {
        "submitted": submitted,
        "any_doc": bool(seen & required),
        "all_docs": docs <= reached,
        "all_support": required <= seen,
        "code": module in reached,
        "any_file": bool(seen),
        "all_files": (docs | {module}) <= reached,
        "first_turn": events[0]["turn"] if events else None,
        "first_doc_turn": next(
            (e["turn"] for e in events if any(path in docs for path, _ in e["lines"])), None
        ),
        "support_lines_seen": len(seen & required),
        "support_lines_total": len(required),
        "events": events,
    }


def classify_pre_edit_timing(
    trace: list[dict],
    retrieval_info: dict | None,
    service: str | None,
    item: dict | None,
    support: list[tuple[str, int]] | None,
) -> dict | None:
    """Classify whether complete `all_files` coverage occurred strictly prior to the first `edit`."""
    if service is None or retrieval_info is None:
        return None
    assert item is not None and support is not None
    module = f"{service}/{item['module']}"
    docs = {f"{service}/{path}" for path, _ in support}
    needed_paths = docs | {module}

    first_edit_turn = None
    for step in trace:
        if any(act["op"] == "edit" for act in step["actions"]):
            first_edit_turn = step["turn"]
            break

    seen_paths: set[str] = set()
    all_files_turn = None
    first_code_turn = None
    for ev in sorted(retrieval_info["events"], key=lambda e: (e["turn"], e["action"])):
        ev_paths = {pair[0] for pair in ev["lines"]}
        if module in ev_paths and first_code_turn is None:
            first_code_turn = ev["turn"]
        seen_paths.update(ev_paths)
        if all_files_turn is None and needed_paths <= seen_paths:
            all_files_turn = ev["turn"]

    assert (all_files_turn is not None) == bool(retrieval_info["all_files"])

    if all_files_turn is None:
        bucket = "never_retrieved"
    elif first_edit_turn is None:
        bucket = "read_no_edit"
    elif all_files_turn < first_edit_turn:
        bucket = "read_before_edit"
    elif all_files_turn == first_edit_turn:
        bucket = "same_turn_as_edit"
    else:
        bucket = "read_after_edit"

    return {
        "first_edit_turn": first_edit_turn,
        "first_doc_turn": retrieval_info["first_doc_turn"],
        "first_code_turn": first_code_turn,
        "all_files_turn": all_files_turn,
        "all_files_timing": bucket,
    }
