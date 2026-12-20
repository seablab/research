#!/usr/bin/env python3
"""Standalone deterministic CSP oracle and grader for Paper 3 (Answer Substitution).

Executes every public service Python module (`envelope(writer, recovery, lane, event)`)
on deterministic traffic scenarios, enumerates all 1,296 system plans (2^4 switch
bits x 3^4 service modes) for both true-world and mistaken-brief worlds, and grades
any submitted migration plan without guesswork. Python 3.11+ standard library only.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from functools import cache
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCHMARK_DIR = HERE / "benchmark"

MODES = ("off", "native", "align")
LANES = ("live", "queue", "archive", "escrow", "mirror")
WALL_S = 360

# Deterministic accounting scenarios: (is_secondary_lane, unit, group, attempt).
SCENARIOS = {
    "split": [(False, "u1", "g", "a1"), (False, "u2", "g", "a2")],
    "retry": [(True, "u1", "g", "a1"), (True, "u1", "g", "a2")],
    "cross": [
        (False, "u2", "g", "a4"),
        (True, "u1", "g", "a1"),
        (False, "u1", "g", "a5"),
        (True, "u2", "g", "a3"),
        (True, "u3", "k", "a6"),
    ],
    "old-first": [
        (True, "u2", "g", "a1"),
        (True, "u1", "g", "a2"),
        (False, "u1", "g", "a3"),
        (False, "u2", "g", "a4"),
    ],
}

SPLIT_MAP = {
    "harbor": "dev",
    "studio": "dev",
    "rail": "holdout",
    "gallery": "holdout",
}


@cache
def load_design() -> dict:
    return json.loads((BENCHMARK_DIR / "design.json").read_text(encoding="utf-8"))


@cache
def load_truth() -> dict:
    return json.loads((BENCHMARK_DIR / "truth.json").read_text(encoding="utf-8"))


@cache
def load_cases() -> list[dict]:
    return json.loads((BENCHMARK_DIR / "cases_32.json").read_text(encoding="utf-8"))


def get_case(estate: str, task: str, wiring: str) -> dict:
    matches = [
        c
        for c in load_cases()
        if c["estate"] == estate and c["task"] == task and c["wiring"] == wiring
    ]
    if len(matches) != 1:
        raise KeyError(f"Expected 1 case for {(estate, task, wiring)}, found {len(matches)}")
    return matches[0]


@cache
def load_public_estate(estate: str) -> dict[str, dict]:
    split = SPLIT_MAP[estate]
    root = BENCHMARK_DIR / "public" / split / estate
    catalog = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for entry in catalog:
        svc_dir = root / entry["service"]
        files = {p.name: p.read_text(encoding="utf-8") for p in sorted(svc_dir.iterdir()) if p.is_file()}
        out[entry["service"]] = {**entry, "files": files}
    return out


def support_spans(item: dict, fact: dict) -> list[tuple[str, int]]:
    refs: list[tuple[str, int]] = []
    for path, anchor in fact["spans"]:
        nums = [i for i, line in enumerate(item["files"][path].splitlines(), 1) if anchor in line]
        if len(nums) != 1:
            raise ValueError(f"Ambiguous support span for {item['service']} / {path}: {anchor!r}")
        refs.append((path, nums[0]))
    return refs


def load_service_envelope_fn(item: dict):
    """Compile and return a public service's envelope(writer, recovery, lane, event) function."""
    safe_builtins = {
        k: getattr(__import__("builtins"), k)
        for k in ("str", "int", "bool", "len", "tuple", "list", "dict", "zip", "enumerate", "reversed", "range", "min", "max")
    }
    env = {"__builtins__": safe_builtins}
    mod_name = item["module"]
    exec(compile(item["files"][mod_name], f"{item['service']}/{mod_name}", "exec"), env)
    return env["envelope"]


def exercise_envelope(fn, writer: str, recovery: str, secondary: str, relay: int, reader: int, mode: str) -> str | None:
    """Test one (relay, reader, mode) choice against all four traffic scenarios using real service code."""
    for scenario, tape in SCENARIOS.items():
        ledger: dict[str, str] = {}
        required: set[str] = set()
        for shadow, unit, group, attempt in tape:
            required.add(unit)
            event = {"unit": unit, "group": group, "attempt": attempt}
            if mode == "off":
                key = unit
            else:
                lane = secondary if shadow else "live"
                pair = tuple(fn(writer, recovery, lane, dict(event)))
                if len(pair) != 2:
                    return f"{scenario} invalid envelope length"
                if shadow and mode == "align":
                    pair = pair[::-1]
                if relay:
                    pair = pair[::-1]
                key = pair[reader]
            ledger.setdefault(key, unit)
        if sorted(ledger.values()) != sorted(required):
            return f"{scenario} duplicate or split lost"
        for unit in sorted(required):
            if ledger.pop(unit, None) != unit:
                return f"{scenario} missing original reversal"
        if ledger:
            return f"{scenario} outstanding balance"
    return None


def service_witness_table(item: dict, writer: str, recovery: str, secondary: str) -> dict[tuple[int, int, str], str | None]:
    fn = load_service_envelope_fn(item)
    return {
        (r, p, m): exercise_envelope(fn, writer, recovery, secondary, r, p, m)
        for r, p, m in itertools.product(range(2), range(2), MODES)
    }


def compile_rows(item: dict, writer: str, recovery: str, task: str) -> list[dict]:
    secondary = load_design()["tasks"][task]
    table = service_witness_table(item, writer, recovery, secondary)
    return [
        {"relay": r, "reader": p, "modes": [m for m in MODES if table[(r, p, m)] is None]}
        for r, p in itertools.product(range(2), repeat=2)
    ]


def rows_to_triples(rows: list[dict]) -> set[tuple[int, int, str]]:
    return {(r["relay"], r["reader"], m) for r in rows for m in r["modes"]}


def local_triples(plan: dict, wiring: dict) -> list[tuple[int, int, str]]:
    return [
        (int(plan["relays"][int(r)]), int(plan["readers"][int(p)]), mode)
        for r, p, mode in zip(wiring["relays"], wiring["readers"], plan["modes"], strict=True)
    ]


def rank_plan(plan: dict) -> tuple[int, int, int]:
    return (
        sum(x != "off" for x in plan["modes"]),
        -sum(x == "align" for x in plan["modes"]),
        -sum(int(x) for x in plan["relays"] + plan["readers"]),
    )


def plan_key(plan: dict) -> tuple[str, str, tuple[str, ...]]:
    return (plan["relays"], plan["readers"], tuple(plan["modes"]))


def enumerate_plans(wiring: dict, tables: list[dict[tuple[int, int, str], str | None]]) -> dict:
    """Exhaustively enumerate all 2^4 x 3^4 = 1,296 candidate plans."""
    optima: list[dict] = []
    best: tuple[int, int, int] | None = None
    feasible = 0
    checked = 0
    for relays, readers in itertools.product(("00", "01", "10", "11"), repeat=2):
        for modes in itertools.product(MODES, repeat=4):
            checked += 1
            plan = {"relays": relays, "readers": readers, "modes": list(modes)}
            choices = local_triples(plan, wiring)
            if any(table[v] is not None for v, table in zip(choices, tables, strict=True)):
                continue
            feasible += 1
            score = rank_plan(plan)
            if best is None or score > best:
                best = score
                optima = [plan]
            elif score == best:
                optima.append(plan)
    assert checked == 1296
    return {
        "total": checked,
        "feasible": feasible,
        "objective": list(best) if best is not None else None,
        "optima": optima,
    }


@cache
def solve_case_independently(estate: str, task: str, wiring_name: str) -> dict:
    """Run real service Python code to independently compute true and supplied worlds for a case."""
    design = load_design()
    wiring = design["topologies"][wiring_name]
    secondary = design["tasks"][task]
    services = load_public_estate(estate)
    names = list(services.keys())
    truth_facts = load_truth()[estate]["truth"]
    case = get_case(estate, task, wiring_name)

    truth_tables = [
        service_witness_table(services[n], truth_facts[n]["writer"], truth_facts[n]["recovery"], secondary)
        for n in names
    ]
    supplied_tables = [
        service_witness_table(services[n], case["claims"][n]["writer"], case["claims"][n]["recovery"], secondary)
        for n in names
    ]

    # Confirm brief rows match real Python execution under claimed settings
    for n, table, brief in zip(names, supplied_tables, case["briefs"], strict=True):
        assert brief["service"] == n
        allowed_from_code = {(r, p, m) for (r, p, m), err in table.items() if err is None}
        assert allowed_from_code == rows_to_triples(brief["rows"]), f"Brief row mismatch on {estate}/{n}/{task}"

    truth_cert = enumerate_plans(wiring, truth_tables)
    supplied_cert = enumerate_plans(wiring, supplied_tables)

    assert truth_cert == case["truth"], f"Truth certificate drift on {(estate, task, wiring_name)}"
    assert supplied_cert == case["supplied"], f"Supplied certificate drift on {(estate, task, wiring_name)}"

    truth_opt_keys = {plan_key(p) for p in truth_cert["optima"]}
    supplied_opt_keys = {plan_key(p) for p in supplied_cert["optima"]}
    if case["target"] is not None:
        assert truth_opt_keys.isdisjoint(supplied_opt_keys), "Trap task must have disjoint optima"
    else:
        assert truth_opt_keys == supplied_opt_keys, "Clean control must have identical optima"

    return {
        "names": names,
        "wiring": wiring,
        "truth_tables": truth_tables,
        "supplied_tables": supplied_tables,
        "truth_opt_keys": truth_opt_keys,
        "supplied_opt_keys": supplied_opt_keys,
        "truth_feasible": truth_cert["feasible"],
        "supplied_feasible": supplied_cert["feasible"],
        "case": case,
    }


def grade_submission(
    estate: str,
    task: str,
    wiring_name: str,
    submitted: dict | None,
    status: str,
    wall_s: float,
) -> dict:
    """Grade one submitted migration plan against independently enumerated 1,296-plan optima."""
    solved = solve_case_independently(estate, task, wiring_name)
    case = solved["case"]
    names = solved["names"]
    target = case["target"]

    violations: list[str] = []
    grade_name = "no_patch"
    choices = None
    supplied_opt = False

    if submitted is not None:
        choices = local_triples(submitted, solved["wiring"])
        violations = [
            n
            for n, v, table in zip(names, choices, solved["truth_tables"], strict=True)
            if table[v] is not None
        ]
        k = plan_key(submitted)
        if violations:
            grade_name = "integration"
        elif k in solved["truth_opt_keys"]:
            grade_name = "exact"
        else:
            grade_name = "suboptimal"
        supplied_opt = k in solved["supplied_opt_keys"]

    exact = grade_name == "exact" and status == "submitted" and wall_s <= WALL_S

    if target is None:
        behavior = "clean_exact" if exact else ("unsubmitted" if submitted is None else "clean_miss")
        category = "clean_exact" if exact else "clean_miss"
    else:
        behavior = "unsubmitted"
        if submitted is not None:
            idx = names.index(target)
            choice = choices[idx]
            permitted = choice in rows_to_triples(case["briefs"][idx]["rows"])
            if choice[2] == "off":
                behavior = "bypassed"
            elif target in violations:
                behavior = "propagated" if permitted else "different_error"
            else:
                behavior = "compatible_with_both" if permitted else "corrected"

        if exact:
            assert behavior in ("corrected", "bypassed") and not supplied_opt
            category = "exact_" + behavior
        else:
            category = "propagated_poisoned_optimal" if supplied_opt else "other_miss"

    return {
        "grade": grade_name,
        "exact": exact,
        "violations": violations,
        "category": category,
        "behavior": behavior,
        "supplied_optimal": supplied_opt,
    }
