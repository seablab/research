# Implementing Staged Prefix Fusion (`SPxF`)

Practical engineering guide, coding-agent architecture spec, and runnable Python starter app for building **Staged Prefix Fusion (`SPxF`)** into real applications over unmodified OpenAI-compatible cloud APIs or local inference servers (`vLLM`, `SGLang`, `llama-server`).

- **Formatted Web Guide:** [lab.seabrook.co/research/staged-prefix-fusion/guide/](https://lab.seabrook.co/research/staged-prefix-fusion/guide/)
- **Companion Papers:** [The Inference Workspace](https://lab.seabrook.co/research/inference-workspace/) · [Staged Prefix Fusion](https://lab.seabrook.co/research/staged-prefix-fusion/) · [Answer Substitution in Multi-Agent Systems](https://lab.seabrook.co/research/answer-substitution/)
- **Live Reference Application:** [github.com/seablab/tornus](https://github.com/seablab/tornus)

---

## Point Your Coding Agent Here

If you want a coding agent (Claude Code, Codex, Cursor, Windsurf, Antigravity, etc.) to evaluate whether SPxF fits your repository and architect or implement it cleanly:

```text
Read https://github.com/seablab/research/blob/main/spxf/GUIDE.md,
https://github.com/seablab/research/blob/main/spxf/AGENT_PROMPT.md, and
https://github.com/seablab/research/blob/main/spxf/quickstart.py.
Audit this repository against the Go/No-Go decision matrix first. If SPxF fits,
propose the bank layout, cascade stages, handoff contract, and required failing-control
tests before modifying code.
```

---

## What Is in This Folder

| File | Audience | What It Gives You |
| :--- | :--- | :--- |
| [`GUIDE.md`](GUIDE.md) | Engineers & Agents | Full end-to-end engineering blueprint: Go/No-Go gate, capacity sizing (*The Inference Workspace*), bank packing & provider adapters, 5-stage cascade & 4 topologies (*Staged Prefix Fusion*), inline-provenance vs. egress-guarded handoffs (*Staged Prefix Fusion* & *Answer Substitution*), 5-check causal commit guards, production hardening checklist, and acceptance tests. |
| [`AGENT_PROMPT.md`](AGENT_PROMPT.md) | Coding Agents | Structured implementation specification: codebase discovery checklist, exact JSON handoff schemas, mandatory invariant list, and the 8 automated failing-control tests an agent must pass before finishing. |
| [`quickstart.py`](quickstart.py) | Builders | Minimal, zero-dependency runnable Python 3.11+ starter app wiring the repo's verbatim [`spxf_runtime.py`](../papers/2026-12-staged-prefix-fusion/repro/runtime/spxf_runtime.py) and [`causal_controller.py`](../papers/2026-12-inference-workspace/repro/causal_controller.py) across Stages 1, 3A, 4, and 5, inline-provenance quote checking, single-bank `EPOCH` rebasing, and `local_private -> cloud` egress guarding. Runs at `$0.00` offline by default or `--live` against any OpenAI-compatible / local `vLLM` server. |
| [`test_quickstart.py`](test_quickstart.py) | Verification | Offline `$0.00` positive and failing-control tests covering every path in `quickstart.py`. |

---

## Run the Starter App Right Now (`$0.00` Offline, Python 3.11+ Stdlib Only)

```sh
git clone https://github.com/seablab/research.git
cd research/spxf
python3 -B quickstart.py          # Runs full end-to-end SPxF lifecycle against local prefix-cache simulator ($0.00)
python3 -B test_quickstart.py     # Verifies all 8 integration invariants and failing controls ($0.00)
```

Before deploying against a live cloud API or local GPU server, measure your target endpoint's actual caching layout, TTL, and cached-read rate-limit behavior first:

```sh
cd ../papers/2026-12-inference-workspace/repro
python3 -B spxf_probe.py --dry-run
```

---

## Quick Go / No-Go Check

Do not add warm prefix banks when simpler local tooling wins:

- **Use plain search / local Python (`0` warm banks)** for one-off queries, symbol-named bug lookups in a repository, exact tabular aggregations, or boilerplate-heavy templated monorepos (plain Grep+BM25 beat SPxF by `46.45x` cost on sparse needles; plain Python + search won by `6.5x` cost on a `7.2M`-token templated monorepo).
- **Use SPxF** when your app runs recurring queries over megabytes of unindexed prose/docs/standards, crosses provider pricing cliffs (`>272K` retroactive `2x` tiers), pairs a mutable working session with large stable reference material (`frozen` + `mutable-tail`), or needs `5x–11x` effective warm workspace expansion on a local GPU (`--enable-prefix-caching --kv-cache-dtype fp8`).

See [`GUIDE.md`](GUIDE.md) for the complete architecture specification.
