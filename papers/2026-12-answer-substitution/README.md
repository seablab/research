# Paper III: Answer Substitution in Multi-Agent Systems

**Andrew Seabrook** · v1.0 (`2026-12-18`) · DOI: [`10.5281/zenodo.25397729`](https://doi.org/10.5281/zenodo.25397729)  
**Web edition:** [lab.seabrook.co/research/answer-substitution/](https://lab.seabrook.co/research/answer-substitution/) · **1-Page Brief:** [BRIEF.md](BRIEF.md) ([web](https://lab.seabrook.co/research/answer-substitution/brief/))

## Quick Start: Inspect & Reproduce (`$0.00` Offline)

```sh
cd repro
python3 -B score.py        # Verifies all 1,128/1,128 sessions (1,016 re-graded from scratch + 112 Sec 4.4 holdout)
python3 -B test_repro.py   # Runs failing controls, sandbox checks, zero-leakage, SHA256SUMS, and privacy scan
python3 -B replay.py --dry-run --arms B_opaque B_evidence_strict --limit 2
```

See [`repro/README.md`](repro/README.md) for the three evidence levels (offline re-scoring, fresh live API/local replay with budget caps, and independent outside reproduction) and [`repro/traces/README.md`](repro/traces/README.md) to browse five annotated execution traces directly on GitHub.

## Files in This Folder

- [`BRIEF.md`](BRIEF.md): One-page forwardable technical brief (problem, experiment, measured results, limitations, reproduction commands, next question).
- [`WHITEPAPER.md`](WHITEPAPER.md): Full v1.0 manuscript.
- [`Seabrook-2026-Paper3-Answer-Substitution-in-Multi-Agent-Systems-v1.0.pdf`](Seabrook-2026-Paper3-Answer-Substitution-in-Multi-Agent-Systems-v1.0.pdf): Byte-identical copy of the Zenodo deposited PDF.
- [`CITATION.cff`](CITATION.cff): Standard CFF 1.2.0 citation metadata linking companion Papers I and II.
- [`repro/`](repro/README.md): Self-contained Python 3.11+ stdlib reproduction bundle (`benchmark/`, `data/archived_sessions.jsonl.gz`, `traces/`, `oracle.py`, `retrieval.py`, `stats.py`, `score.py`, `harness.py`, `replay.py`, `test_repro.py`, `SHA256SUMS`).

## Companion Papers

- **Paper I:** [*The Inference Workspace*](../2026-12-inference-workspace/WHITEPAPER.md) ([`10.5281/zenodo.25335403`](https://doi.org/10.5281/zenodo.25335403))
- **Paper II:** [*Staged Prefix Fusion*](../2026-12-staged-prefix-fusion/WHITEPAPER.md) ([`10.5281/zenodo.25396207`](https://doi.org/10.5281/zenodo.25396207))
