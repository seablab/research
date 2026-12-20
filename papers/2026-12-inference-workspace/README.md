# Paper I: The Inference Workspace

**Andrew Seabrook** · v1.0 (`2026-12-18`) · DOI: [`10.5281/zenodo.25335403`](https://doi.org/10.5281/zenodo.25335403)  
**Web edition:** [lab.seabrook.co/research/inference-workspace/](https://lab.seabrook.co/research/inference-workspace/) · **1-Page Brief:** [BRIEF.md](BRIEF.md) ([web](https://lab.seabrook.co/research/inference-workspace/brief/))

## Quick Start: Verify & Probe (`$0.00` Offline)

```sh
cd repro
python3 -B score.py        # Verifies Equations 1-5, 3,219 Gate A GPU attempts, Gate B 132m trace, and cloud receipts
python3 -B test_repro.py   # Runs zero-lookahead causality failing controls, feasibility_v2 controls, SHA256SUMS, privacy scan
python3 -B spxf_probe.py --dry-run
```

See [`repro/README.md`](repro/README.md) for the three evidence levels and live probe instructions (`spxf_probe.py`).

## Files in This Folder

- [`BRIEF.md`](BRIEF.md): One-page forwardable technical brief.
- [`WHITEPAPER.md`](WHITEPAPER.md): Full v1.0 manuscript.
- [`Seabrook-2026-Paper1-The-Inference-Workspace-v1.0.pdf`](Seabrook-2026-Paper1-The-Inference-Workspace-v1.0.pdf): Byte-identical copy of the Zenodo deposited PDF.
- [`CITATION.cff`](CITATION.cff): Standard CFF 1.2.0 citation metadata linking companion Papers II and III.
- [`repro/`](repro/README.md): Self-contained stdlib verification bundle (`feasibility_v2.py`, `causal_controller.py`, `spxf_probe.py`, `score.py`, `test_repro.py`, `data/`, `SHA256SUMS`).

## Companion Papers

- **Paper II:** [*Staged Prefix Fusion*](../2026-12-staged-prefix-fusion/WHITEPAPER.md) ([`10.5281/zenodo.25396207`](https://doi.org/10.5281/zenodo.25396207))
- **Paper III:** [*Answer Substitution in Multi-Agent Systems*](../2026-12-answer-substitution/WHITEPAPER.md) ([`10.5281/zenodo.25397729`](https://doi.org/10.5281/zenodo.25397729))
