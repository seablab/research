# Staged Prefix Fusion (`SPxF`)

**Andrew Seabrook** · v1.0 (`2026-12-18`) · DOI: [`10.5281/zenodo.25396207`](https://doi.org/10.5281/zenodo.25396207)  
**Web edition:** [lab.seabrook.co/research/staged-prefix-fusion/](https://lab.seabrook.co/research/staged-prefix-fusion/) · **1-Page Brief:** [BRIEF.md](BRIEF.md) ([web](https://lab.seabrook.co/research/staged-prefix-fusion/brief/)) · **Build Guide & Agent Spec:** [`../../spxf/`](../../spxf/) ([web](https://lab.seabrook.co/research/staged-prefix-fusion/guide/))

## Want to Build SPxF Into Your Own App?

Start with [`spxf/GUIDE.md`](../../spxf/GUIDE.md) ([formatted web guide](https://lab.seabrook.co/research/staged-prefix-fusion/guide/)), [`spxf/AGENT_PROMPT.md`](../../spxf/AGENT_PROMPT.md) (drop-in specification for coding agents), and the runnable starter app [`spxf/quickstart.py`](../../spxf/quickstart.py).

## Quick Start: Verify Runtime, Corpus & Gate D (`$0.00` Offline)

```sh
cd repro
python3 -B score.py                 # Loads bundled 19-bank RFC corpus, sums 1,216 receipts ($19.45), rebuilds Gate D SCORECARD from raw runs & blind verdicts
python3 -B test_repro.py            # Runs 6/6 SPxF runtime tests, 18 egress controls, raw-record tamper failing controls, replay dry-run, SHA256SUMS & privacy scan
python3 -B replay.py --dry-run      # Inspects bundled 19-bank corpus & Stage 1 local indexing over U01..U36 ($0.00; omit --dry-run for budgeted live replay)
python3 -B runtime/test_spxf_demo.py
```

See [`repro/README.md`](repro/README.md) for the three evidence levels and full contents.

## Files in This Folder

- [`BRIEF.md`](BRIEF.md): One-page forwardable technical brief.
- [`WHITEPAPER.md`](WHITEPAPER.md): Full v1.0 manuscript.
- [`Seabrook-2026-Paper2-Staged-Prefix-Fusion-v1.0.pdf`](Seabrook-2026-Paper2-Staged-Prefix-Fusion-v1.0.pdf): Byte-identical copy of the Zenodo deposited PDF.
- [`CITATION.cff`](CITATION.cff): Standard CFF 1.2.0 citation metadata linking companion papers.
- [`repro/`](repro/README.md): Self-contained stdlib reproduction bundle (`runtime/`, `gate_d/`, `data/`, `score.py`, `test_repro.py`, `SHA256SUMS`).

## Companion Papers & Live App

- [*The Inference Workspace*](../2026-12-inference-workspace/WHITEPAPER.md) ([`10.5281/zenodo.25335403`](https://doi.org/10.5281/zenodo.25335403))
- [*Answer Substitution in Multi-Agent Systems*](../2026-12-answer-substitution/WHITEPAPER.md) ([`10.5281/zenodo.25397729`](https://doi.org/10.5281/zenodo.25397729))
- **Live Application:** [`github.com/seablab/tornus`](https://github.com/seablab/tornus) ([lab.seabrook.co/tornus/](https://lab.seabrook.co/tornus/))
