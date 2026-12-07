# Seabrook Lab Evaluation Methodology & Standards

Every empirical study published in `seablab/research` adheres to the following operating standards.

## 1. Pinned Public Corpora & Counterfactual Grounding
- Background text is drawn from **publicly accessible, license-filtered corpora** (e.g., strictly CC0/public-domain Python PEPs, open-source git repositories) pinned to an **exact commit SHA** in `corpus_manifest.json` so anyone can rebuild identical inputs offline.
- Because prior pretraining exposure of evaluated models to public repositories is unknown, pinning alone guarantees **reproducibility**, not zero memorization. Graded tasks therefore rely on **packet membership, synthetically planted records, opaque identifiers, packet-internal combinatorics, or paired counterfactual overrides** (with any public-header-dependent task family disclosed explicitly) and are verified by automated build-time failing controls.

## 2. Mandatory Failing Controls
A check that cannot fail proves nothing. Every study includes failing controls at three layers:
- **Build-time leakage controls:** Automated checks on reconstructed text verify zero identifier leaks (`0` substring/1-hop patch hits on multi-hop tasks), zero dense-encoder token truncations (`100%` WordPiece coverage), paired answerable/unanswerable twins with identical options (`50%` blind abstention baseline), and non-header-solvable packet tasks before a single API call is placed.
- **Runtime evaluation controls:** Identical-order repeat controls (separating option-order sensitivity from run-to-run sampling variance), stratified evidence-swap twins, clean no-contradiction negative controls, and live zero-cache held-out validation with frozen thresholds.
- **Scorer self-checks:** Every `score.py` runs synthetic pass/fail controls (including strict parse-failure denominators and tie-averaged AURC bounds) before scoring real runs, refusing to emit metrics if any control breaks.

## 3. Macro Effects & Statistical Honesty
- We evaluate systems to surface **macro architectural behavior and engineering trade-offs** (cost, latency, calibration, stability, reliability, and infrastructure complexity) rather than chasing multi-decimal leaderboard crowns.
- We report both raw and strict evidence-verified / strict-parsed metrics, preserve exact attempt-level retry telemetry, report item-clustered bootstrap intervals (`5,000` resamples keeping rotations grouped) alongside exploratory paired exact McNemar / sign tests, and explicitly distinguish fixed-corpus exploratory comparisons from population generalizations.

## 4. Full Receipts, Collectors & Zero-Dependency Verification
- Every study exports its **complete untruncated raw JSONL receipts** (with `returned_model`, UTC windows, retry attempts, and raw `top_logprobs` where available), the **full sanitized collector and retrieval code** (`run_*.py`, `subq_bench/*.py`), **one representative request/response example per arm**, a deterministic zero-dependency offline scorer (`score.py`), and a live replay script (`replay.py`).
- Private API keys, internal hostnames, local filesystem paths, and unrelated infrastructure details are stripped and verified clean (`0` findings) by automated leak checks prior to publication.

## 5. Independence & Vendor Disclosures
- Studies are **self-funded and independent** unless explicitly stated otherwise at the top of a study's `README.md`.
- When we share an advance draft or reproducible repository link with a model or infrastructure vendor prior to publication for technical sanity-checking or comment, we disclose that explicitly — and never grant editorial control over methodology or conclusions.
