"""Credible Hybrid RAG engine for Study 2 (BM25 + optional dense neural embeddings via fastembed + RRF fusion).

The public scorer/replay bundle remains 100% zero-dependency by storing retrieved chunk indices and
provenance in JSONL. At benchmark runtime, Hybrid RAG uses:
  1. BM25 (k1=1.5, b=0.75) over repository-aware chunks (~600 tokens with 80-token overlap)
  2. Dense neural embeddings (`BAAI/bge-small-en-v1.5` via fastembed in local `.venv`)
  3. Reciprocal Rank Fusion (RRF, k=60) combining dense + lexical rankings
Pure BM25 mode is also exposed as an explicit ablation baseline.
"""
import collections
import json
import math
import os
import re
import subprocess
import tempfile
import time


WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")

# Standard English stopword list so verbose natural-language audit queries do not drown rare identifiers in BM25.
STOPWORDS = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during", "each", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how", "if", "in",
    "into", "is", "it", "its", "just", "may", "might", "more", "most", "must", "no", "nor", "not",
    "now", "of", "off", "on", "once", "only", "or", "other", "our", "out", "over", "own", "rather",
    "same", "shall", "she", "should", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your",
})


def chunk_document(text: str, *, chunk_chars: int = 2400, overlap_chars: int = 320) -> list[dict]:
    """Split a long repository/commit corpus into overlapping chunks preserving line boundaries."""
    chunks = []
    n = len(text)
    pos = 0
    cid = 0
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            nl = text.rfind("\n", pos + int(chunk_chars * 0.7), end)
            if nl > pos:
                end = nl + 1
        body = text[pos:end]
        chunks.append({
            "chunk_id": cid,
            "start_char": pos,
            "end_char": end,
            "depth_frac": round(pos / max(1, n), 4),
            "text": body,
        })
        cid += 1
        if end >= n:
            break
        pos = max(pos + 1, end - overlap_chars)
    return chunks


def chunk_document_bge_tokens(
    text: str,
    *,
    venv_python: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
    max_wordpieces: int = 384,
    overlap_wordpieces: int = 64,
    hard_limit: int = 510,
    cache_path: str | None = None,
) -> tuple[list[dict], dict]:
    """Token-aware chunking verified directly against the dense encoder's exact wordpiece tokenizer.

    Guarantees:
      - 0 chunks exceed `hard_limit` (510 content wordpieces for BAAI/bge-small-en-v1.5, leaving room for [CLS]/[SEP])
      - 100.0% character coverage across the entire document (zero unencoded tail characters!)
      - Preserves line boundaries wherever possible while splitting long single lines cleanly by wordpiece offsets.
    """
    import hashlib as _hashlib

    text_sha = _hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    if cache_path and os.path.exists(cache_path):
        cached = json.load(open(cache_path, "r", encoding="utf-8"))
        st = cached.get("stats") or {}
        if (
            st.get("text_sha256") == text_sha
            and st.get("model_name") == model_name
            and st.get("max_wordpieces_target") == max_wordpieces
            and st.get("overlap_wordpieces") == overlap_wordpieces
            and st.get("n_over_hard_limit") == 0
        ):
            return cached["chunks"], st

    script = r"""
import json, sys, time
from fastembed import TextEmbedding

text_path, out_path, model_name, max_wp, ov_wp, hard_lim, text_sha = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
)
text = open(text_path, "r", encoding="utf-8").read()
n = len(text)

t0 = time.monotonic()
emb = TextEmbedding(model_name=model_name)
tok = emb.model.tokenizer
tok.no_truncation()

# Split into lines with exact (start_char, end_char, wp_len)
lines = []
pos = 0
for raw_line in text.splitlines(keepends=True):
    end = pos + len(raw_line)
    enc = tok.encode(raw_line, add_special_tokens=False)
    wlen = len(enc.ids)
    if wlen <= max_wp:
        lines.append((pos, end, wlen))
    else:
        # Sub-split an extra-long single line using exact token char offsets!
        offs = enc.offsets
        step = max(1, max_wp - ov_wp)
        i = 0
        while i < len(offs):
            j = min(len(offs), i + max_wp)
            s_c = pos + offs[i][0] if i > 0 else pos
            e_c = (pos + offs[j - 1][1]) if j < len(offs) else end
            if e_c <= s_c:
                e_c = min(end, s_c + 64)
            lines.append((s_c, e_c, j - i))
            if j >= len(offs):
                break
            i += step
    pos = end

# Greedily pack lines up to max_wp with overlap_wordpieces rollback
chunks = []
i = 0
cid = 0
while i < len(lines):
    s_char = lines[i][0]
    e_char = lines[i][1]
    wp_sum = lines[i][2]
    j = i + 1
    while j < len(lines) and (wp_sum + lines[j][2]) <= max_wp:
        e_char = lines[j][1]
        wp_sum += lines[j][2]
        j += 1
    # Verify exact combined chunk wordpiece count against the real tokenizer (handles boundary merges!)
    body = text[s_char:e_char]
    actual_wp = len(tok.encode(body, add_special_tokens=False).ids)
    while actual_wp > hard_lim and j > i + 1:
        j -= 1
        e_char = lines[j - 1][1]
        body = text[s_char:e_char]
        actual_wp = len(tok.encode(body, add_special_tokens=False).ids)
    if actual_wp > hard_lim:
        # Fallback char bisection guaranteed to stay <= hard_lim
        lo, hi = s_char + 1, e_char
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(tok.encode(text[s_char:mid], add_special_tokens=False).ids) <= max_wp:
                lo = mid
            else:
                hi = mid - 1
        e_char = lo
        body = text[s_char:e_char]
        actual_wp = len(tok.encode(body, add_special_tokens=False).ids)
        # Re-insert remaining tail into lines right after i
        if e_char < lines[i][1]:
            rem_wp = len(tok.encode(text[e_char:lines[i][1]], add_special_tokens=False).ids)
            lines.insert(i + 1, (e_char, lines[i][1], rem_wp))
            j = i + 1
    chunks.append({
        "chunk_id": cid,
        "start_char": s_char,
        "end_char": e_char,
        "depth_frac": round(s_char / max(1, n), 4),
        "wordpieces": actual_wp,
        "text": body,
    })
    cid += 1
    if j >= len(lines):
        break
    # Walk back by overlap_wordpieces (always advancing by at least 1 line)
    ov = 0
    next_i = j
    while next_i - 1 > i and (ov + lines[next_i - 1][2]) <= ov_wp:
        next_i -= 1
        ov += lines[next_i][2]
    i = max(i + 1, next_i)

# Independent verification pass over all generated chunks
wps = [c["wordpieces"] for c in chunks]
over = [c["chunk_id"] for c in chunks if c["wordpieces"] > hard_lim]
# Verify 100% character coverage via interval merge
merged_cov = 0
cur_s, cur_e = None, None
for c in sorted(chunks, key=lambda x: (x["start_char"], x["end_char"])):
    s, e = c["start_char"], c["end_char"]
    if cur_s is None:
        cur_s, cur_e = s, e
    elif s <= cur_e:
        cur_e = max(cur_e, e)
    else:
        merged_cov += (cur_e - cur_s)
        cur_s, cur_e = s, e
if cur_s is not None:
    merged_cov += (cur_e - cur_s)

wps_sorted = sorted(wps)
stats = {
    "model_name": model_name,
    "text_sha256": text_sha,
    "text_chars": n,
    "max_wordpieces_target": max_wp,
    "overlap_wordpieces": ov_wp,
    "hard_limit": hard_lim,
    "n_chunks": len(chunks),
    "max_wordpieces_observed": max(wps) if wps else 0,
    "mean_wordpieces": round(sum(wps) / max(1, len(wps)), 1),
    "p95_wordpieces": wps_sorted[min(len(wps_sorted) - 1, int(0.95 * len(wps_sorted)))] if wps_sorted else 0,
    "n_over_hard_limit": len(over),
    "coverage_frac": round(merged_cov / max(1, n), 6),
    "chunk_elapsed_s": round(time.monotonic() - t0, 3),
}
assert stats["n_over_hard_limit"] == 0, f"BGE truncation violation: {stats}"
assert stats["coverage_frac"] >= 0.999999, f"Incomplete corpus coverage: {stats}"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"stats": stats, "chunks": chunks}, f)
"""
    with tempfile.TemporaryDirectory() as tmp:
        t_path = os.path.join(tmp, "doc.txt")
        o_path = os.path.join(tmp, "chunks.json")
        with open(t_path, "w", encoding="utf-8") as f:
            f.write(text)
        subprocess.check_call([
            venv_python, "-c", script, t_path, o_path, model_name,
            str(max_wordpieces), str(overlap_wordpieces), str(hard_limit), text_sha,
        ])
        with open(o_path, "r", encoding="utf-8") as f:
            res = json.load(f)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(res, f)
    return res["chunks"], res["stats"]


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.N = len(chunks)
        self.doc_lens = []
        self.df = collections.Counter()
        self.postings = collections.defaultdict(list)  # term -> list[(doc_idx, tf)]
        for idx, ch in enumerate(chunks):
            toks = [w.lower() for w in WORD_RE.findall(ch["text"]) if w.lower() not in STOPWORDS]
            self.doc_lens.append(len(toks))
            tf = collections.Counter(toks)
            for term, freq in tf.items():
                self.df[term] += 1
                self.postings[term].append((idx, freq))
        self.avgdl = (sum(self.doc_lens) / self.N) if self.N else 1.0

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        q_terms = [w.lower() for w in WORD_RE.findall(query) if w.lower() not in STOPWORDS]
        scores = collections.defaultdict(float)
        for term in set(q_terms):
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0) / denom)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def compute_dense_rankings_via_venv(
    chunks: list[dict],
    queries: dict[str, str],
    *,
    venv_python: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
    top_k: int = 60,
    cache_path: str | None = None,
) -> tuple[dict[str, list[tuple[int, float]]], dict]:
    """Run dense neural embedding indexing + cosine search inside `.venv` (`fastembed` + `numpy`)."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("n_chunks") == len(chunks) and set(cached.get("rankings", {})) >= set(queries):
            return {q: [(int(i), float(s)) for i, s in cached["rankings"][q]] for q in queries}, cached.get("timing", {})

    script = r"""
import json, sys, time
import numpy as np
from fastembed import TextEmbedding

inp_path, out_path, model_name, top_k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
with open(inp_path, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = data["chunks"]
queries = data["queries"]
t0 = time.monotonic()
emb = TextEmbedding(model_name=model_name, threads=8)
t_load = time.monotonic() - t0

t1 = time.monotonic()
doc_vecs = np.vstack(list(emb.embed(texts, batch_size=128))).astype(np.float32)
doc_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12
doc_vecs = doc_vecs / doc_norms
t_index = time.monotonic() - t1

t2 = time.monotonic()
q_ids = list(queries.keys())
q_texts = [queries[k] for k in q_ids]
q_vecs = np.vstack(list(emb.embed(q_texts, batch_size=32))).astype(np.float32)
q_vecs = q_vecs / (np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-12)
sims = q_vecs @ doc_vecs.T

rankings = {}
k_eff = min(top_k, len(texts))
for qi, qid in enumerate(q_ids):
    row = sims[qi]
    top_idx = np.argpartition(-row, k_eff - 1)[:k_eff]
    top_idx = top_idx[np.argsort(-row[top_idx])]
    rankings[qid] = [[int(i), round(float(row[i]), 5)] for i in top_idx]
t_query = time.monotonic() - t2

out = {
    "model_name": model_name,
    "n_chunks": len(texts),
    "rankings": rankings,
    "timing": {
        "model_load_s": round(t_load, 3),
        "index_embed_s": round(t_index, 3),
        "query_search_s": round(t_query, 3),
        "per_query_ms": round(1000.0 * t_query / max(1, len(q_ids)), 2),
    },
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f)
"""
    with tempfile.TemporaryDirectory() as tmp:
        inp_p = os.path.join(tmp, "in.json")
        out_p = os.path.join(tmp, "out.json")
        with open(inp_p, "w", encoding="utf-8") as f:
            json.dump({"chunks": [c["text"] for c in chunks], "queries": queries}, f)
        subprocess.check_call([venv_python, "-c", script, inp_p, out_p, model_name, str(top_k)])
        with open(out_p, "r", encoding="utf-8") as f:
            res = json.load(f)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(res, f)
    rankings = {q: [(int(i), float(s)) for i, s in res["rankings"][q]] for q in queries}
    return rankings, res["timing"]


def rrf_fuse(ranked_lists: list[list[tuple[int, float]]], *, k: int = 60, top_k: int = 20) -> list[tuple[int, float]]:
    scores = collections.defaultdict(float)
    for rlist in ranked_lists:
        for rank, (doc_idx, _) in enumerate(rlist, 1):
            scores[doc_idx] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


def ensure_dense_doc_vectors(
    chunks: list[dict],
    *,
    venv_python: str,
    npy_path: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> dict:
    """Embed corpus chunks once and persist L2-normalized float32 matrix to `.npy` for fast dynamic queries."""
    meta_path = npy_path + ".meta.json"
    if os.path.exists(npy_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        if meta.get("n_chunks") == len(chunks) and meta.get("model_name") == model_name:
            return meta

    script = r"""
import json, os, sys, time
import numpy as np
from fastembed import TextEmbedding

inp_path, npy_path, meta_path, model_name = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
texts = json.load(open(inp_path, "r", encoding="utf-8"))
t0 = time.monotonic()
emb = TextEmbedding(model_name=model_name, threads=8)
t_load = time.monotonic() - t0
t1 = time.monotonic()
vecs = np.vstack(list(emb.embed(texts, batch_size=128))).astype(np.float32)
vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
t_embed = time.monotonic() - t1
os.makedirs(os.path.dirname(npy_path), exist_ok=True)
np.save(npy_path, vecs)
meta = {
    "model_name": model_name,
    "n_chunks": len(texts),
    "dim": int(vecs.shape[1]),
    "model_load_s": round(t_load, 3),
    "index_embed_s": round(t_embed, 3),
}
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(json.dumps(meta))
"""
    with tempfile.TemporaryDirectory() as tmp:
        inp_p = os.path.join(tmp, "chunks.json")
        with open(inp_p, "w", encoding="utf-8") as f:
            json.dump([c["text"] for c in chunks], f)
        subprocess.check_call([venv_python, "-c", script, inp_p, npy_path, meta_path, model_name])
    return json.load(open(meta_path, "r", encoding="utf-8"))


class LiveDenseSearcher:
    """Persistent `.venv` subprocess holding `TextEmbedding` + `.npy` matrix for ~15ms dynamic dense queries."""

    def __init__(self, *, venv_python: str, npy_path: str, model_name: str = "BAAI/bge-small-en-v1.5"):
        worker = r"""
import json, sys, time
import numpy as np
from fastembed import TextEmbedding

npy_path, model_name = sys.argv[1], sys.argv[2]
doc_vecs = np.load(npy_path)
emb = TextEmbedding(model_name=model_name, threads=8)
sys.stdout.write(json.dumps({"ready": True, "n_chunks": int(doc_vecs.shape[0])}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    queries = req["queries"]
    top_k = int(req.get("top_k", 60))
    t0 = time.monotonic()
    q_vecs = np.vstack(list(emb.embed(queries, batch_size=16))).astype(np.float32)
    q_vecs = q_vecs / (np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-12)
    sims = q_vecs @ doc_vecs.T
    k_eff = min(top_k, doc_vecs.shape[0])
    out_lists = []
    for qi in range(len(queries)):
        row = sims[qi]
        top_idx = np.argpartition(-row, k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        out_lists.append([[int(i), round(float(row[i]), 5)] for i in top_idx])
    ms = round((time.monotonic() - t0) * 1000.0, 2)
    sys.stdout.write(json.dumps({"rankings": out_lists, "elapsed_ms": ms}) + "\n")
    sys.stdout.flush()
"""
        self._proc = subprocess.Popen(
            [venv_python, "-u", "-c", worker, npy_path, model_name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("LiveDenseSearcher worker failed to start")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"LiveDenseSearcher unexpected init: {info}")

    def search_many(self, queries: list[str], top_k: int = 60) -> tuple[list[list[tuple[int, float]]], float]:
        if not queries:
            return [], 0.0
        self._proc.stdin.write(json.dumps({"queries": queries, "top_k": top_k}) + "\n")
        self._proc.stdin.flush()
        resp = json.loads(self._proc.stdout.readline())
        rankings = [[(int(i), float(s)) for i, s in rlist] for rlist in resp["rankings"]]
        return rankings, float(resp["elapsed_ms"])

    def close(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()

