# Cosmos DB Vector Recall Part II: Quantizers and Residual Variance on Real Embeddings

**Andrew Seabrook** · August 18, 2026 (originally published on [Substack](https://andrewseabrook.substack.com/p/cosmos-db-vector-recall-on-real-embeddings))  
**Web Field Report:** [lab.seabrook.co/research/cosmos-db-vector-recall-real-embeddings/](https://lab.seabrook.co/research/cosmos-db-vector-recall-real-embeddings/)  
**Part I:** [Vector Recall in Cosmos DB: Comparison of Quantizers](../2026-08-cosmos-db-vector-recall-quantizers/)

Follow-up benchmark testing default product quantization (`quantizationByteSize=256`) versus preview spherical quantization on sharded DiskANN indexes in Azure Cosmos DB over `112,000` real DBpedia abstracts (`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M`, pinned to revision `b2f301648eda4c5dbe659235589c86ffec702581`, `3,072`-dim `text-embedding-3-large`, `3,600` repeat executions across `6` builds).

This study predates the standalone zero-dependency `repro/` bundle standard introduced in December 2026; the full report text, pinned dataset revision, and all `6` original charts (`charts/fig_01.png` to `charts/fig_06.png`) are archived here.
