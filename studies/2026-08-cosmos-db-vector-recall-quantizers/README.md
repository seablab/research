# Vector Recall in Cosmos DB: Comparison of Quantizers

**Andrew Seabrook** · August 5, 2026 (originally published on [LinkedIn](https://www.linkedin.com/pulse/vector-recall-cosmos-db-comparison-quantizers-andrew-seabrook-xxt8f/) and [Substack](https://andrewseabrook.substack.com/p/vector-recall-in-cosmos-db-comparison))  
**Web Field Report:** [lab.seabrook.co/research/cosmos-db-vector-recall-quantizers/](https://lab.seabrook.co/research/cosmos-db-vector-recall-quantizers/)  
**Public Vendor Issue:** [Azure/azure-sdk-for-python#48414](https://github.com/Azure/azure-sdk-for-python/issues/48414)  
**Follow-Up (Part II):** [Cosmos DB Vector Recall Part II: Quantizers and Residual Variance on Real Embeddings](../2026-08-cosmos-db-vector-recall-real-embeddings/)

Empirical benchmark comparing default product quantization (`quantizationByteSize=256`) against public-preview spherical quantization on sharded DiskANN vector indexes in Azure Cosmos DB over `112,000` synthetic `3,072`-dimension unit vectors (`38` full harness runs, `14,820` subqueries, `900` five-repeat checks, and `2,400` twenty-repeat discovery probes).

This study predates the standalone zero-dependency `repro/` bundle standard introduced in December 2026; the full report text, all `7` original charts (`charts/fig_01.png` to `charts/fig_07.png`), and the public GitHub issue thread documenting Microsoft's replica-independent index explanation and subsequent documentation update are archived here.
