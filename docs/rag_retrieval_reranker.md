## Does a reranker actually help your RAG retrieval? BM25 vs. dense vs. hybrid vs. cross-encoder reranking on one T4 — [`rag_retrieval_reranker.ipynb`](rag_retrieval_reranker.ipynb) ([Open in Colab](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/rag_retrieval_reranker.ipynb)) / Japanese: [`rag_retrieval_reranker_ja.ipynb`](rag_retrieval_reranker_ja.ipynb)

**What it measures.** Only the retrieval stage of RAG, scored against human relevance labels (no answer generation, no model-as-judge). On the full BEIR test sets of SciFact (300 claims, 5,183 abstracts) and SciDocs (1,000 paper titles, 25,657 abstracts), it compares BM25 (`rank_bm25`), dense retrieval with `BAAI/bge-small-en-v1.5`, a hybrid of the two (Reciprocal Rank Fusion), and the hybrid top-k re-scored by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` or `BAAI/bge-reranker-base`, k = 10, 20, 50, 100). Metrics: nDCG@10, Recall@10/@100, MRR@10, per-query time for each stage (one query at a time), peak GPU memory, and paired bootstrap 95% intervals of the per-query difference, so a gain is only called a gain if it is larger than the query-to-query noise.

**Steps**: download data → BM25 index and search (CPU) → embed the corpora and search (GPU) → RRF fusion → each cross-encoder scores the hybrid top 100 of every query (results for smaller k reuse these scores) and is timed one query at a time for each k → metrics, paired bootstrap, charts, examples of queries that moved up and down.

Sized for one T4 GPU (the GPU type the free Colab tier assigns). Measured on a T4 from a paid Colab plan; whether a free-tier session runs to the end without disconnecting was not tested. Default settings: about 24 minutes on that T4. No Hugging Face token needed.

**Results** (Tesla T4, 2026-11-28; time = median per query over 50 queries, all stages included):

| Method | SciFact nDCG@10 (95% interval) | SciDocs nDCG@10 (95% interval) | SciFact ms/query | SciDocs ms/query |
|---|---|---|---|---|
| BM25 | 0.680 (0.635-0.723) | 0.148 (0.136-0.161) | 11 | 50 |
| Dense (bge-small-en-v1.5) | 0.713 (0.669-0.755) | 0.205 (0.191-0.220) | 8 | 8 |
| Hybrid (RRF) | 0.723 (0.681-0.763) | 0.192 (0.179-0.206) | 20 | 59 |
| Hybrid + MiniLM-L6 @10 | 0.716 | 0.186 | 46 | 94 |
| Hybrid + MiniLM-L6 @100 | 0.686 | 0.168 | 293 | 312 |
| Hybrid + bge-reranker-base @10 | 0.735 (0.693-0.774) | 0.188 | 92 | 124 |
| Hybrid + bge-reranker-base @100 | 0.714 | 0.155 | 816 | 821 |

Paired nDCG@10 difference vs. the hybrid list: bge-reranker-base @10 +0.011 (-0.007 to +0.030) on SciFact, -0.004 (-0.009 to +0.001) on SciDocs; bge-reranker-base @100 -0.009 (-0.036 to +0.018) and -0.037 (-0.046 to -0.028); MiniLM-L6 @100 -0.038 (-0.066 to -0.009) and -0.024 (-0.031 to -0.016).

![nDCG@10 by method](results/rag_retrieval_reranker/fig_ndcg.png)
![accuracy vs. re-ranking time as k grows](results/rag_retrieval_reranker/fig_tradeoff_k.png)
![paired differences vs. hybrid](results/rag_retrieval_reranker/fig_paired_delta.png)

**Findings**
- On these two test sets, no reranker setting raised nDCG@10 above the hybrid list by more than the noise. The best case (bge-reranker-base, k = 10, SciFact) was +0.011 with an interval that includes 0.
- Re-scoring more candidates made results worse here: on SciDocs every setting with k ≥ 20 lowered nDCG@10 beyond the noise (bge-reranker-base @100: 396 queries down, 198 up); on SciFact, MiniLM-L6 @50 and @100 did too.
- The larger reranker was not better everywhere: at k = 100, bge-reranker-base beat MiniLM-L6 on SciFact (+0.029) and lost on SciDocs (-0.013); both intervals exclude 0.
- Cost grows roughly in proportion to k: bge-reranker-base 67-72 ms per query at k = 10 and 758-798 ms at k = 100 (peak 1.46 GB); MiniLM-L6 26-35 ms and 249-271 ms (peak 0.52 GB), about half of it CPU tokenisation on the 2-core VM. Hybrid beat BM25 on both sets (+0.044), but on SciDocs dense alone was best.

**Limitations**: two English scientific test sets only (SciFact has 300 queries, so its intervals are wide); one embedder, two rerankers, default settings, no tuning; SciDocs "relevant" means "cited", and unjudged documents count as not relevant, as in BEIR; only retrieval is measured, not final answers; times are from one run with transformers fp16 (no ONNX/TensorRT) and pure-Python BM25. This does not show that rerankers never help: the result depends on the data and the reranker, so measure on your own labelled queries.

**Licenses** (checked 2026-11-28): `BAAI/bge-small-en-v1.5` MIT (https://huggingface.co/BAAI/bge-small-en-v1.5); `BAAI/bge-reranker-base` MIT (https://huggingface.co/BAAI/bge-reranker-base); `cross-encoder/ms-marco-MiniLM-L-6-v2` Apache-2.0 (https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2; trained on MS MARCO, which has its own non-commercial terms). SciFact: claims CC BY 4.0, abstracts ODC-By 1.0 (https://github.com/allenai/scifact, `LICENSE.md`). SciDocs: CC BY 4.0 (https://github.com/allenai/scidocs, `LICENSE`). BEIR copies used: https://huggingface.co/datasets/BeIR/scifact and https://huggingface.co/datasets/BeIR/scidocs (cards say CC BY-SA 4.0; BEIR asks users to follow the original licenses). `rank_bm25` Apache-2.0 (https://pypi.org/project/rank-bm25/).
