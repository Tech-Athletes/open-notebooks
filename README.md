# open-notebooks

LLM and ML experiments sized for a single Google Colab T4 GPU (the GPU type the free tier gives you). Our runs used a T4 on a paid Colab plan; we have not checked whether a free-tier session stays connected for a full run, so the quick versions are the safe start there. Each notebook ships with its outputs, so you can read the results before running anything, then rerun it yourself and compare.

[日本語の説明はこちら (README.ja.md)](README.ja.md)

## Notebooks

| Notebook | What it measures | Time on a T4 | Open |
|---|---|---|---|
| [Distill 7B into 0.5B](distill_7b_to_05b_colab.ipynb) | Does fixing the teacher's prompt make a distilled student better? Qwen2.5-7B-Instruct → Qwen2.5-0.5B-Instruct with LoRA, on JSON extraction from Japanese business e-mails | ~32 min (quick version ~10 min) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab.ipynb) |
| [Does a reranker help RAG retrieval?](rag_retrieval_reranker.ipynb) | BM25 vs. dense (bge-small) vs. hybrid vs. cross-encoder reranking (MiniLM-L6, bge-reranker-base, k = 10-100) on BEIR SciFact and SciDocs: nDCG@10 with paired intervals, time per query, GPU memory | ~24 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/rag_retrieval_reranker.ipynb) |
| [Which images should you label next?](active_learning_mc_dropout.ipynb) | Active learning on CIFAR-10: random vs. entropy vs. BALD (MC Dropout) vs. minimum margin, 1,000 → 6,000 labels, 3 seeds, plus where the picks sit in t-SNE/UMAP maps | ~17 min on an L4 (~27 min on a T4, estimated) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/active_learning_mc_dropout.ipynb) |

Japanese versions of each notebook (same code, Japanese explanations) are listed in [README.ja.md](README.ja.md).

---

## Distill 7B into 0.5B

Extract 6 fields (purpose, company, date, time, number of people, amount in yen) as JSON from Japanese business e-mails (bookings, changes, cancellations, invoices; all fictional). The e-mails stay in Japanese; the explanations are in English.

1. Generate synthetic e-mails with known answers (400 for training, 200 for testing; fixed seeds)
2. Let the teacher Qwen2.5-7B-Instruct (bitsandbytes 4-bit) answer them with two prompts
   - original: only says "if no year is written, use the nearest date on or after today"
   - fixed: spells out the year rule with the answer worked out (December → 2026, January-March → 2027) plus two examples
3. Measure how correct the teacher's answers are against the known answers
4. Train the student Qwen2.5-0.5B-Instruct with LoRA on the teacher's answers only (transformers + PEFT)
5. On the test e-mails, measure the share with all 6 fields correct (with 95% intervals), time per e-mail and peak memory, and plot them

**Quick version**: set `QUICK = True` in the first settings cell to skip the 7B teacher and load [`data/distill_7b_to_05b_teacher_answers.json`](data/distill_7b_to_05b_teacher_answers.json), the answers Qwen2.5-7B-Instruct itself produced when the full version ran on a T4. No outputs of other models or services are included.

### Results (2026-11-28, Colab Tesla T4, 200 test e-mails)

| Condition | All 6 correct | 95% interval | Date | One at a time | Batched (per e-mail) | Peak memory |
|---|---|---|---|---|---|---|
| Teacher 7B, original prompt | 64.0% | 57.1-70.3% | 69.0% | 3.98s | 0.68s | 8.43GB |
| Teacher 7B, fixed prompt | 85.5% | 80.0-89.7% | 92.5% | 4.08s | 0.98s | 8.43GB |
| Student 0.5B, before training | 4.0% | 2.0-7.7% | 32.0% | 1.58s | 0.12s | 1.48GB |
| Student 0.5B, trained on original-prompt answers | 60.0% | 53.1-66.5% | 67.0% | 1.54s | 0.09s | 1.48GB |
| Student 0.5B, trained on fixed-prompt answers | 83.0% | 77.2-87.6% | 90.5% | 1.60s | 0.10s | 1.48GB |
| Student 0.5B, trained on correct answers (reference) | 100.0% | 98.1-100.0% | 100.0% | 1.59s | 0.09s | 1.48GB |

- Fixing the prompt improved the teacher's answers (59.5% → 78.5% all-correct on the 400 training e-mails), and the student trained on them improved too (60.0% → 83.0%).
- The student copies the teacher's mistakes: on e-mails with a January-March date and no year, the student trained on original-prompt answers got all 6 fields right in 0.0%.
- Batched, the 0.5B model is about 7-10x faster per e-mail than the 7B and uses about 1/6 of the GPU memory.
- These are results on synthetic e-mail built the same way as the training data. Real business e-mail will score lower (see "Limitations" in the notebook).

![Share of e-mails with all 6 fields correct](results/fig_accuracy_en.png)

`results/` holds the numbers (`metrics_en.json`), the table (`results_table_en.md`), all test predictions (`predictions_en.jsonl`) and the figures from this run. Files without `_en` come from the Japanese notebook's run on the same day; the student trained on fixed-prompt answers scored 82.5% there.

---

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
- Cost grows roughly in proportion to k: bge-reranker-base 67-72 ms per query at k = 10 and 758-798 ms at k = 100 (peak 1.46 GB); MiniLM-L6 26-35 ms and 249-271 ms (peak 0.52 GB), about half of it CPU tokenisation on the 2-core VM. Hybrid beat BM25 on both sets (+0.043 on SciFact, +0.044 on SciDocs), but on SciDocs dense alone was best.

**Limitations**: two English scientific test sets only (SciFact has 300 queries, so its intervals are wide); one embedder, two rerankers, default settings, no tuning; SciDocs "relevant" means "cited", and unjudged documents count as not relevant, as in BEIR; only retrieval is measured, not final answers; times are from one run with transformers fp16 (no ONNX/TensorRT) and pure-Python BM25. This does not show that rerankers never help: the result depends on the data and the reranker, so measure on your own labelled queries.

**Licenses** (checked 2026-11-28): `BAAI/bge-small-en-v1.5` MIT (https://huggingface.co/BAAI/bge-small-en-v1.5); `BAAI/bge-reranker-base` MIT (https://huggingface.co/BAAI/bge-reranker-base); `cross-encoder/ms-marco-MiniLM-L-6-v2` Apache-2.0 (https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2; trained on MS MARCO, which has its own non-commercial terms). SciFact: claims CC BY 4.0, abstracts ODC-By 1.0 (https://github.com/allenai/scifact, `LICENSE.md`). SciDocs: CC BY 4.0 (https://github.com/allenai/scidocs, `LICENSE`). BEIR copies used: https://huggingface.co/datasets/BeIR/scifact and https://huggingface.co/datasets/BeIR/scidocs (cards say CC BY-SA 4.0; BEIR asks users to follow the original licenses). `rank_bm25` Apache-2.0 (https://pypi.org/project/rank-bm25/).

---

## Which images should you label next? Active learning with MC Dropout on CIFAR-10

[`active_learning_mc_dropout.ipynb`](active_learning_mc_dropout.ipynb) ([Japanese version](active_learning_mc_dropout_ja.ipynb)) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/active_learning_mc_dropout.ipynb)

With a fixed labeling budget, does it help to let the model choose which images to label next? Starting from 1,000 random labels in a pool of 20,000 CIFAR-10 training images, we add 1,000 labels per round up to 6,000 and compare four ways of choosing: random, predictive entropy and BALD (both from MC Dropout with 10 passes), and minimum margin. After every round a small CNN is trained from scratch and tested on the 10,000 CIFAR-10 test images. Everything runs with 3 seeds, and each strategy is compared with random within the same seed. We also look at what the strategies pick: class balance, overlap, where the picks sit in t-SNE and UMAP maps of the model's features, and example images.

1. Load CIFAR-10 from the Hugging Face copy `uoft-cs/cifar10` (fixed seeds, deterministic GPU kernels)
2. For each seed, train the first model on 1,000 random labels (shared by all strategies)
3. For each strategy, pick 1,000 more images per round (top-k of the score, no diversity term), retrain from scratch (800 steps), test; 5 rounds
4. Retrain the final 6,000-label sets with 2,000 steps, to check whether the gaps come from short training
5. Plot learning curves, per-seed differences from random, class balance, t-SNE/UMAP maps and picked images

### Results (2026-11-28, Colab NVIDIA L4, 3 seeds)

Test accuracy (%), mean ± s.d. over 3 seeds.

| Labels | Random | Entropy | BALD | Min. margin |
|---|---|---|---|---|
| 1,000 | 60.89 ± 1.39 | 60.89 ± 1.39 | 60.89 ± 1.39 | 60.89 ± 1.39 |
| 2,000 | 66.10 ± 0.35 | 62.87 ± 1.12 | 66.66 ± 1.08 | 64.52 ± 1.54 |
| 4,000 | 67.57 ± 1.00 | 56.79 ± 0.84 | 65.55 ± 1.61 | 57.30 ± 1.77 |
| 6,000 | 67.97 ± 0.18 | 58.51 ± 0.75 | 67.06 ± 0.34 | 61.33 ± 1.79 |
| 6,000, retrained with 2,000 steps | 79.72 ± 0.24 | 80.94 ± 0.76 | 79.67 ± 0.39 | 80.86 ± 0.71 |

- With the 800-step training used in the loop, no uncertainty strategy beat random. BALD stayed within about 2 points of random; entropy and minimum margin were on average 6.5-11.0 points below random from 3,000 labels on, in every seed, and their accuracy fell while labels were added.
- Retraining the same final sets with 2,000 steps flipped the order: entropy +1.22 and minimum margin +1.15 points above random in all 3 seeds, BALD equal (-0.05). The likely reading is that the uncertain images are harder to learn; a learning curve measured with a short training budget can make uncertainty sampling look much worse than it is.
- The strategies pick different images (entropy and BALD share 294 of their first 1,000 picks; each shares 52-60 with random) and lean towards different classes: entropy and margin towards cat, deer and other animals, BALD towards airplane, ship, truck and automobile. Entropy's picks bunch together in one or two regions of the feature maps.
- The whole notebook took 16.5 minutes on the L4. In a second run on a T4, sections 0-5 took 18.9 minutes before the Colab session was lost; we estimate about 27 minutes for the whole notebook on a T4. The T4 gave slightly different numbers (GPU kernels differ between GPU types) with the same pattern, e.g. at 6,000 labels: random 68.20, entropy 57.26, BALD 67.07, minimum margin 58.68.

![Learning curves and differences from random](results/active_learning_mc_dropout/learning_curve.png)

![Where the picked images sit in t-SNE and UMAP maps](results/active_learning_mc_dropout/embedding_tsne_umap.png)

`results/active_learning_mc_dropout/` holds the numbers (`metrics.json`), the tables (`results_table.md`) and the figures from the English notebook's run; `ja/` holds the Japanese notebook's run (same numbers), and `t4_partial_run.log` is the log of the partial T4 run.

**Limitations**: one small setting (CIFAR-10, a small CNN trained from scratch, 1,000-6,000 labels, 1,000 per round); the training budget changes the conclusion, and the longer-training check covers only the final sets; 3 seeds; top-k picking with no diversity term; labels come from a perfect simulated annotator; the pool is 20,000 images, not 50,000. The saved run was measured on an NVIDIA L4 from a paid Colab plan because no T4 could be allocated at that time; the whole-notebook T4 time is an estimate from a partial T4 run (paid plan), and free-tier session limits were not tested.

**Data license**: CIFAR-10 via [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10). Checked on 2026-11-28: the dataset card gives the license as "unknown" ("More Information Needed"), and the [dataset homepage](https://www.cs.toronto.edu/~kriz/cifar.html) states no license and asks users to cite the technical report *Learning Multiple Layers of Features from Tiny Images* (A. Krizhevsky, 2009). No images are stored in this repository; they are downloaded at run time. No pretrained model is used.

## License

- Code (notebooks): [MIT License](LICENSE)
- Models and data: listed in each notebook's section above and in the notebook itself.
- Models: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) are under the Apache License 2.0 (checked on 2026-11-28 on the Hugging Face model pages and `LICENSE` files). Model weights are not included in this repository; they are downloaded from Hugging Face at run time.
- Data: the e-mails and answers are fictional and generated by the notebook's code. The teacher answers in `data/` are outputs of Qwen2.5-7B-Instruct.
