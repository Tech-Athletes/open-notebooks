## What does quantization cost you on a T4? fp16 vs. 8-bit vs. 4-bit (bitsandbytes) for correctness, speed and memory — [`quantization_cost_t4.ipynb`](quantization_cost_t4.ipynb) ([Open in Colab](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/quantization_cost_t4.ipynb)) / Japanese: [`quantization_cost_t4_ja.ipynb`](quantization_cost_t4_ja.ipynb)

**What it measures.** The notebook loads the same model in several bitsandbytes weight formats: fp16, 8-bit LLM.int8, 4-bit NF4, and NF4 with double quantization. 4-bit layers compute in fp16, because the T4 has no native bf16. All formats answer the same questions with greedy decoding. Qwen2.5-1.5B-Instruct runs in all four formats; Qwen2.5-7B-Instruct runs in int8 and NF4 + double quant, and the notebook also tries to load it in fp16.
- **Correctness**: GSM8K (192 test problems; the final number must equal the reference) and ARC-Challenge (300 test questions; the option letter with the highest next-token score). Each accuracy gets a 95% Wilson interval. Formats are compared question by question with McNemar's exact test and a paired bootstrap interval.
- **Speed**: time to first token, tokens/s when answering one question at a time, and tokens/s for batches of 64.
- **Memory**: GPU memory right after loading and the peak while answering.

**Steps**:
1. Download the data (pinned revisions).
2. Run each format in turn: load, ARC-Challenge, batched GSM8K, one-at-a-time timing, then free the GPU.
3. Check the 7B in fp16: the arithmetic, a load, one answer, and a batched run.
4. Compute intervals and paired tests, then draw the charts and show input/output examples.

Sized for one T4 GPU (the GPU type the free Colab tier assigns). Measured on a T4 from a paid Colab plan; whether a free-tier session runs to the end without disconnecting was not tested. Default settings: about 33 minutes on that T4, including the ~15 GB 7B download. No Hugging Face token needed.

**Results** (Tesla T4, 2026-11-28, torch 2.14.1, transformers 5.22.1, bitsandbytes 0.50.2):

| Configuration | GSM8K (95% interval) | ARC-Challenge (95% interval) | GPU memory after load / peak | First token | One at a time | Batched (bs 64) |
|---|---|---|---|---|---|---|
| 1.5B fp16 | 70.8% (64.0-76.8) | 76.3% (71.2-80.8) | 3.09 / 4.54 GB | 33 ms | 33.9 tok/s | 368 tok/s |
| 1.5B int8 | 71.9% (65.1-77.8) | 76.7% (71.6-81.1) | 1.78 / 3.37 GB | 166 ms | 7.1 tok/s | 136 tok/s |
| 1.5B nf4 | 64.6% (57.6-71.0) | 75.3% (70.2-79.9) | 1.20 / 2.80 GB | 56 ms | 22.3 tok/s | 267 tok/s |
| 1.5B nf4 + double quant | 63.5% (56.5-70.0) | 75.0% (69.8-79.6) | 1.14 / 2.74 GB | 63 ms | 22.4 tok/s | 263 tok/s |
| 7B int8 | 92.2% (87.5-95.2) | 88.0% (83.8-91.2) | 8.71 / 11.92 GB | 225 ms | 6.8 tok/s | 103 tok/s |
| 7B nf4 + double quant | 93.2% (88.8-96.0) | 88.7% (84.6-91.8) | 5.55 / 8.37 GB | 223 ms | 19.3 tok/s | 124 tok/s |
| 7B fp16 | — | — | 15.24 GB after load (0.24 GB left) | — | one prompt ran | batch of 64: out of memory |

Paired GSM8K differences vs. 1.5B fp16 (same 192 problems):

| Format | Difference | 95% interval | Discordant problems (fp16 only / format only) | McNemar p |
|---|---|---|---|---|
| int8 | +1.0 points | -4.2 to +6.2 | 13 / 15 | 0.85 |
| nf4 | -6.2 points | -12.5 to 0.0 | 26 / 14 | 0.08 |
| nf4 + double quant | -7.3 points | -14.1 to -1.0 | 28 / 14 | 0.044 |

On ARC-Challenge, every 1.5B format was within 1.3 points of fp16, and no difference was distinguishable from zero.

![Accuracy with 95% intervals](results/quantization_cost_t4/fig_accuracy.png)
![Speed](results/quantization_cost_t4/fig_speed.png)
![GPU memory](results/quantization_cost_t4/fig_memory.png)

**Findings**
- **Correctness (1.5B).** 8-bit showed no detectable change on either task. 4-bit lowered GSM8K by 6-7 points: NF4 + double quant p = 0.044, NF4 p = 0.08, no correction for multiple comparisons. On ARC-Challenge, 4-bit changed the score by 1.3 points or less. Double quantization on top of NF4 changed almost nothing (GSM8K -1.0 points).
- **Speed on the T4.** 4-bit was slower than fp16 for the 1.5B model: about a third slower one at a time (22.3 vs 33.9 tok/s) and 27-29% lower batched throughput. LLM.int8 was the slowest format everywhere, at about 1/5 of fp16 one at a time. For the 7B, NF4 + double quant was 2.9x faster than int8 one at a time and 1.2x faster batched.
- **Memory.** 4-bit cut the 1.5B weights from 3.09 GB to 1.14-1.20 GB. The 7B in fp16 (15.23 GB of weights) did load on the 15.64 GB T4 and answered one prompt, but a batch of 64 ran out of memory. 8-bit or 4-bit is what makes the 7B usable here.
- **7B 4-bit vs. 1.5B fp16.** The 7B in NF4 + double quant (5.55 GB) scored 22.4 points higher on GSM8K (95% interval +15.6 to +29.2) and 12.3 points higher on ARC-Challenge than the 1.5B in fp16 (3.09 GB). Its batched throughput was about 1/3 (124 vs 368 tok/s).

**Limitations**:
- One GPU type (paid-plan T4), one set of library versions, plain transformers `generate` (no serving engine, no CUDA graphs). Other kernels (GPTQ/AWQ/Marlin, llama.cpp) or GPUs with native bf16 can rank differently on speed.
- Two English tasks with 192 and 300 questions: differences of a few points cannot be detected, and "no significant difference" does not mean "no difference".
- One model family, greedy decoding only. The GSM8K prompt asks for short reasoning, and answers are capped at 512 tokens; at most 2 answers per format hit the cap.
- The fp16 7B speed (8.9 tok/s for one prompt) includes first-call overhead and is not comparable with the other rows.
- These results do not show that 4-bit is generally "good enough" or generally slower; they hold for these models, tasks and versions.

**Licenses** (checked 2026-11-28):
- Qwen2.5-1.5B-Instruct: Apache-2.0 (https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct, `LICENSE`)
- Qwen2.5-7B-Instruct: Apache-2.0 (https://huggingface.co/Qwen/Qwen2.5-7B-Instruct, `LICENSE`)
- GSM8K: MIT (https://huggingface.co/datasets/openai/gsm8k; fallback copy at https://github.com/openai/grade-school-math, MIT)
- ARC-Challenge: CC BY-SA 4.0 (https://huggingface.co/datasets/allenai/ai2_arc). The saved predictions contain only question ids and option letters, not ARC text.
- Model weights and datasets are downloaded at run time and are not included in the repository.
