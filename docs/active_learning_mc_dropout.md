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

**Data license**: CIFAR-10 via [`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10). Checked on 2026-11-28: the dataset card gives the license as "unknown" ("More Information Needed"), and the [dataset homepage](https://www.cs.toronto.edu/~kriz/cifar.html) states no license and asks users to cite the technical report *Learning Multiple Layers of Features from Tiny Images* (A. Krizhevsky, 2009). No CIFAR-10 images are stored in the current version of this repository: the dataset is downloaded at run time, and the two figures that show the images themselves (one sample image per class, and the first picks of each strategy) are left out of the saved notebook outputs and of `results/`. Running the notebook draws them. Commits before 2026-12-11 still contain those two figures. No pretrained model is used.
