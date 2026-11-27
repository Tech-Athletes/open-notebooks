# open-notebooks

Colab の無料 GPU（T4）で、最初から最後まで誰でも再現できるノートブック集です。
Notebooks that anyone can run end to end on a free Colab GPU (T4). [English below](#english)

## ノートブック

| ノートブック | 内容 | T4 での所要時間 | Colab で開く |
|---|---|---|---|
| [distill_7b_to_05b_colab.ipynb](distill_7b_to_05b_colab.ipynb) | 日本語メールの情報抽出を、Qwen2.5-7B-Instruct から Qwen2.5-0.5B-Instruct へ蒸留する（日本語版） | 約30分（クイック版 約10分） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab.ipynb) |
| [distill_7b_to_05b_colab_en.ipynb](distill_7b_to_05b_colab_en.ipynb) | 同じ内容の英語版（説明だけ英語、メールは日本語） | 同上 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab_en.ipynb) |

### distill_7b_to_05b_colab — 7B から 0.5B への蒸留

日本語の業務メール（予約・予約変更・キャンセル・請求。すべて架空）から、用件・会社名・日付・時刻・人数・金額の6項目を JSON で抜き出します。

1. 正解つきの合成メールを作る（学習用 400通・テスト用 200通。乱数の種は固定）
2. 教師 Qwen2.5-7B-Instruct（bitsandbytes 4bit）に、2通りの指示で答えを付けさせる
   - 元の指示: 「年が書かれていなければ今日以降で最も近い日付」とだけ書く
   - 直した指示: 年の決め方を計算済みの形で書き（12月なら2026年、1〜3月なら2027年）、例を2つ付ける
3. 教師の答えの正しさを、正解と比べて測る
4. 教師の答えだけで、生徒 Qwen2.5-0.5B-Instruct を LoRA で学習する（transformers ＋ PEFT）
5. テスト用メールで、6項目すべて正解の割合（95%区間つき）・1通の時間・ピークメモリを測り、グラフにする

**クイック版**: 1つ目の設定セルで `QUICK = True` にすると、教師（7B）の段を飛ばし、[`data/distill_7b_to_05b_teacher_answers.json`](data/distill_7b_to_05b_teacher_answers.json) を読み込みます。これは通常版を T4 で実行したときに、Qwen2.5-7B-Instruct 自身が付けた答えです。ほかのモデルやサービスの出力は含みません。

#### 結果（2026-11-28、Colab の Tesla T4、テスト 200通）

| 条件 | 6項目すべて正解 | 95%区間 | 日付 | 1通ずつ | まとめて（1通あたり） | ピークメモリ |
|---|---|---|---|---|---|---|
| 教師 7B・元の指示 | 64.0% | 57.1〜70.3% | 69.0% | 3.50秒 | 0.53秒 | 8.43GB |
| 教師 7B・直した指示 | 85.5% | 80.0〜89.7% | 92.5% | 3.58秒 | 0.73秒 | 8.43GB |
| 生徒 0.5B・学習前 | 4.0% | 2.0〜7.7% | 32.0% | 1.60秒 | 0.11秒 | 1.48GB |
| 生徒 0.5B・元の指示の答えで学習 | 60.0% | 53.1〜66.5% | 67.0% | 1.51秒 | 0.09秒 | 1.48GB |
| 生徒 0.5B・直した指示の答えで学習 | 82.5% | 76.6〜87.1% | 90.5% | 1.54秒 | 0.09秒 | 1.48GB |
| 生徒 0.5B・正しい答えで学習（参考） | 100.0% | 98.1〜100.0% | 100.0% | 1.53秒 | 0.09秒 | 1.48GB |

- 指示を直すと、教師の答えが良くなり（学習用 400通で 59.5% → 78.5%）、その答えで学んだ生徒も良くなった（60.0% → 82.5%）。
- 生徒は教師の間違いまで写す。年の書かれていない1〜3月の日付のメールで、元の指示の教師の答えで学んだ生徒の6項目すべて正解は 0.0%。
- まとめて処理すると、0.5B は 7B より1通あたり約6〜8倍速く、メモリは約6分の1。
- 合成メールでの結果です。実際の業務メールでは下がるはずです（ノートブックの「限界と注意」）。

![6項目すべて正解の割合](results/fig_accuracy.png)

`results/` に、数字（`metrics.json`）・表（`results_table.md`）・テストの全予測（`predictions.jsonl`）・図を置いています。名前に `_en` が付くものは英語版のノートブックを実行したときのものです。

## ライセンス

- コード（ノートブック）: MIT License
- モデル: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)・[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) は Apache License 2.0（2026-11-28 に Hugging Face のモデルページと `LICENSE` ファイルで確認）。モデルの重みはこのリポジトリに含みません。実行時に Hugging Face から取得します。
- データ: メールと正解はノートブックのコードが作る架空のものです。`data/` の教師の答えは Qwen2.5-7B-Instruct の出力です。

---

<a id="english"></a>
# open-notebooks (English)

Notebooks that anyone can run end to end on a free Colab GPU (T4).

## Notebooks

| notebook | what it does | time on a T4 | open in Colab |
|---|---|---|---|
| [distill_7b_to_05b_colab.ipynb](distill_7b_to_05b_colab.ipynb) | Distilling Japanese e-mail extraction from Qwen2.5-7B-Instruct to Qwen2.5-0.5B-Instruct (Japanese text) | ~30 min (quick version ~10 min) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab.ipynb) |
| [distill_7b_to_05b_colab_en.ipynb](distill_7b_to_05b_colab_en.ipynb) | The same notebook with English explanations (the e-mails stay in Japanese) | same | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab_en.ipynb) |

### distill_7b_to_05b_colab: distilling 7B into 0.5B

Extract 6 fields (purpose, company, date, time, number of people, amount) as JSON from Japanese business e-mails (bookings, changes, cancellations, invoices; all fictional).

1. Generate synthetic e-mails with known answers (400 for training, 200 for testing; fixed seeds)
2. Let the teacher Qwen2.5-7B-Instruct (bitsandbytes 4-bit) answer them with two prompts
   - original: only says "if no year is written, the nearest date on or after today"
   - fixed: spells out the year rule with the answer worked out (December → 2026, January-March → 2027) plus two examples
3. Measure how correct the teacher's answers are against the gold answers
4. Train the student Qwen2.5-0.5B-Instruct with LoRA on the teacher's answers only (transformers + PEFT)
5. On the test mails, measure the share with all 6 fields correct (with 95% intervals), time per mail and peak memory, and plot them

**Quick version**: set `QUICK = True` in the first settings cell to skip the 7B teacher and load [`data/distill_7b_to_05b_teacher_answers.json`](data/distill_7b_to_05b_teacher_answers.json): the answers Qwen2.5-7B-Instruct itself produced when the full version ran on a T4. No outputs of other models or services are included.

#### Results (2026-11-28, Colab Tesla T4, 200 test mails; numbers from the Japanese notebook run, see `results/metrics.json`)

| condition | all 6 correct | 95% interval | date | one at a time | batched (per mail) | peak memory |
|---|---|---|---|---|---|---|
| Teacher 7B, original prompt | 64.0% | 57.1-70.3% | 69.0% | 3.50s | 0.53s | 8.43GB |
| Teacher 7B, fixed prompt | 85.5% | 80.0-89.7% | 92.5% | 3.58s | 0.73s | 8.43GB |
| Student 0.5B, before training | 4.0% | 2.0-7.7% | 32.0% | 1.60s | 0.11s | 1.48GB |
| Student 0.5B, trained on original-prompt answers | 60.0% | 53.1-66.5% | 67.0% | 1.51s | 0.09s | 1.48GB |
| Student 0.5B, trained on fixed-prompt answers | 82.5% | 76.6-87.1% | 90.5% | 1.54s | 0.09s | 1.48GB |
| Student 0.5B, trained on correct answers (ref.) | 100.0% | 98.1-100.0% | 100.0% | 1.53s | 0.09s | 1.48GB |

- Fixing the prompt improved the teacher's answers (59.5% → 78.5% on the 400 training mails), and the student trained on them improved too (60.0% → 82.5%).
- The student copies the teacher's mistakes: on mails with a January-March date written without a year, the student trained on original-prompt answers got all 6 fields right in 0.0%.
- Batched, the 0.5B model is about 6-8x faster per mail than the 7B and uses about 1/6 of the memory.
- These are results on synthetic mail; real business mail will score lower (see "Limitations" in the notebook).

![share of mails with all 6 fields correct](results/fig_accuracy_en.png)

(The chart above comes from the English notebook run; its numbers can differ slightly from the table, see `results/metrics_en.json`.)

`results/` holds the numbers (`metrics.json`), the table (`results_table.md`), all test predictions (`predictions.jsonl`) and the figures. Files with `_en` come from running the English notebook.

## License

- Code (notebooks): MIT License
- Models: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) are under the Apache License 2.0 (checked on 2026-11-28 on the Hugging Face model pages and `LICENSE` files). Model weights are not included in this repository; they are downloaded from Hugging Face at run time.
- Data: the e-mails and answers are fictional and generated by the notebook's code. The teacher answers in `data/` are outputs of Qwen2.5-7B-Instruct.
