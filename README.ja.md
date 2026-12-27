# open-notebooks（日本語の説明）

Google Colab の T4（無料プランでも割り当てられる GPU）1枚で動く大きさにした、LLM と機械学習の実験ノートブック集です。私たちの実行は有料プランの T4 で行いました。無料プランで最後まで切断されずに回るかは確かめていないので、無料プランではクイック版から試すのが安全です。各ノートブックには実行結果が残っているので、動かす前に結果を読み、自分で動かして見比べられます。メインの説明は英語の README です。
[English README](README.md)

## ノートブック

| ノートブック | 内容 | T4 での所要時間 | Colab で開く |
|---|---|---|---|
| [distill_7b_to_05b_colab_ja.ipynb](distill_7b_to_05b_colab_ja.ipynb) | 日本語メールの情報抽出を、Qwen2.5-7B-Instruct から Qwen2.5-0.5B-Instruct へ蒸留する（説明が日本語） | 約30分（クイック版 約10分） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab_ja.ipynb) |
| [distill_7b_to_05b_colab.ipynb](distill_7b_to_05b_colab.ipynb) | 同じ内容で、説明が英語（メールは日本語） | 同上 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/distill_7b_to_05b_colab.ipynb) |
| [rag_retrieval_reranker_ja.ipynb](rag_retrieval_reranker_ja.ipynb) | リランカーは RAG の検索を良くするか。BM25・埋め込み・ハイブリッド・クロスエンコーダの並べ替えを、BEIR の SciFact と SciDocs で比べる（説明が日本語） | 約25分 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/rag_retrieval_reranker_ja.ipynb) |
| [rag_retrieval_reranker.ipynb](rag_retrieval_reranker.ipynb) | 同じ内容で、説明が英語 | 約24分 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/rag_retrieval_reranker.ipynb) |
| [active_learning_mc_dropout_ja.ipynb](active_learning_mc_dropout_ja.ipynb) | 次にラベルを付ける画像をどう選ぶか。CIFAR-10 でランダム・エントロピー・BALD（MC Dropout）・最小マージンを比べ、選んだ画像を t-SNE/UMAP で見る（説明が日本語） | L4 で約17分（T4 は約27分の見積もり） | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/active_learning_mc_dropout_ja.ipynb) |
| [active_learning_mc_dropout.ipynb](active_learning_mc_dropout.ipynb) | 同じ内容で、説明が英語 | 同上 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/active_learning_mc_dropout.ipynb) |
| [quantization_cost_t4_ja.ipynb](quantization_cost_t4_ja.ipynb) | T4 で量子化すると何を失うか。Qwen2.5-1.5B と 7B を fp16・8bit・4bit で読み込み、GSM8K と ARC の正解率・速さ・メモリを比べる（説明が日本語・問題数を減らしたクイック設定） | 約23分 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/quantization_cost_t4_ja.ipynb) |
| [quantization_cost_t4.ipynb](quantization_cost_t4.ipynb) | 同じ内容で、説明が英語（問題数は GSM8K 192問・ARC 300問の通常設定） | 約33分 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/quantization_cost_t4.ipynb) |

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
- 元の指示の答えで学んでも、年の書かれていない1〜3月の日付の誤りは直らなかった。このメールの6項目すべて正解は、学習前の生徒も、元の指示の教師の答えで学んだ生徒も 0.0%。直した指示の答えで学ぶと 74.1%。生徒が教師の誤りを新しく覚えたのかどうかは、この結果からは分けられない。
- まとめて処理すると、0.5B は 7B より1通あたり約6〜8倍速く、メモリは約6分の1。
- 合成メールでの結果です。実際の業務メールでは下がるはずです（ノートブックの「限界と注意」）。

![6項目すべて正解の割合](results/fig_accuracy.png)

`results/` に、数字（`metrics.json`）・表（`results_table.md`）・テストの全予測（`predictions.jsonl`）・図を置いています。名前に `_en` が付くものは英語版のノートブックを実行したときのものです。

---

## リランカーは RAG の検索を本当に良くするか ─ BM25・埋め込み・ハイブリッド・クロスエンコーダの並べ替えを T4 1枚で測る — [`rag_retrieval_reranker_ja.ipynb`](rag_retrieval_reranker_ja.ipynb)（[Colab で開く](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/rag_retrieval_reranker_ja.ipynb)）／英語版: [`rag_retrieval_reranker.ipynb`](rag_retrieval_reranker.ipynb)

**何を測るか。** RAG のうち検索の段だけを、人が付けた正解（関連文書）と照らして測ります（答えの生成も、モデルによる採点もしません）。BEIR の SciFact（主張 300問、要旨 5,183件）と SciDocs（論文タイトル 1,000問、要旨 25,657件）のテストデータを全件使い、BM25（`rank_bm25`）、`BAAI/bge-small-en-v1.5` の埋め込みによる検索、その2つを RRF（Reciprocal Rank Fusion）で合わせたハイブリッド、ハイブリッドの上位 k 件をクロスエンコーダ（`cross-encoder/ms-marco-MiniLM-L-6-v2` または `BAAI/bge-reranker-base`。k = 10, 20, 50, 100）で並べ替えたものを比べます。指標は nDCG@10、Recall@10/@100、MRR@10、段ごとの1問あたりの時間（1問ずつ処理）、GPU メモリのピーク、質問ごとの差の対ブートストラップ 95%区間です。質問ごとのばらつきより大きい差だけを「差」と呼びます。

**手順**: データを取る → BM25 の索引づくりと検索（CPU）→ 文書を埋め込んで検索（GPU）→ RRF で合わせる → クロスエンコーダが全質問のハイブリッド上位100件に点数を付け（小さい k の結果はこの点数を使い回す）、k ごとに1問ずつ時間を測る → 指標・対ブートストラップ・図・順位が上がった例と下がった例。

T4 1枚に収まる大きさです（無料プランで割り当てられる GPU と同じ種類）。測定は有料プランの T4 で行いました。無料プランで最後まで切断されずに回るかは未確認です。既定の設定で、その T4 で約 24 分（日本語版の実行では約 25 分）。Hugging Face のトークンは要りません。

**結果**（英語版ノートブックの実行。Tesla T4、2026-11-28。時間は50問の1問あたりの中央値で、すべての段を含む）:

| 方法 | SciFact nDCG@10（95%区間） | SciDocs nDCG@10（95%区間） | SciFact ms/問 | SciDocs ms/問 |
|---|---|---|---|---|
| BM25 | 0.680（0.635〜0.723） | 0.148（0.136〜0.161） | 11 | 50 |
| 埋め込み（bge-small-en-v1.5） | 0.713（0.669〜0.755） | 0.205（0.191〜0.220） | 8 | 8 |
| ハイブリッド（RRF） | 0.723（0.681〜0.763） | 0.192（0.179〜0.206） | 20 | 59 |
| ハイブリッド＋MiniLM-L6 @10 | 0.716 | 0.186 | 46 | 94 |
| ハイブリッド＋MiniLM-L6 @100 | 0.686 | 0.168 | 293 | 312 |
| ハイブリッド＋bge-reranker-base @10 | 0.735（0.693〜0.774） | 0.188 | 92 | 124 |
| ハイブリッド＋bge-reranker-base @100 | 0.714 | 0.155 | 816 | 821 |

ハイブリッドに対する nDCG@10 の差（対の比較）: bge-reranker-base @10 は SciFact で +0.011（-0.007〜+0.030）、SciDocs で -0.004（-0.009〜+0.001）。bge-reranker-base @100 は -0.009（-0.036〜+0.018）と -0.037（-0.046〜-0.028）。MiniLM-L6 @100 は -0.038（-0.066〜-0.009）と -0.024（-0.031〜-0.016）。

![方法ごとの nDCG@10](results/rag_retrieval_reranker/ja/fig_ndcg.png)
![k を増やしたときの精度と並べ替え時間](results/rag_retrieval_reranker/ja/fig_tradeoff_k.png)
![ハイブリッドとの差（対の比較）](results/rag_retrieval_reranker/ja/fig_paired_delta.png)

**分かったこと**
- この2つのテストデータでは、どのリランカー・どの k でも、ハイブリッドより nDCG@10 がばらつきを超えて上がることはありませんでした。いちばん良かった bge-reranker-base・k = 10・SciFact でも +0.011 で、区間は 0 をまたぎます。
- 並べ替える件数を増やすと、ここではむしろ下がりました。SciDocs では k ≥ 20 のすべての設定で、ばらつきを超えて下がりました（bge-reranker-base @100 は 396問で下がり、198問で上がった）。SciFact でも MiniLM-L6 の @50・@100 は下がりました。
- 大きいリランカーがどこでも良いわけではありませんでした。k = 100 で、bge-reranker-base は SciFact では MiniLM-L6 より良く（+0.029）、SciDocs では悪かった（-0.013）。どちらも区間は 0 をまたぎません。
- 時間はおおむね k に比例して増えます。bge-reranker-base は k = 10 で1問 67〜72 ms、k = 100 で 758〜798 ms（ピーク 1.46 GB）。MiniLM-L6 は 26〜35 ms と 249〜271 ms（ピーク 0.52 GB）で、その約半分は CPU 2コアの VM でのトークン化でした。ハイブリッドは両方で BM25 より良かった（+0.044）一方、SciDocs では埋め込みだけの検索がいちばん良い結果でした。

**限界**: 英語・科学分野のテストデータ2つだけです（SciFact は 300問で区間が広い）。埋め込みモデル1つ、リランカー2つで、どれも既定の設定のまま調整していません。SciDocs の「関連」は「引用した」という意味で、正解の付いていない文書は BEIR と同じく「関連なし」に数えます。測ったのは検索だけで、最終的な答えの質は測っていません。時間は1回の実行の値で、transformers の fp16（ONNX や TensorRT なし）、BM25 は Python だけの実装です。リランカーが役に立たないと示したわけではありません。データとリランカーによって結果が変わるので、自分のデータで正解付きの質問を作って測ってください。

**ライセンス**（2026-11-28 に確認）: `BAAI/bge-small-en-v1.5` は MIT（https://huggingface.co/BAAI/bge-small-en-v1.5）。`BAAI/bge-reranker-base` は MIT（https://huggingface.co/BAAI/bge-reranker-base）。`cross-encoder/ms-marco-MiniLM-L-6-v2` は Apache-2.0（https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2。学習に使われた MS MARCO には非商用の研究目的という独自の条件あり）。SciFact は主張が CC BY 4.0、要旨が ODC-By 1.0（https://github.com/allenai/scifact の `LICENSE.md`）。SciDocs は CC BY 4.0（https://github.com/allenai/scidocs の `LICENSE`）。使った BEIR のコピーは https://huggingface.co/datasets/BeIR/scifact と https://huggingface.co/datasets/BeIR/scidocs （カードの表示は CC BY-SA 4.0。BEIR は元のデータのライセンスに従うよう求めている）。`rank_bm25` は Apache-2.0（https://pypi.org/project/rank-bm25/）。

---

## 次にどの画像にラベルを付けるか: CIFAR-10 で MC Dropout の能動学習を測る

[`active_learning_mc_dropout_ja.ipynb`](active_learning_mc_dropout_ja.ipynb)（[英語版](active_learning_mc_dropout.ipynb)） · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/active_learning_mc_dropout_ja.ipynb)

ラベルを付けられる枚数が決まっているとき、次にラベルを付ける画像をモデルに選ばせると得をするのかを測ります。CIFAR-10 の学習用画像から 20,000枚のプールを作り、無作為の 1,000枚から始めて、1回 1,000枚ずつ 6,000枚まで足します。選び方は4つ: ランダム、予測エントロピーと BALD（どちらも MC Dropout、10回の推論）、最小マージン。毎回、小さな CNN をまっさらな状態から学習し、CIFAR-10 のテスト用 10,000枚で精度を測ります。乱数の種は3つで、各戦略は同じ種のランダムと比べます。各戦略が何を選んだか（クラスの偏り、戦略どうしの重なり、モデルの特徴の t-SNE・UMAP の図での位置、画像の例）も見ます。

1. Hugging Face 上の `uoft-cs/cifar10` から CIFAR-10 を読む（乱数の種は固定、GPU の計算は決定的）
2. 種ごとに、無作為の 1,000枚で最初のモデルを学習する（全戦略で共通）
3. 戦略ごとに、1回 1,000枚を選び（点数の上位 k 枚、多様性の項なし）、まっさらな状態から学習し直し（800回の更新）、テストする。これを5回
4. 最後の 6,000枚を 2,000回の更新で学習し直し、差が学習の短さから来ているかを確かめる
5. 学習曲線、種ごとのランダムとの差、クラスの偏り、t-SNE・UMAP の図、選んだ画像を描く

### 結果（2026-11-28、Colab の NVIDIA L4、種3つ）

テスト精度（%）、種3つの平均 ± 標準偏差。

| ラベル数 | ランダム | エントロピー | BALD | 最小マージン |
|---|---|---|---|---|
| 1,000 | 60.89 ± 1.39 | 60.89 ± 1.39 | 60.89 ± 1.39 | 60.89 ± 1.39 |
| 2,000 | 66.10 ± 0.35 | 62.87 ± 1.12 | 66.66 ± 1.08 | 64.52 ± 1.54 |
| 4,000 | 67.57 ± 1.00 | 56.79 ± 0.84 | 65.55 ± 1.61 | 57.30 ± 1.77 |
| 6,000 | 67.97 ± 0.18 | 58.51 ± 0.75 | 67.06 ± 0.34 | 61.33 ± 1.79 |
| 6,000、2,000回で学習し直し | 79.72 ± 0.24 | 80.94 ± 0.76 | 79.67 ± 0.39 | 80.86 ± 0.71 |

- ループの中の 800回の学習では、不確かさで選ぶ戦略はどれもランダムに勝てませんでした。BALD はランダムとの差が約2ポイント以内。エントロピーと最小マージンは 3,000枚から先、平均でランダムより 6.5〜11.0ポイント低く、すべての種で下回り、ラベルを足しているのに精度が下がりました。
- 同じ最後の画像の組を 2,000回で学習し直すと、順位が入れ替わりました。エントロピーは +1.22、最小マージンは +1.15ポイントで、3つの種すべてでランダムより上。BALD はランダムと同じ（-0.05）。不確かな画像は覚えるのが難しい、と読むのが自然です。短い学習で測った学習曲線は、不確かさサンプリングを実際よりずっと悪く見せることがあります。
- 戦略ごとに選ぶ画像が違い（最初の 1,000枚でエントロピーと BALD の重なりは 294枚、ランダムとの重なりはどれも 52〜60枚）、寄るクラスも違います。エントロピーと最小マージンは cat, deer などの動物、BALD は airplane, ship, truck, automobile。エントロピーの選んだ画像は、特徴の図の1〜2か所に固まっています。
- ノートブック全体で、L4 で 16.5 分でした（日本語版の実行では 17.0 分）。T4 でも動かしたところ、0〜5章が 18.9 分で、そのあと Colab のセッションが切れました。T4 では全体で約 27 分と見積もっています。T4 では数字が少し違いましたが（GPU の種類で計算が変わるため）、傾向は同じでした。たとえば 6,000枚で、ランダム 68.20、エントロピー 57.26、BALD 67.07、最小マージン 58.68。

![学習曲線とランダムとの差](results/active_learning_mc_dropout/ja/learning_curve.png)

![選ばれた画像の t-SNE・UMAP の図での位置](results/active_learning_mc_dropout/ja/embedding_tsne_umap.png)

`results/active_learning_mc_dropout/` には英語版の実行の数字（`metrics.json`）、表（`results_table.md`）、図を、`ja/` には日本語版の実行の結果（同じ数字）を、`t4_partial_run.log` には T4 で途中まで動かしたときの記録を置いています。

**限界**: 小さな条件1つ（CIFAR-10、まっさらな状態から学習する小さな CNN、ラベル 1,000〜6,000枚、1回 1,000枚）。学習の長さで結論が変わり、長い学習での確認は最後の画像の組だけ。種は3つ。上位 k 枚をまとめて取り、多様性の項は無し。ラベルは間違えない作業者を想定した模擬。プールは 50,000枚でなく 20,000枚。保存した実行は、その時に T4 を割り当てられなかったため、有料プランの Colab の NVIDIA L4 で測りました。ノートブック全体の T4 の時間は、有料プランの T4 で途中まで動かした結果からの見積もりです。無料プランで最後まで切断されずに回るかは確かめていません。

**データのライセンス**: CIFAR-10（[`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10)）。2026-11-28 に確認: データセットカードのライセンスは「unknown」（「More Information Needed」）。[配布元のページ](https://www.cs.toronto.edu/~kriz/cifar.html) にはライセンスの記載が無く、技術報告 *Learning Multiple Layers of Features from Tiny Images*（A. Krizhevsky, 2009）の引用を求めています。このリポジトリの今の版に CIFAR-10 の画像は含めていません。データは実行時にダウンロードします。画像そのものが写る2つの図（各クラスの見本と、各戦略が最初に選んだ画像の一覧）は、保存してあるノートブックの出力と `results/` から外してあります。ノートブックを実行すると描かれます。2026-12-11 より前のコミットには、この2つの図が残っています。事前学習済みのモデルは使っていません。

---

## T4 で量子化すると何を失うか: fp16・8bit・4bit（bitsandbytes）の正しさ・速さ・メモリ — [`quantization_cost_t4_ja.ipynb`](quantization_cost_t4_ja.ipynb)（[Colab で開く](https://colab.research.google.com/github/Tech-Athletes/open-notebooks/blob/main/quantization_cost_t4_ja.ipynb)）/ 英語版: [`quantization_cost_t4.ipynb`](quantization_cost_t4.ipynb)

**何を測るか。** 同じモデルを bitsandbytes の4つの重みの形式で読み込み、同じ問題を貪欲法で解かせて比べます。形式は fp16、8bit（LLM.int8）、4bit NF4、NF4 ＋ 二重量子化です。4bit 層の計算は fp16 で行います（T4 は bf16 を速く計算できないため）。Qwen2.5-1.5B-Instruct は 4 形式すべて、Qwen2.5-7B-Instruct は int8 と NF4 ＋ 二重量子化で測り、7B を fp16 で読み込めるかも試します。
- **正しさ**: 2つの課題で測ります。
  - GSM8K: 最終的な数値が正解と一致するか。
  - ARC-Challenge: 次のトークンとしての点数が最も高い選択肢の記号を答えとします。
  - 正解率には 95%区間（Wilson）を付け、形式どうしは同じ問題ごとに比べます（McNemar の正確検定と、対のブートストラップによる区間）。
- **速さ**: 最初のトークンまでの時間、1問ずつ答えるときの tokens/s、64問まとめたときの tokens/s。
- **メモリ**: 読み込み直後の GPU メモリと、答えている間のピーク。

**手順**:
1. データを取得します（版を固定）。
2. 形式ごとに順に実行します: 読み込み → ARC-Challenge → GSM8K（まとめて処理）→ 1問ずつの時間計測 → GPU のメモリを空ける。
3. 7B の fp16 を確かめます: 必要量の計算、読み込み、1問の生成、まとめての生成。
4. 区間と対の比較を求め、グラフと入出力の例を示します。

T4 1枚に収まる大きさです（無料プランで割り当てられる GPU と同じ種類）。測定は有料プランの T4 で行いました。無料プランで最後まで切断されずに回るかは確かめていません。Hugging Face のトークンは要りません。

**英語版と日本語版の問題数の違い。**

| | 英語版 | 日本語版（クイック設定） |
|---|---|---|
| GSM8K | 192 問 | 64 問 |
| ARC-Challenge | 300 問 | 100 問 |
| T4 での所要時間 | 約 33 分 | 約 23 分 |

日本語版は区間が広くなります。下の表は英語版の結果です。日本語版で実行した結果は `results/quantization_cost_t4/ja/` にあります。

**結果**（Tesla T4、2026-11-28、torch 2.14.1、transformers 5.22.1、bitsandbytes 0.50.2、英語版の実行）:

| 設定 | GSM8K（95%区間） | ARC-Challenge（95%区間） | 読み込み直後 / ピークの GPU メモリ | 最初のトークン | 1問ずつ | まとめて（bs 64） |
|---|---|---|---|---|---|---|
| 1.5B fp16 | 70.8%（64.0〜76.8） | 76.3%（71.2〜80.8） | 3.09 / 4.54 GB | 33 ms | 33.9 tok/s | 368 tok/s |
| 1.5B int8 | 71.9%（65.1〜77.8） | 76.7%（71.6〜81.1） | 1.78 / 3.37 GB | 166 ms | 7.1 tok/s | 136 tok/s |
| 1.5B nf4 | 64.6%（57.6〜71.0） | 75.3%（70.2〜79.9） | 1.20 / 2.80 GB | 56 ms | 22.3 tok/s | 267 tok/s |
| 1.5B nf4 ＋ 二重量子化 | 63.5%（56.5〜70.0） | 75.0%（69.8〜79.6） | 1.14 / 2.74 GB | 63 ms | 22.4 tok/s | 263 tok/s |
| 7B int8 | 92.2%（87.5〜95.2） | 88.0%（83.8〜91.2） | 8.71 / 11.92 GB | 225 ms | 6.8 tok/s | 103 tok/s |
| 7B nf4 ＋ 二重量子化 | 93.2%（88.8〜96.0） | 88.7%（84.6〜91.8） | 5.55 / 8.37 GB | 223 ms | 19.3 tok/s | 124 tok/s |
| 7B fp16 | — | — | 読み込み後 15.24 GB（残り 0.24 GB） | — | 1問は動いた | 64問まとめるとメモリ不足 |

1.5B fp16 に対する GSM8K の差（同じ 192 問での対の比較）:

| 形式 | 差 | 95%区間 | 正誤が分かれた問題（fp16 だけ正解 / その形式だけ正解） | McNemar p |
|---|---|---|---|---|
| int8 | +1.0 ポイント | -4.2〜+6.2 | 13 / 15 | 0.85 |
| nf4 | -6.2 ポイント | -12.5〜0.0 | 26 / 14 | 0.08 |
| nf4 ＋ 二重量子化 | -7.3 ポイント | -14.1〜-1.0 | 28 / 14 | 0.044 |

ARC-Challenge では、1.5B のどの形式も fp16 との差は 1.3 ポイント以内で、ゼロと区別できる差はありませんでした。

![正解率と95%区間](results/quantization_cost_t4/fig_accuracy.png)
![速さ](results/quantization_cost_t4/fig_speed.png)
![GPU メモリ](results/quantization_cost_t4/fig_memory.png)

**わかったこと**
- **正しさ（1.5B）**:
  - 8bit では、どちらの課題でも差は見つかりませんでした。
  - 4bit では GSM8K が 6〜7 ポイント下がりました（NF4 ＋ 二重量子化 p = 0.044、NF4 p = 0.08。多重比較の補正なし）。ARC-Challenge での差は 1.3 ポイント以内でした。
  - NF4 に二重量子化を加えても、結果はほとんど変わりませんでした（GSM8K -1.0 ポイント）。
- **T4 での速さ**:
  - 1.5B では、4bit は fp16 より遅くなりました。1問ずつで約 3 分の 1 遅く（22.3 対 33.9 tok/s）、まとめて処理したときも 27〜29% 少ない量しか処理できませんでした。
  - LLM.int8 はどの測り方でも最も遅く、1問ずつでは fp16 の約 5 分の 1 でした。
  - 7B では、NF4 ＋ 二重量子化が int8 より、1問ずつで 2.9 倍、まとめて 1.2 倍速くなりました。
- **メモリ**:
  - 4bit で、1.5B の重みは 3.09 GB から 1.14〜1.20 GB に減りました。
  - 7B の fp16（重み 15.23 GB）は、15.64 GB の T4 に読み込めて1問は答えられましたが、64問まとめるとメモリが足りませんでした。この GPU で 7B を使うには 8bit か 4bit が必要です。
- **7B の 4bit 対 1.5B の fp16**: 7B の NF4 ＋ 二重量子化（5.55 GB）は、1.5B の fp16（3.09 GB）より GSM8K で 22.4 ポイント（95%区間 +15.6〜+29.2）、ARC-Challenge で 12.3 ポイント高い正解率でした。ただし、まとめて処理したときの速さは約 3 分の 1（124 対 368 tok/s）でした。

**限界**:
- GPU は1種類（有料プランの T4）、ライブラリの版も1組です。transformers の `generate` をそのまま使っています（推論サーバーや CUDA グラフは使っていません）。別の方式（GPTQ・AWQ・Marlin、llama.cpp）や、bf16 を速く計算できる GPU では、速さの順位が変わることがあります。
- 課題は英語の2つで、問題数は 192 問と 300 問です。数ポイントの差は見分けられず、「有意な差がない」は「差がない」という意味ではありません。日本語版の既定（64 問・100 問）では、区間がさらに広くなります。
- モデルは1系統で、生成は貪欲法だけです。GSM8K の指示は短い推論を求めるもので、答えは 512 トークンで打ち切ります（打ち切られたのは各形式で最大 2 問）。
- 7B fp16 の速さ（1問で 8.9 tok/s）は最初の呼び出しの準備時間を含むので、ほかの行とは比べられません。
- この結果は、これらのモデル・課題・版での話です。「4bit で十分」「4bit は常に遅い」という一般的な結論は示していません。

**ライセンス**（2026-11-28 に確認）:
- Qwen2.5-1.5B-Instruct: Apache-2.0（https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct の `LICENSE`）
- Qwen2.5-7B-Instruct: Apache-2.0（https://huggingface.co/Qwen/Qwen2.5-7B-Instruct の `LICENSE`）
- GSM8K: MIT（https://huggingface.co/datasets/openai/gsm8k。予備の取得先 https://github.com/openai/grade-school-math も MIT）
- ARC-Challenge: CC BY-SA 4.0（https://huggingface.co/datasets/allenai/ai2_arc）。保存した予測には、ARC の問題文は含めず、問題 ID と選択肢の記号だけを入れています。
- モデルの重みとデータは実行時にダウンロードし、リポジトリには含めていません。

## ライセンス

- コード（ノートブック）: [MIT License](LICENSE)
- モデル: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)・[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) は Apache License 2.0（2026-11-28 に Hugging Face のモデルページと `LICENSE` ファイルで確認）。モデルの重みはこのリポジトリに含みません。実行時に Hugging Face から取得します。
- データ: メールと正解はノートブックのコードが作る架空のものです。`data/` の教師の答えは Qwen2.5-7B-Instruct の出力です。
- モデルとデータ: 各ノートブックの節と、ノートブックの中に書いてあります。
- 保存してある出力に写っている、ほかの人のデータの文（2026-12-11 に各配布元で確認）:
  - [`rag_retrieval_reranker_ja.ipynb`](rag_retrieval_reranker_ja.ipynb)（英語版も）と `results/rag_retrieval_reranker/metrics.json`（`ja/` も）には、SciFact と SciDocs（Allen Institute for AI）の質問文・論文タイトル・要旨の書き出しの例が少数入っています。SciFact の主張は CC BY 4.0、SciFact の要旨（S2ORC の一部）は ODC-By 1.0（[`LICENSE.md`](https://github.com/allenai/scifact/blob/master/LICENSE.md)）。SciDocs は CC BY 4.0（[`LICENSE`](https://github.com/allenai/scidocs/blob/master/LICENSE)）。取得には BEIR のコピー（[BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact)・[BeIR/scidocs](https://huggingface.co/datasets/BeIR/scidocs)）を使い、そのカードの表示は CC BY-SA 4.0 です。これらの抜粋は MIT ではなく、元のライセンスのままです。再利用するときは出どころを示してください。
  - [`quantization_cost_t4_ja.ipynb`](quantization_cost_t4_ja.ipynb)（英語版も）には、GSM8K（OpenAI、[MIT](https://github.com/openai/grade-school-math/blob/master/LICENSE)）の問題文が数問、モデルの答えと並んで入っています。`results/quantization_cost_t4/predictions/` にあるのは、GSM8K はモデルの答えと正解の数、ARC-Challenge（CC BY-SA 4.0）は問題の番号と選択肢の記号だけで、ARC の問題文は入っていません。
  - CIFAR-10: 画像は入っていません（上の能動学習の節を参照）。配布元にライセンスの記載が無いデータです。使うときは技術報告 *Learning Multiple Layers of Features from Tiny Images*（A. Krizhevsky, 2009）を引用してください。
- グラフの日本語の文字は Noto Sans CJK（SIL Open Font License 1.1）で描いています。フォントのファイルは入っていません。
