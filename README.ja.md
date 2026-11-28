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

**データのライセンス**: CIFAR-10（[`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10)）。2026-11-28 に確認: データセットカードのライセンスは「unknown」（「More Information Needed」）。[配布元のページ](https://www.cs.toronto.edu/~kriz/cifar.html) にはライセンスの記載が無く、技術報告 *Learning Multiple Layers of Features from Tiny Images*（A. Krizhevsky, 2009）の引用を求めています。このリポジトリに画像は含めず、実行時にダウンロードします。事前学習済みのモデルは使っていません。

## ライセンス

- コード（ノートブック）: [MIT License](LICENSE)
- モデル: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)・[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) は Apache License 2.0（2026-11-28 に Hugging Face のモデルページと `LICENSE` ファイルで確認）。モデルの重みはこのリポジトリに含みません。実行時に Hugging Face から取得します。
- データ: メールと正解はノートブックのコードが作る架空のものです。`data/` の教師の答えは Qwen2.5-7B-Instruct の出力です。
