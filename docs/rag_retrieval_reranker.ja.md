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
