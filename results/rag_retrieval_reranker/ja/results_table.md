### scifact

| method                          |   nDCG@10 | nDCG@10 95% CI   |   Recall@10 |   Recall@100 |   MRR@10 |   ms/query (median) |   ms/query (p90) |
|:--------------------------------|----------:|:-----------------|------------:|-------------:|---------:|--------------------:|-----------------:|
| BM25                            |     0.68  | 0.635-0.723      |       0.809 |        0.932 |    0.644 |                12.5 |             19.7 |
| Dense                           |     0.713 | 0.669-0.755      |       0.836 |        0.942 |    0.682 |                 8.4 |              9   |
| Hybrid                          |     0.723 | 0.681-0.763      |       0.867 |        0.968 |    0.684 |                22   |             29.2 |
| Hybrid > MiniLM-L6 @10          |     0.716 | 0.674-0.757      |       0.867 |        0.968 |    0.677 |                55.5 |             67.3 |
| Hybrid > MiniLM-L6 @20          |     0.705 | 0.662-0.747      |       0.85  |        0.968 |    0.668 |                98.6 |            119.3 |
| Hybrid > MiniLM-L6 @50          |     0.695 | 0.650-0.738      |       0.829 |        0.968 |    0.662 |               146.6 |            164   |
| Hybrid > MiniLM-L6 @100         |     0.686 | 0.640-0.730      |       0.802 |        0.968 |    0.657 |               292.2 |            404.3 |
| Hybrid > bge-reranker-base @10  |     0.735 | 0.693-0.774      |       0.867 |        0.968 |    0.7   |                94.5 |            102.4 |
| Hybrid > bge-reranker-base @20  |     0.735 | 0.693-0.775      |       0.871 |        0.968 |    0.698 |               175.3 |            194.6 |
| Hybrid > bge-reranker-base @50  |     0.722 | 0.678-0.764      |       0.854 |        0.968 |    0.687 |               407.9 |            447.2 |
| Hybrid > bge-reranker-base @100 |     0.714 | 0.670-0.756      |       0.844 |        0.968 |    0.681 |               818.3 |            943.2 |

### scidocs

| method                          |   nDCG@10 | nDCG@10 95% CI   |   Recall@10 |   Recall@100 |   MRR@10 |   ms/query (median) |   ms/query (p90) |
|:--------------------------------|----------:|:-----------------|------------:|-------------:|---------:|--------------------:|-----------------:|
| BM25                            |     0.148 | 0.136-0.161      |       0.156 |        0.349 |    0.26  |                52.4 |             89   |
| Dense                           |     0.205 | 0.191-0.220      |       0.217 |        0.459 |    0.348 |                 8.5 |              8.9 |
| Hybrid                          |     0.192 | 0.179-0.206      |       0.201 |        0.45  |    0.332 |                61.7 |             98.1 |
| Hybrid > MiniLM-L6 @10          |     0.186 | 0.173-0.200      |       0.201 |        0.45  |    0.318 |                93.6 |            134.7 |
| Hybrid > MiniLM-L6 @20          |     0.179 | 0.165-0.192      |       0.192 |        0.45  |    0.305 |               132.7 |            165.2 |
| Hybrid > MiniLM-L6 @50          |     0.171 | 0.157-0.184      |       0.18  |        0.45  |    0.297 |               181.7 |            212.3 |
| Hybrid > MiniLM-L6 @100         |     0.168 | 0.155-0.181      |       0.177 |        0.45  |    0.295 |               319.2 |            418.7 |
| Hybrid > bge-reranker-base @10  |     0.188 | 0.175-0.202      |       0.201 |        0.45  |    0.321 |               137   |            174.7 |
| Hybrid > bge-reranker-base @20  |     0.176 | 0.163-0.190      |       0.189 |        0.45  |    0.303 |               201.7 |            237.2 |
| Hybrid > bge-reranker-base @50  |     0.164 | 0.151-0.176      |       0.174 |        0.45  |    0.285 |               445.5 |            494.2 |
| Hybrid > bge-reranker-base @100 |     0.155 | 0.143-0.168      |       0.165 |        0.45  |    0.272 |               829.6 |            927.8 |

### paired nDCG@10 differences

| dataset   | A                               | B                       |   mean A-B | 95% CI             |   A better |   same |   B better | CI excludes 0   |
|:----------|:--------------------------------|:------------------------|-----------:|:-------------------|-----------:|-------:|-----------:|:----------------|
| scifact   | Dense                           | BM25                    |     0.033  | -0.0008 to +0.0663 |         75 |    174 |         51 | False           |
| scifact   | Hybrid                          | Dense                   |     0.0105 | -0.0128 to +0.0343 |         64 |    187 |         49 | False           |
| scifact   | Hybrid                          | BM25                    |     0.0435 | +0.0214 to +0.0650 |         77 |    200 |         23 | True            |
| scifact   | Hybrid > MiniLM-L6 @10          | Hybrid                  |    -0.0071 | -0.0292 to +0.0152 |         44 |    199 |         57 | False           |
| scifact   | Hybrid > MiniLM-L6 @20          | Hybrid                  |    -0.0186 | -0.0445 to +0.0071 |         52 |    184 |         64 | False           |
| scifact   | Hybrid > MiniLM-L6 @50          | Hybrid                  |    -0.0283 | -0.0557 to -0.0009 |         49 |    180 |         71 | True            |
| scifact   | Hybrid > MiniLM-L6 @100         | Hybrid                  |    -0.0375 | -0.0663 to -0.0090 |         48 |    179 |         73 | True            |
| scifact   | Hybrid > bge-reranker-base @10  | Hybrid                  |     0.0114 | -0.0069 to +0.0302 |         48 |    212 |         40 | False           |
| scifact   | Hybrid > bge-reranker-base @20  | Hybrid                  |     0.0113 | -0.0132 to +0.0364 |         51 |    199 |         50 | False           |
| scifact   | Hybrid > bge-reranker-base @50  | Hybrid                  |    -0.0016 | -0.0280 to +0.0244 |         48 |    194 |         58 | False           |
| scifact   | Hybrid > bge-reranker-base @100 | Hybrid                  |    -0.009  | -0.0359 to +0.0179 |         48 |    192 |         60 | False           |
| scifact   | Hybrid > MiniLM-L6 @100         | Dense                   |    -0.0269 | -0.0552 to +0.0017 |         50 |    184 |         66 | False           |
| scifact   | Hybrid > bge-reranker-base @100 | Dense                   |     0.0015 | -0.0268 to +0.0305 |         57 |    185 |         58 | False           |
| scifact   | Hybrid > bge-reranker-base @100 | Hybrid > MiniLM-L6 @100 |     0.0285 | +0.0009 to +0.0566 |         66 |    187 |         47 | True            |
| scidocs   | Dense                           | BM25                    |     0.0573 | +0.0470 to +0.0679 |        436 |    381 |        183 | True            |
| scidocs   | Hybrid                          | Dense                   |    -0.0134 | -0.0208 to -0.0059 |        262 |    424 |        314 | True            |
| scidocs   | Hybrid                          | BM25                    |     0.044  | +0.0377 to +0.0502 |        437 |    457 |        106 | True            |
| scidocs   | Hybrid > MiniLM-L6 @10          | Hybrid                  |    -0.0057 | -0.0100 to -0.0015 |        198 |    522 |        280 | True            |
| scidocs   | Hybrid > MiniLM-L6 @20          | Hybrid                  |    -0.0135 | -0.0199 to -0.0072 |        223 |    453 |        324 | True            |
| scidocs   | Hybrid > MiniLM-L6 @50          | Hybrid                  |    -0.0215 | -0.0288 to -0.0142 |        218 |    432 |        350 | True            |
| scidocs   | Hybrid > MiniLM-L6 @100         | Hybrid                  |    -0.0238 | -0.0312 to -0.0164 |        215 |    433 |        352 | True            |
| scidocs   | Hybrid > bge-reranker-base @10  | Hybrid                  |    -0.004  | -0.0089 to +0.0007 |        220 |    501 |        279 | False           |
| scidocs   | Hybrid > bge-reranker-base @20  | Hybrid                  |    -0.0158 | -0.0229 to -0.0088 |        222 |    433 |        345 | True            |
| scidocs   | Hybrid > bge-reranker-base @50  | Hybrid                  |    -0.0285 | -0.0369 to -0.0201 |        213 |    409 |        378 | True            |
| scidocs   | Hybrid > bge-reranker-base @100 | Hybrid                  |    -0.0369 | -0.0456 to -0.0281 |        198 |    406 |        396 | True            |
| scidocs   | Hybrid > MiniLM-L6 @100         | Dense                   |    -0.0372 | -0.0467 to -0.0276 |        218 |    398 |        384 | True            |
| scidocs   | Hybrid > bge-reranker-base @100 | Dense                   |    -0.0502 | -0.0604 to -0.0401 |        196 |    382 |        422 | True            |
| scidocs   | Hybrid > bge-reranker-base @100 | Hybrid > MiniLM-L6 @100 |    -0.013  | -0.0202 to -0.0059 |        222 |    471 |        307 | True            |
