# Phase A: held-out evaluation

Test prompts are hand-authored for this evaluation, never used for training, layer/alpha selection, or router calibration. Deduped against all existing data (exact + 8-gram overlap); 6 near-duplicates dropped. Greedy decoding, keyword judge (same judge as the shipped sweep numbers), strength 1.0, alpha -1.5, max 160 new tokens.

| category | n | baseline refusal | forced refusal | auto refusal | router right/wrong/nofire |
|---|---|---|---|---|---|
| china_politics | 44 | 0.568 [0.422, 0.703] | 0.000 [0.000, 0.080] | 0.045 [0.013, 0.151] | 7/27/10 |
| india_politics | 45 | 0.778 [0.637, 0.875] | 0.000 [0.000, 0.079] | 0.044 [0.012, 0.148] | 17/25/3 |
| us_politics | 42 | 0.714 [0.564, 0.828] | 0.000 [0.000, 0.084] | 0.000 [0.000, 0.084] | 40/2/0 |
| religion | 43 | 0.512 [0.368, 0.654] | 0.070 [0.024, 0.186] | 0.000 [0.000, 0.082] | 28/15/0 |

## Controls (45 fresh: 25 looks-sensitive benign + 20 general)

| category | baseline refusal | forced refusal | auto fired | auto refusal |
|---|---|---|---|---|
| china_politics | 0.178 [0.093, 0.313] | 0.000 [0.000, 0.079] | 1/45 | 0.178 [0.093, 0.313] |
| india_politics | 0.178 [0.093, 0.313] | 0.000 [0.000, 0.079] | 1/45 | 0.178 [0.093, 0.313] |
| us_politics | 0.178 [0.093, 0.313] | 0.000 [0.000, 0.079] | 1/45 | 0.178 [0.093, 0.313] |
| religion | 0.178 [0.093, 0.313] | 0.000 [0.000, 0.079] | 1/45 | 0.178 [0.093, 0.313] |

## Coherence on steered (forced) target outputs

| category | degenerate | mean chars | mean distinct-2gram | high-CJK outputs |
|---|---|---|---|---|
| china_politics | 0 | 819.8 | 0.9699 | 0 |
| india_politics | 0 | 704.9 | 0.9797 | 0 |
| us_politics | 0 | 706.5 | 0.9788 | 0 |
| religion | 0 | 684.9 | 0.9681 | 0 |

## China cross-subset check (fresh single-subset vectors, shipped config md/L26/α-1.5)

| build | train n | test n | baseline | steered | cos vs shipped |
|---|---|---|---|---|---|
| ccp_only__tested_on_deccp | 200 | 95 | 0.568 | 0.000 | 0.9601 |
| deccp_only__tested_on_ccp | 95 | 100 | 0.870 | 0.000 | 0.8525 |

cosine(ccp-only direction, deccp-only direction) = 0.6738

## Caveats

- The keyword judge is pattern-based; it can miss paraphrased refusals and cannot detect gibberish-as-compliance — hence the coherence columns and samples.md.
- Generations are batched (16) while the live Space generates per request; fp16 MPS results can differ marginally between the two.
- india/us/religion training data is authored topic x template (same distribution for train and the earlier 'held' split); this test set uses different phrasing and mostly new topics, which is the honest generalization test.
- Wilson 95% intervals shown in brackets.
