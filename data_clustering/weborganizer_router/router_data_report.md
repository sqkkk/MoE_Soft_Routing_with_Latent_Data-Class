# WebOrganizer Latent Router Data Report

## Scale

- Selected shards: `1000`
- Compressed document cache: `28.74 GiB`
- Indexed documents from selected shards: `18174154`
- Body-scanned documents for this balanced split: `405141`
- Filter-passing documents: `327254`
- Written router examples: `153600`
- Splits: `{'train': 120000, 'test': 16800, 'val': 16800}`

## Router Targets

- Primary latent class: WebOrganizer official `domains_clusters-k24`.
- Fine latent class candidate: WebOrganizer official `domains_clusters-k576`.
- Auxiliary diagnostics: `domains_topics`, `domains_formats`, token counts, language confidence, quality flags.
- The output posterior is centroid based and should be treated as a soft prior `p(c|x)`, not as a hard expert pool.

## Centroid Router Evaluation

| split | n | k24 top1 | k24 top3 | k24 top8 | avg k24 conf | official k24 coverage | predicted k24 coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 120000 | 0.610 | 0.842 | 0.951 | 0.065 | 24 | 24 |
| val | 16800 | 0.595 | 0.832 | 0.947 | 0.065 | 24 | 24 |
| test | 16800 | 0.594 | 0.828 | 0.945 | 0.065 | 24 | 24 |

## k24 Class Coverage

| k24 | examples | top terms |
|---:|---:|---|
| 0 | 6400 | `said`, `his`, `they`, `her`, `who`, `she`, `we`, `but`, `had`, `police`, `been`, `after`, `one`, `more`, `county`, `all` |
| 1 | 6400 | `we`, `my`, `but`, `our`, `his`, `god`, `all`, `they`, `what`, `one`, `who`, `me`, `so`, `when`, `us`, `life` |
| 2 | 6400 | `we`, `our`, `event`, `all`, `more`, `new`, `pm`, `day`, `year`, `th`, `up`, `1`, `events`, `out`, `00`, `30` |
| 3 | 6400 | `we`, `our`, `more`, `new`, `all`, `business`, `data`, `company`, `which`, `services`, `technology`, `information`, `system`, `they`, `one`, `management` |
| 4 | 6400 | `1`, `we`, `our`, `2`, `product`, `5`, `all`, `3`, `more`, `4`, `price`, `if`, `shipping`, `no`, `up`, `one` |
| 5 | 6400 | `we`, `my`, `all`, `our`, `but`, `so`, `more`, `out`, `one`, `they`, `if`, `up`, `like`, `1`, `new`, `these` |
| 6 | 6400 | `music`, `his`, `we`, `but`, `all`, `new`, `one`, `my`, `more`, `out`, `they`, `like`, `album`, `up`, `so`, `song` |
| 7 | 6400 | `we`, `his`, `they`, `said`, `but`, `who`, `more`, `would`, `all`, `new`, `one`, `our`, `which`, `people`, `been`, `what` |
| 8 | 6400 | `car`, `we`, `all`, `new`, `more`, `but`, `if`, `our`, `1`, `one`, `up`, `vehicle`, `they`, `my`, `out`, `so` |
| 9 | 6400 | `health`, `more`, `we`, `they`, `if`, `but`, `my`, `may`, `all`, `our`, `one`, `when`, `which`, `what`, `care`, `medical` |
| 10 | 6400 | `if`, `we`, `1`, `but`, `all`, `2`, `more`, `new`, `use`, `my`, `so`, `one`, `which`, `3`, `do`, `there` |
| 11 | 6400 | `game`, `games`, `all`, `but`, `we`, `more`, `one`, `if`, `new`, `2`, `they`, `up`, `play`, `1`, `out`, `3` |
| 12 | 6400 | `1`, `2`, `my`, `but`, `we`, `all`, `so`, `food`, `if`, `they`, `3`, `4`, `more`, `one`, `recipe`, `out` |
| 13 | 6400 | `her`, `his`, `but`, `she`, `my`, `we`, `they`, `all`, `who`, `one`, `like`, `out`, `up`, `so`, `more`, `what` |
| 14 | 6400 | `my`, `we`, `art`, `all`, `but`, `more`, `one`, `our`, `so`, `they`, `new`, `his`, `out`, `like`, `work`, `if` |
| 15 | 6400 | `students`, `school`, `we`, `university`, `our`, `education`, `more`, `all`, `program`, `college`, `they`, `student`, `new`, `who`, `year`, `research` |
| 16 | 6400 | `we`, `our`, `but`, `more`, `all`, `food`, `they`, `one`, `out`, `wine`, `new`, `my`, `up`, `there`, `so`, `like` |
| 17 | 6400 | `his`, `but`, `we`, `game`, `team`, `season`, `they`, `1`, `first`, `said`, `all`, `out`, `up`, `one`, `2`, `two` |
| 18 | 6400 | `we`, `if`, `they`, `more`, `what`, `do`, `but`, `how`, `all`, `time`, `when`, `one`, `our`, `get`, `so`, `out` |
| 19 | 6400 | `book`, `her`, `my`, `his`, `but`, `she`, `one`, `all`, `we`, `they`, `what`, `out`, `more`, `so`, `who`, `books` |
| 20 | 6400 | `more`, `we`, `market`, `year`, `1`, `new`, `but`, `said`, `which`, `company`, `they`, `up`, `2`, `all`, `than`, `our` |
| 21 | 6400 | `we`, `our`, `all`, `hotel`, `more`, `one`, `there`, `but`, `up`, `out`, `1`, `if`, `time`, `so`, `2`, `they` |
| 22 | 6400 | `we`, `our`, `home`, `all`, `more`, `if`, `us`, `1`, `service`, `information`, `services`, `new`, `business`, `property`, `2`, `any` |
| 23 | 6400 | `my`, `we`, `so`, `but`, `me`, `all`, `out`, `up`, `one`, `just`, `they`, `had`, `like`, `what`, `time`, `she` |

## Outputs

- `train`: `C:\Users\shiqk\Desktop\qwen3\c3\moe\data_clustering\weborganizer_router\splits\router_train.jsonl`
- `val`: `C:\Users\shiqk\Desktop\qwen3\c3\moe\data_clustering\weborganizer_router\splits\router_val.jsonl`
- `test`: `C:\Users\shiqk\Desktop\qwen3\c3\moe\data_clustering\weborganizer_router\splits\router_test.jsonl`
- `centroids`: `C:\Users\shiqk\Desktop\qwen3\c3\moe\data_clustering\weborganizer_router\router_model\weborganizer_centroid_router.npz`
- `router`: `C:\Users\shiqk\Desktop\qwen3\c3\moe\data_clustering\weborganizer_router\router_model\weborganizer_latent_router.py`
- `top_terms`: `C:\Users\shiqk\Desktop\qwen3\c3\moe\data_clustering\weborganizer_router\router_model\k24_top_terms.json`

## Readiness Notes

- This package is directly usable to train a neural class router: use `text -> official_k24` and optionally distill `p_k24_top`.
- The provided centroid router can be used immediately as a non-neural `p(c|x)` initializer/baseline.
- In the MoE model, inject `p(c|x)` as an additive router-logit prior; do not constrain tokens to a hard expert pool.
