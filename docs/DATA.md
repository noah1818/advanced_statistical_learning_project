# Data: format, pitfalls and decisions

Numbers in this file refer to the first recording (2026-11-30, 13.7 h, 15 046 580 rows, 165 contracts).
The data used for the hand-in (until 2026-12-02 14:55 UTC, 740 contracts) are summarized in the README.

## Columns of `btc5m_data.csv.gz`

| Column | Meaning |
|---|---|
| `recv_ms` | local receipt time; the only clock the models see |
| `server_ms` | venue time, diagnostics only (0 for Binance BBO) |
| `type`, `venue` | `bbo` or `trade`; `predictfun` or `binance_spot` |
| `window_start_ms`, `window_end_ms` | five-minute window active **at receipt** |
| `strike` | c_k, empty until known |
| `market_id` | predict.fun market, empty for Binance |
| `bid`, `bid_size`, `ask`, `ask_size` | BBO rows; predict.fun rows are the Up book |
| `price`, `size`, `side` | trade rows; `side` is e.g. `up_buy` or `down_sell` |

## Pitfalls and how the code handles them

| Observation | Handling |
|---|---|
| Quotes of the **next** market appear from about t = 213 s, quotes of the **previous** one for a few seconds after the open | contracts are identified by `market_id`, never by window alone; otherwise the model would see the settled price of the previous market |
| The strike arrives about 3 s after the open (occasionally later, up to 33 s) | `spot_rel_strike` is missing before that and flagged |
| No outcome is recorded | official outcomes are downloaded (below); fallback `Y_k = 1{c_{k+1} > c_k}`, which agrees with the official outcome in 164 of 164 cases |
| Two consecutive strikes are exactly equal (twice) | genuine ties: officially settled 50/50, excluded as Flat |
| The recorded strike equals the Binance mid at the open in 135 of 165 rounds | the strike is predict.fun's `startPrice`, fed by Chainlink (`priceFeedProvider: CHAINLINK`); Binance is close but not identical |
| An empty side of the Up book is stored as price 0, size 0 | replaced by the end point 0 or 1 of the tick grid (Eq. 1) and flagged |
| predict.fun trades arrive about 2.3 s after execution, some much later (backfill on joining a market) | used at receipt time, as they would be live |
| Down-token trades are quoted in Down prices | only sizes enter the features (Eq. 8) |
| 97% of predict.fun trades are labelled `sell` | not an imbalance: `side` is the taker direction on the maker's own token, and makers almost always rest bids (Up or Down). On the Up axis buying is `up_buy` + `down_sell` (299 399 rows), selling is `up_sell` + `down_buy` (300 555 rows). Signed flow is possible but not a feature, because Eq. 8 is unsigned |
| Identical trade rows occur | kept: the recorder removes repeated deliveries by taker and maker hash, so they are separate fills. After a recorder restart this memory is empty and up to 100 trades per live market may be written twice |
| Trades are polled (newest 100 matches, 400 ms) | a burst of more than 100 matches between two polls of a market would be incomplete |
| The file ends inside a gzip block | all complete rows are kept |
| Receipt times occasionally step back by 1 ms | sorted by receipt time, ties by row order |

## Official outcomes

`python run.py resolutions` downloads them from the predict.fun API into `data/resolutions.csv`,
then rebuilds the datasets. They override the strike chain. Known markets are not requested again.
The key comes from `PREDICT_API_KEY` or from the collector's `.env` (`COLLECTOR_ENV_PATH` in
`config.py`). Requests run at 40 per minute because the live recorder shares the rate limit: expect
about 7 minutes per day of data.

Ties: the API reports `resolution.name = "Up"` but marks **both** outcomes as `WON`. The code relies
on the outcome statuses, so ties become `flat`.

## Validity rule (fixed before looking at outcomes)

A contract is excluded if **both** venues were silent for more than 10 s within [0, τ] (recorder
down), if it settled Flat, or if it has no label. A stale or missing quote of one venue does not
exclude a contract: the fallbacks of Section 2.2 apply. Counts, including fallback frequencies, are
written to `data/datasets/report.json`. Validity is judged up to the largest candidate τ (240 s), so every
τ uses the same contracts. In the first recording no contract needed a fallback, so
the fallback flag is constant there.

`prepare` also checks that every predict.fun price lies on the 0.01 tick grid and warns otherwise.

## Constants of Section 2.2

| Constant | Value | Reason |
|---|---|---|
| ε = Δ/2 | 0.005 | observed tick Δ = 0.01 |
| stale-quote threshold | 5 s since the last BBO change | largest age in training and validation: 0.42 s |
| volatility floor s_min | 5e-6 per √s | below the smallest training/validation value (1.3e-5) |

## Choices the paper leaves open

* A binary spread and the microprice were tested and not adopted (side study, removed after commit 29b7c90).
* The initial state at u_0 may come from pre-open quotes of the same market.
* Volumes enter as log(1 + V). Missing values become the training mean; flags keep the information.
* One contract is dropped at each split boundary (purge).
* A one-sided Up book counts as a valid quote (end point of the tick grid); a crossed book does not.
* Epoch 0 is an eligible checkpoint. The residual network then equals the reference, so training that
  only hurts validation BCE falls back to it. `share_epoch_0` reports how often this happens.
* The volatility in Eq. 9 always uses 1 s returns (`DIFFUSION_STEP_S`), whatever the feature step h.
  1 s was chosen on rolling folds among 1 ms to 1 min (side study, removed after commit 29b7c90).
* The ordinary MLP keeps p⁰ as an input feature, has no offset and a Glorot-initialized output layer.
* B0 networks share the recipe that R0 selected for the residual MLP, except that the linear
  correction may train for 2000 epochs (Table 1: 150) because it is convex and converges slowly.
* N1F, N2F, C1F and C2F take 1000 optimizer steps and keep the last model (no early stopping).
* All grids are wider than in the paper, see `experiments/definitions.py`. Weight decay is limited to
  learning rate · λ <= 1, because beyond that AdamW flips the sign of the weights at every step.
* `aggregation = "mean"` replaces the previous-tick value of mids, spreads and imbalances by the
  time-weighted mean over (u_{j-1}, u_j]. Flags and volumes are unchanged, entry j = 0 stays the previous
  tick, and the reference probability always uses the quote at τ.
* The recalibrated reference is an unpenalized maximum-likelihood fit on training data.
* Density tertiles use the full training split, also for the smaller subsets of C2.
* C2 subsets take every 4th, every 2nd or every contract: nested, and covering the same period.
* SAM perturbs weights and biases of the correction; weight decay stays in the AdamW step.

## Interim look at test contracts (2026-12-01)

At the authors' request, the 83 contracts that then formed the test period were scored once
(`experiments/interim_test.py`). `INTERIM_TEST_END_MS` in `config.py` forces the final test period to
start after them. Report this in the paper.
