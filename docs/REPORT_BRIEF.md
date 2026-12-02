# Technical brief for rewriting the report

Source: the code in this repository (config.py, experiments/, training/, model/) and the result
files in results/. Every number below is marked with the evaluation set it comes from:
**[val]** = validation period, **[roll]** = rolling folds on train+validation,
**[test]** = final test (NOT run yet). Numbers in {{...}} are filled after the current rerun.

## Instructions for rewriting (for ChatGPT)

- Prof. Torge's rules: **max. 5 pages in total**, answer the Section 2 questions directly,
  two questions per partner with their settings, results as **plots + brief description**,
  bullet points allowed.
- Structure: 1 Common work (four questions as headings) → 2 Noah: N1, N2 → 3 Carl: C1, C2 →
  4 Joint hyperparameter optimization → 5 Conclusion and limitations → References.
- Each question N1/N2/C1/C2 has the same five blocks, mostly bullets:
  **Question · Setting (grid, what is fixed) · Method (1–2 equations) · Result (numbers + figure) · Answer (1–3 sentences)**.
- Stay mathematical, but keep only the equations needed:
  data/labels (Eq. Y_k), the representation X_k = vec(z_0,…,z_N), p⁰ and Eq. 9,
  the residual model σ(αz⁰ + β + g_θ(X)), BCE, the AdamW update, the SAM perturbation,
  inverted dropout, the parameter count, the density-group BCE.
  Drop: tick-grid set notation, the 13-dim state vector, the filtration discussion, Eq. 8.
- Do not invent numbers. Use \todo{} for anything missing. Do not overstate significance:
  an effect counts only if its 95% block-bootstrap interval excludes 0.
- Never mix up [val], [roll] and [test]. The final test has not been run.
- Focus: regularization, hyperparameter optimization, generalization. No trading.

---

## 1 Common work

### 1.1 What is the task?
- Binary probability prediction (classification with BCE). One unit = one 5-minute
  BTC Up/Down contract k on predict.fun.
- Y_k = 1{P^CL_k(δ) > P^CL_k(0)}, δ = 300 s. Flat rounds (tie: both outcomes pay out) are excluded.
- Predict P(Y_k = 1 | X_k) at the cutoff τ = 120 s using only data received up to τ.
- The market's own Up mid-price is a strong reference p⁰_k. The question is whether a
  regularized MLP can generalize **beyond** this reference, and how its hyperparameters
  behave. No trading strategy.

### 1.2 What data is used?
- Own recording (Go recorder on AWS Tokyo): predict.fun Up-token best bid/ask with sizes,
  predict.fun trades (polled, newest 100 matches, ≈2.3 s delay), Binance BTC/USDT best bid/ask
  and trades (streamed). One gzip CSV, {{size}} GB, {{rows}} events,
  {{first date}} – {{last date}}.
- Labels: official outcomes from the predict.fun API. The labels computed from our own strike
  and spot recording agree in {{n/n}} cases.
- Contracts: {{recorded}} recorded, {{flat}} Flat, {{gaps}} lost to recorder gaps (both venues
  silent > 10 s before τ) → **{{usable}} usable**.
- Split (chronological, contracts): 60/20/20 → train {{n_train}}, validation {{n_val}},
  test {{n_test}}; one contract purged at each boundary.
- The 83 contracts of an earlier interim test look (up to {{interim end date}}) are excluded
  from the final test period (enforced in code).
- Features per grid point u_j = j·h, j = 0…N, N = τ/h (11 per point):
  Up mid, Up spread, Up imbalance (B−A)/(B+A), one-sided-book flag, Up-missing flag,
  spot/strike − 1, strike-missing flag, spot imbalance, spot-missing flag,
  log(1 + Up trade volume in (u_{j−1}, u_j]), log(1 + spot trade volume).
  Plus p⁰ and a fallback flag once → d = 11(N+1) + 2.
- Value at u_j: previous tick (last observation, never future data) or the time-weighted mean
  over (u_{j−1}, u_j]; h ∈ {1, 2, 5, 10, 20, 30, 60} s and the aggregation are chosen on
  validation (R0). Selected: {{h}} s, {{aggregation}} → d = {{d}}.
- Reference p⁰_k = C_ε(Up mid at τ), ε = Δ/2 = 0.005, tick Δ = 0.01, if the quote is valid and
  younger than 5 s; otherwise C_ε(diffusion benchmark); otherwise the train Up rate.
  Fallbacks used: {{fallbacks}}.
- Diffusion benchmark (Eq. 9): p = Φ(log(m^S_τ/c_k) / (ŝ_k √(δ−τ))), with
  ŝ²_k = max(s²_min, (1/τ) Σ r²) from **1 s** log-returns of the spot mid on [0, τ],
  s_min = 5·10⁻⁶ /√s.
- Observation density K_k = number of predict.fun quote changes + trades before τ.
  Groups: tertiles of K_k on train (thresholds {{t1}}, {{t2}}), frozen.
- Standardization and imputation fitted on train only.

### 1.3 What model is trained?
- Market-residual MLP (FFN): p̂_k = σ(α z⁰_k + β + g_θ(X_k)), z⁰ = logit(p⁰),
  g_θ = W³ ReLU(W² ReLU(W¹X + b¹) + b²), baseline widths d → 32 → 16 → 1.
- Init: He normal for hidden layers, W³ = 0, α = 1, β = 0 ⇒ the untrained network predicts
  exactly p⁰. No output bias (β is the intercept).
- Weight decay, dropout and SAM act only on the correction weights; α and β are only trained.
- Comparison models: constant (train Up rate), market reference p⁰, recalibration
  σ(αz⁰ + β), diffusion benchmark, linear correction σ(αz⁰ + β + wᵀX) (up to 2,000 epochs),
  ordinary MLP (same hidden layers, Glorot output layer with bias, no offset).
- Parameter count: dim = Σ_ℓ (n_{ℓ−1} + 1) n_ℓ − 1 + 2.

### 1.4 Basic setting for training and testing
- Loss: BCE with logits; metrics: BCE (main), Brier score, gap G = BCE_test − BCE_train.
- Baseline (Table 1): AdamW, lr 10⁻³, batch 128 contracts, λ = 10⁻³, dropout 0, patience 15,
  max 150 epochs, SAM ρ = 0, τ = 120 s.
- Early stopping on validation BCE, best checkpoint restored; epoch 0 (= p⁰) is an eligible
  checkpoint.
- Fixed-step runs: every question repeated with exactly 1,000 optimizer steps, no early
  stopping, last model kept ⇒ isolates the regularizer from early stopping.
- Five seeds (0–4), identical for every configuration; reported values are means over seeds.
- Uncertainty: paired moving-block bootstrap over contracts (block 12 contracts = 1 h),
  95% interval of the BCE difference to the market reference.
- Rolling folds: expanding window on train+validation, first 40% as initial training,
  5 consecutive scored blocks, 1 contract purged.
- Software: Python, PyTorch, Optuna; public code {{repo link}}; one notebook per question.

---

## 2 Noah

### N1 — Does decoupled weight decay improve out-of-sample BCE?
- Setting: λ ∈ {0, 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1, 10, 30, 100}, all else baseline;
  constraint lr·λ ≤ 1. Grid extended after the first validation results.
- Method: AdamW step θ ← θ − η(m̂/(√v̂ + ε) + λθ), i.e. decay separate from the adaptive
  gradient step, unlike L2 in Adam [Loshchilov & Hutter].
- Results: {{early-stopped: best λ, Δ vs market [CI] (val)}}; {{fixed steps: λ = 0 vs λ = 100 (val)}};
  {{by density group}}.
- Answer: {{}}.

### N2 — Does SAM improve generalization?
- Setting: ρ ∈ {0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2, 5}; only θ is perturbed.
- Method: ε* = ρ g/‖g‖₂, g = ∇_θ R_B; the gradient at θ + ε* is passed to AdamW (2 passes per step).
- Results: {{early-stopped}}, {{fixed steps}}, {{runtime factor}}.
- Answer: {{}}.

## 3 Carl

### C1 — How do dropout and early stopping change generalization?
- Setting: p ∈ {0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99} (inverted dropout, correction layers only);
  patience q ∈ {5, 15, 30}; standard vs inverted dropout.
- Note: with the same seed, a larger patience can never give a worse validation BCE, so
  choosing q on validation is biased toward large q.
- Results: {{}}.
- Answer: {{}}.

### C2 — How do capacity and observation density interact?
- Setting: hidden layers {(1), (2), (4), (8), (16), (32,16), (128,64)} × training subsets
  {every 4th, every 2nd, every} contract (same period); BCE per density tertile.
- Results: {{}}.
- Answer: {{}}.

## 4 Joint hyperparameter optimization
- Joint random search (J): 1,000 random configurations over all parameters + baseline,
  scored on validation; best re-evaluated on rolling folds.
- Nested optimization (Optuna): TPE and random search, 3 optimizer seeds each,
  {{400}} configurations per run. Search space: lr [10⁻⁴, 10⁻²] log, λ [10⁻⁵, 100] log,
  noise ∈ {none, dropout p ∈ [0.05, 0.95], SAM ρ ∈ [0.01, 5] log},
  stopping ∈ {early, q ∈ [5, 30]; fixed, 10–1,000 steps}, architecture, h, aggregation.
  Inner objective: mean BCE of rolling folds **inside the training period** (3 seeds);
  each winner is scored once on validation (10 seeds).
- Results: {{}}.
- Answer: {{}}.

## 5 Conclusion and limitations
{{}}

## Inconsistencies in the current LaTeX (fix all)
{{}}

## Figures and tables for 5 pages
{{}}
