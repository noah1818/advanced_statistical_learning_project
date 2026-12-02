# Regularization of Market-Residual Neural Networks under Variable Observation Density

Advanced Statistical Learning project of Noah Boss and Carl Behrmann (HTW Berlin).

**In one sentence:** we predict whether Bitcoin ends a five-minute predict.fun round higher or lower,
starting from the market's own price, and study how regularization and hyperparameter tuning affect
a small neural network that learns a correction to that price:

```
p̂ = σ( α·logit(p⁰) + β + g_θ(X) )      p⁰ = market price, g_θ = MLP correction
```

## Run it yourself

The recording (`btc5m_data.csv.gz`, about 530 MB) is **not on GitHub**, because it is too large.
Everything else is: code, notebooks, official outcomes (`data/resolutions.csv`), result tables
and figures. Ask Noah or Carl for the file.

**1. Install** (Python 3.10 or newer):

```bash
git clone https://github.com/noah1818/advanced_statistical_learning_project.git
cd advanced_statistical_learning_project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

**2. Tell the code where the recording is.** Either copy it into the project:

```bash
mkdir -p data/raw && cp /path/to/btc5m_data.csv.gz data/raw/
```

or leave it where it is and point to it (set this in every new terminal):

```bash
export BTC5M_DATA=/path/to/btc5m_data.csv.gz
```

**3. Build the datasets and train** (a few minutes on a laptop):

```bash
python run.py prepare        # recording -> one row per contract (data/datasets/)
python run.py search all     # train every experiment with 5 seeds (results/)
python run.py final all      # score the frozen test period
```

No API key is needed: the official outcomes are already in `data/resolutions.csv`
(`python run.py resolutions` only fetches outcomes of newer contracts and needs the predict.fun key).
The split is fixed by date in `config.py`, so a longer recording gives the same train,
validation and test contracts. Seeds are fixed; another computer may differ only in the last decimals.

**4. Open the notebooks** in VS Code or Jupyter and select `.venv` as the kernel. Each notebook
trains whatever is missing, so after `prepare` you can also go straight to the notebooks.
Notebook 99 needs `final all`. Optional: `pytest`.

## Notebooks: one per question

| Notebook | Question | Owner |
|---|---|---|
| `explore_data/plot.ipynb` | What does the data look like? | both |
| `notebooks/01_common_setup.ipynb` | Task, data, model, basic setting; choice of h and learning rate; residual vs ordinary MLP | both |
| `notebooks/02_N1_weight_decay.ipynb` | N1: does weight decay help? | Noah |
| `notebooks/03_N2_sam.ipynb` | N2: does sharpness-aware minimization help? | Noah |
| `notebooks/04_C1_dropout_early_stopping.ipynb` | C1: dropout and early stopping | Carl |
| `notebooks/05_C2_capacity.ipynb` | C2: model size, amount of data, observation density | Carl |
| `notebooks/06_joint_optimization.ipynb` | Tuning everything jointly: does the winner hold up? | both |
| `notebooks/99_final_results.ipynb` | Final test results (146 test contracts, scored once) | both |

Each question notebook has the same structure: idea in plain words, what we vary, results, what we
see. Every question is run twice: with early stopping and with 1,000 fixed steps.

## Code

How the pieces connect:

```
recording (.csv.gz)
   │  data_pipeline/   ingest → outcomes → contracts → features → p⁰ → dataset + split
   ▼
data/datasets/  one row X_k and label Y_k per contract
   │  experiments/definitions.py   which settings each question tries
   │  experiments/runner.py        trains them (model/ + training/), selects on validation
   ▼
results/<experiment>/  stored scores of every setting and seed
   │  experiments/analysis.py, plots.py, overview.py
   ▼
tables and figures in the notebooks and results/figures/
```

| Folder / file | What it does |
|---|---|
| `config.py` | every constant: paths, baseline recipe, frozen split, seeds |
| `run.py` | command line: `prepare`, `resolutions`, `search`, `select`, `edges`, `final` |
| `data_pipeline/` | raw CSV → contracts and labels → features X_k → market price p⁰ → split |
| `model/` | the MLP (`MLP.py`), SAM (`SAM.py`), benchmarks without training (`baselines.py`) |
| `training/` | one training run (`trainer.py`), metrics and bootstrap (`metrics.py`), density groups |
| `experiments/` | grids, training runs, rolling-fold studies, tables and figures (map in `experiments/__init__.py`) |
| `explore_data/` | plots of the raw data |
| `tests/` | 76 checks, e.g. no information after τ, network starts at p⁰, split cannot move |

**Reading order for newcomers:** this README → `notebooks/01_common_setup.ipynb` → `model/MLP.py`
(the model, about 100 lines) → `training/trainer.py` (the training loop) →
`experiments/definitions.py` (what each question tries) → the question notebooks. Each folder's
`__init__.py` lists its files with one line each.

Data format, pitfalls and modelling decisions: [docs/DATA.md](docs/DATA.md).

## Experiments

| Name | Varies | Notebook |
|---|---|---|
| R0 | sampling step h, previous tick or interval mean, learning rate | 01 |
| B0 | residual MLP, ordinary MLP, linear correction | 01 |
| T | prediction cutoff τ (analysis only) | 01 |
| N1 / N1F | weight decay λ | 02 |
| N2 / N2F | SAM radius ρ | 03 |
| C1 / C1F | dropout rate p; patience q | 04 |
| C2 / C2F | architecture × number of training contracts | 05 |
| J | all parameters jointly, 1,000 random configurations | 06 |

`F` = the same grid with 1,000 fixed optimizer steps and no early stopping.

## How it works, step by step

1. **Data.** The recorder writes every order-book change and trade into one CSV.
   `prepare` cuts it into five-minute contracts, attaches the official outcome (Up/Down) and turns
   the first 120 s of each contract into one input vector X_k. The market price at 120 s is p⁰.
2. **Split.** Contracts are split by time: train (oldest 60 %), validation (next 20 %),
   test (newest 20 %). The network learns on train, we choose settings on validation, and test is
   looked at once at the very end.
3. **Model.** The network starts exactly at the market price and learns a correction g(X).
   If the correction does not help, early stopping keeps the network at the market price.
4. **Search.** `search all` trains every setting of every question with 5 seeds and stores the
   result in `results/<experiment>/`. Finished trials are reused, so reruns are fast.
5. **Select.** For each question, the setting with the lowest validation BCE is chosen.
6. **Check.** Rolling folds, the joint optimization and the bootstrap intervals tell us whether a
   difference is real or luck.
7. **Final test.** `final all` scores the chosen settings once on the test contracts.

## Data and split are frozen for the hand-in

The recording used ends on 2 Dec 2026, 14:55 UTC (740 contracts, 732 usable). `config.py` fixes
the split: validation from 1 Dec 14:15, test from 2 Dec 02:30 to 14:55 UTC (`VALIDATION_START_MS`,
`TEST_START_MS`, `TEST_END_MS`). Contracts recorded later are ignored, so the scored test set cannot change.
The final test has been run (`python run.py final all`); see `99_final_results.ipynb`.

To reproduce everything from the raw file:

```bash
python run.py prepare && python run.py search all
python -m experiments.exploration && python -m experiments.dropout_comparison
python -m experiments.joint_optimization --trials 400
python run.py final all && python -m experiments.joint_optimization --test
python -m experiments.overview          # paper figures -> results/figures/overview_*.pdf
```

## Running on a cluster

The device is CUDA if available, otherwise CPU (`--device mps` for an Apple GPU). Trials are
independent and cached, so experiments can be split: `python run.py search N1 --shard 0/4` … `3/4`,
then `python run.py select N1`. These networks are small, so many CPU cores usually beat one GPU.
