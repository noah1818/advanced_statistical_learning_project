# Regularization of Market-Residual Neural Networks under Variable Observation Density

Code for the Advanced Statistical Learning project of Noah Boss and Carl Behrmann (HTW Berlin).
We predict the outcome of five-minute BTC Up/Down markets on predict.fun from the first
τ = 120 s of each market. The network learns a correction to a reference probability, usually the
market price: `p = σ(α·logit(p⁰) + β + g(X))`. We study how regularization affects it. Section,
equation and table numbers in code and documentation refer to the paper.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate    # Python 3.10 or newer
pip install -r requirements.txt && pip install -e .

# Get the data (ask the team for key and host)
mkdir -p data/raw
scp -i <key.pem> <user>@<host>:<path>/btc5m_data.csv.gz data/raw/

python run.py prepare        # CSV -> parquet events -> datasets
python run.py resolutions    # optional: official outcomes (needs the predict.fun API key)
python run.py search all     # train everything, validation scores only
pytest                       # optional: run the tests
```

In VS Code, select `.venv` as the notebook kernel. After downloading newer data, run `prepare`
and `search` again; unchanged data and trials are reused. Truncated downloads are fine.

## Where is what?

| Path | Content | Paper |
|---|---|---|
| `config.py` | all constants, baseline recipe, split boundaries, seeds | Table 1 |
| `data_pipeline/ingest.py` | streams the recorder CSV to parquet | 1 |
| `data_pipeline/resolutions.py` | official outcomes from the API | 1.2 |
| `data_pipeline/contracts.py` | market assignment, strike, label Y_k | 1.1, 1.2 |
| `data_pipeline/features.py` | feature map φ_h, density K_k | 2.1, Eqs. 5-8 |
| `data_pipeline/reference.py` | reference p⁰, diffusion benchmark, fallbacks | 2.2, Eq. 9 |
| `data_pipeline/dataset.py` | validity rule, split, preprocessing | 2, 3.2 |
| `model/MLP.py` | residual and ordinary MLP, linear correction | 3.1, Eqs. 10-11, 16-17 |
| `model/SAM.py` | sharpness-aware minimization | 4.2, Eq. 15 |
| `model/baselines.py` | probability-only benchmarks | 3.1 |
| `training/trainer.py` | AdamW/SAM loop, early stopping | 3.3 |
| `training/metrics.py`, `density.py` | BCE, Brier, bootstrap, density groups | 3.2, 5.2 |
| `experiments/definitions.py` | grids of R0, B0, N1, N2, C1, C2, their fixed-step versions, T, J | 3-5 |
| `experiments/runner.py` | search, select, final | 3.2 |
| `experiments/analysis.py`, `plots.py` | tables and figures | 6 |
| `explore_data/plot.ipynb` | look at the data | 1 |
| `experiments/overview.py` | summary figures, shown in `notebooks/08_results_overview.ipynb` | 6 |
| `notebooks/` | one notebook per question, plus `99_final_results` | 3-6 |

The data format, its pitfalls and our modelling decisions are in [docs/DATA.md](docs/DATA.md).

## Experimental protocol

| Experiment | Varies | Owner |
|---|---|---|
| R0 | grid step h, interval aggregation (last / mean), learning rate | common |
| B0 | residual MLP, ordinary MLP, linear correction | common |
| N1 | weight decay λ | Noah |
| N2 | SAM radius ρ | Noah |
| C1 | dropout p; patience q | Carl |
| C2 | architecture; number of training contracts M | Carl |
| N1F, N2F, C1F, C2F | the same four questions with 1000 fixed optimizer steps, no early stopping | as above |
| T | prediction cutoff τ ∈ {120, 180, 240} s (analysis factor, not selected) | common |
| J | all tunable parameters jointly (random search, `JOINT_BUDGET`) | common |

1. **Search** trains every variant with the same 5 seeds and scores training and validation data.
   R0 runs first, because the other experiments inherit its h and learning rate.
2. **Select** picks the lowest seed-averaged validation BCE.
3. **Final** scores the stored checkpoints on the test period.

`python run.py edges` shows which validation optima sit at the edge of their grid. Widen a grid before the
final data arrives, never after looking at the test set.

`final` refuses to run until `VALIDATION_START_MS` and `TEST_START_MS` are set in `config.py`.
Otherwise the boundaries would move with every download and former test contracts would become
training data. Set them once when data collection has ended, rerun `search all`, then run
`python run.py final all` and open `notebooks/99_final_results.ipynb`.

`python -m experiments.exploration` tries ideas outside this protocol (rolling-origin evaluation on the
train + validation period, never on test data). Its ranking is a hint, not a result for the paper.
`python -m experiments.joint_optimization` tunes all parameters jointly (Optuna) on rolling folds inside the
training period and scores each winner once on validation.
`python -m experiments.dropout_comparison` compares inverted and standard dropout the same way.

To change a grid, edit `experiments/definitions.py`. To add an experiment, add a builder there.

## Running on a cluster

The device is CUDA if available, otherwise CPU (`--device mps` uses an Apple GPU). Trials are
independent and cached, so interrupted jobs resume and experiments can be split:

```bash
python run.py search R0                        # first, once
python run.py search N1 --shard 0/4            # jobs 0/4 ... 3/4, shared results folder
python run.py select N1                        # after all shards
```

On a GPU use `--jobs 1` or `2`. These networks are small, so many CPU cores usually beat one GPU.
Training times measured with parallel jobs are noisy: use `--jobs 1` for reported runtimes, or
compare `gradient_evaluations`, which is deterministic.
