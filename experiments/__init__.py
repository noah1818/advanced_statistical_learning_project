"""Everything that trains, evaluates and plots. Three groups of files:

Run the questions (one-factor grids, the main protocol)
    definitions.py         the search grid of every experiment (R0, B0, T, N1-C2, F versions, J)
    runner.py              train each setting with 5 seeds, cache it, select on validation,
                           score the test period once (``final``)

Extra studies on rolling folds (train + validation only, never test)
    exploration.py         rolling folds and a ranking of many ideas against the market
    joint_optimization.py  Optuna: random search vs TPE over all parameters, nested evaluation
    dropout_comparison.py  inverted vs standard dropout with fixed epochs

Turn results into tables and figures
    analysis.py            tables: summaries, differences to the market with intervals
    plots.py               plots of one experiment (used in the question notebooks)
    overview.py            the finished figures for the paper (results/figures/overview_*.pdf)
"""
