"""The models.

    MLP.py        market-residual MLP p̂ = σ(α·logit(p⁰) + β + g_θ(X)), ordinary MLP, linear correction
    SAM.py        sharpness-aware minimization (N2), wraps AdamW
    baselines.py  benchmarks without training: constant, market price, recalibration, diffusion
"""
