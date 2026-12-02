"""From the raw recording to one row of numbers per contract. Run order:

    ingest.py       stream the recorder's gzip CSV into parquet files
    resolutions.py  download official outcomes (Up/Down/Flat) from the predict.fun API
    contracts.py    one row per five-minute contract: market id, strike, outcome Y_k
    features.py     sample the first τ seconds on a grid of step h -> features z_0 ... z_N
    reference.py    market price p⁰ at τ, diffusion benchmark, fallbacks
    dataset.py      put it together, validity rule, chronological split, standardization
"""
