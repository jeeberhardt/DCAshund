#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Self-contained DCAshund example.
#
# Unlike the README tutorial, this example needs no network access: it
# generates two synthetic assets, writes them to CSVs in the same format
# yfinance/Boursorama would produce, and then runs the exact same public
# API (merge_stock_data -> DCAshund.simulate -> plot_simulation).
#
# Run it with:
#
#     python examples/run_example.py
#
# It prints a summary of the simulation and writes the plot to
# examples/example.png.

import os
import tempfile

import numpy as np
import pandas as pd

from dcashund import DCAshund, merge_stock_data, plot_simulation


def _make_synthetic_csv(path, start, end, seed, start_price, drift, vol):
    """Write a synthetic OHLC price series as a CSV (yfinance-like format)."""
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    # Geometric-random-walk daily returns with a small upward drift.
    returns = rng.normal(loc=drift, scale=vol, size=len(dates))
    close = start_price * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        'Date': dates,
        'Open': close * (1 - 0.002),
        'High': close * (1 + 0.005),
        'Low': close * (1 - 0.005),
        'Close': close,
    })
    df.to_csv(path, index=False)
    return path


def main():
    start, end = '2019-01-01', '2023-12-31'

    with tempfile.TemporaryDirectory() as tmp:
        # Two synthetic assets: a broad "world" fund and a more volatile "tech" fund.
        world = _make_synthetic_csv(
            os.path.join(tmp, 'WORLD.csv'), start, end,
            seed=1, start_price=100, drift=0.0004, vol=0.010,
        )
        tech = _make_synthetic_csv(
            os.path.join(tmp, 'TECH.csv'), start, end,
            seed=2, start_price=100, drift=0.0006, vol=0.020,
        )

        # Combine the two assets onto a common daily calendar.
        merged_data = merge_stock_data([world, tech])

        # Invest 500 per month (85 % world / 15 % tech) with a 1 % entry fee,
        # using the Close price.
        dh = DCAshund('Close')
        results = dh.simulate(
            merged_data, start, end,
            weights=[0.85, 0.15], dca=500, entry_fee=1. / 100,
        )

    invested = results['cumulative_investment'].iloc[-1]
    value = results['value'].iloc[-1]
    perf = results['perf'].iloc[-1]

    print(f"Contributions made : {len(results)}")
    print(f"Total invested     : {invested:,.2f}")
    print(f"Final value        : {value:,.2f}")
    print(f"Performance        : {perf:+.2f} %")

    out = os.path.join(os.path.dirname(__file__), 'example.png')
    plot_simulation(results, fig_filename=out)
    print(f"Plot saved to      : {out}")


if __name__ == '__main__':
    main()
