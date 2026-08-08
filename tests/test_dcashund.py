#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Tests for DCAshund
#

import numpy as np
import pandas as pd
import pytest

from dcashund import DCAshund, merge_stock_data


def _make_data(prices, start='2020-01-01', end='2020-12-31'):
    """Build a MultiIndexed (asset, price_type) price DataFrame.

    ``prices`` maps an asset name to a constant price. Every price type
    (Open/High/Low/Close) is set to that same constant so the resulting
    simulation is easy to reason about analytically.
    """
    index = pd.date_range(start, end, freq='D')
    frames = {}
    for asset, price in prices.items():
        for ptype in ['Open', 'High', 'Low', 'Close']:
            frames[(asset, ptype)] = np.full(len(index), float(price))
    df = pd.DataFrame(frames, index=index)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_price_type_validation():
    DCAshund('Close')  # should not raise
    with pytest.raises(ValueError):
        DCAshund('Adj Close')


def test_weights_must_match_number_of_assets():
    dh = DCAshund('Close')
    data = _make_data({'A': 100, 'B': 100})
    with pytest.raises(AssertionError):
        dh.simulate(data, '2020-01-01', '2020-06-01', weights=[1.0])


def test_weights_must_sum_to_one():
    dh = DCAshund('Close')
    data = _make_data({'A': 100, 'B': 100})
    with pytest.raises(AssertionError):
        dh.simulate(data, '2020-01-01', '2020-06-01', weights=[0.5, 0.4])


def test_weights_with_float_rounding_are_accepted():
    # These weights sum to 0.9999999999999999, not exactly 1.0;
    # np.isclose must accept them where a strict == would reject them.
    weights = [0.06, 0.57, 0.37]
    assert np.sum(weights) != 1.0
    dh = DCAshund('Close')
    data = _make_data({'A': 100, 'B': 100, 'C': 100})
    result = dh.simulate(data, '2020-01-01', '2020-06-01', weights=weights)
    assert not result.empty


def test_negative_entry_fee_rejected():
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    with pytest.raises(AssertionError):
        dh.simulate(data, '2020-01-01', '2020-06-01', weights=[1.0], entry_fee=-0.01)


def test_constant_price_no_fee():
    # With a constant price and no fee, portfolio value tracks the
    # cumulative investment exactly and performance is flat at 0 %.
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    result = dh.simulate(data, '2020-01-01', '2020-06-01', weights=[1.0], dca=100, entry_fee=0)

    assert (result['perf'] == 0).all()
    pd.testing.assert_series_equal(
        result['value'], result['cumulative_investment'],
        check_names=False, check_dtype=False,
    )
    # 6 monthly contributions of 100 between Jan and Jun.
    assert result['cumulative_investment'].iloc[-1] == 600
    assert result['cumulative_investment'].iloc[0] == 100


def test_constant_price_with_entry_fee():
    # A constant 1 % entry fee erodes performance to a flat -1 %.
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    result = dh.simulate(data, '2020-01-01', '2020-06-01', weights=[1.0], dca=100, entry_fee=0.01)
    assert (result['perf'] == -1.0).all()


def test_default_weights_are_equal():
    dh = DCAshund('Close')
    data = _make_data({'A': 100, 'B': 100})
    result = dh.simulate(data, '2020-01-01', '2020-06-01', dca=100, entry_fee=0)
    assert (result['perf'] == 0).all()


def test_simulate_multi_entry_points():
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    df = dh.simulate_multi_entry_points(
        data, '2020-01-01', '2020-06-01', frequency='1M',
        weights=[1.0], dca=100, entry_fee=0,
    )
    assert list(df.columns) == ['cumulative_investment', 'perf', 'value']
    assert df.index.is_monotonic_increasing
    assert not df.index.has_duplicates
    assert (df['perf'] == 0).all()


def test_simulate_multi_entry_points_bad_frequency():
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    with pytest.raises(ValueError):
        dh.simulate_multi_entry_points(
            data, '2020-01-01', '2020-06-01', frequency='1Y', weights=[1.0],
        )


def test_merge_stock_data_forward_fills(tmp_path):
    # Two assets with a one-day gap; merge should forward-fill and align.
    a = pd.DataFrame({
        'Date': ['2020-01-01', '2020-01-03'],
        'Open': [10, 12], 'High': [10, 12], 'Low': [10, 12], 'Close': [10, 12],
    })
    b = pd.DataFrame({
        'Date': ['2020-01-01', '2020-01-02', '2020-01-03'],
        'Open': [20, 21, 22], 'High': [20, 21, 22], 'Low': [20, 21, 22], 'Close': [20, 21, 22],
    })
    pa, pb = tmp_path / 'A.csv', tmp_path / 'B.csv'
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)

    merged = merge_stock_data([str(pa), str(pb)])

    # Overlapping range is 3 daily rows; asset A's missing 2020-01-02 is ffilled from 2020-01-01.
    assert len(merged) == 3
    assert merged.loc['2020-01-02', ('A', 'Close')] == 10
    assert merged.loc['2020-01-03', ('A', 'Close')] == 12
