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


def test_weights_split_invested_money():
    # weights must split the *money* invested, not weight the price levels.
    # Asset A costs 100 and grows 50 % over the period, asset B costs 1 and
    # stays flat. With 50/50 weights, half the money goes into each asset,
    # so the result must match an independent per-asset computation.
    index = pd.date_range('2020-01-01', '2020-06-30', freq='D')
    growth = np.linspace(1, 1.5, len(index))
    frames = {}
    for ptype in ['Open', 'High', 'Low', 'Close']:
        frames[('A', ptype)] = 100.0 * growth
        frames[('B', ptype)] = np.full(len(index), 1.0)
    data = pd.DataFrame(frames, index=index)
    data.columns = pd.MultiIndex.from_tuples(data.columns)

    dh = DCAshund('Close')
    result = dh.simulate(data, '2020-01-01', '2020-06-01', weights=[0.5, 0.5], dca=100)

    # Independent reference: DCA 50 into each asset separately.
    price_a = data[('A', 'Close')].loc[result.index]
    price_b = data[('B', 'Close')].loc[result.index]
    shares_a = (50 / price_a).cumsum()
    shares_b = (50 / price_b).cumsum()
    expected_value = shares_a * price_a + shares_b * price_b

    np.testing.assert_allclose(result['value'].to_numpy(), expected_value.to_numpy(), atol=0.011)


def test_timezone_aware_csv_with_dst_change(tmp_path):
    # Raw yfinance CSVs carry timezone-aware timestamps whose offset changes
    # with DST. merge_stock_data must normalize them to naive dates instead of
    # crashing on mixed offsets, and simulate must find the contribution dates.
    df = pd.DataFrame({
        'Date': ['2020-03-26 00:00:00+01:00', '2020-03-27 00:00:00+01:00',
                 '2020-03-30 00:00:00+02:00', '2020-03-31 00:00:00+02:00'],
        'Open': [100.0] * 4, 'High': [100.0] * 4, 'Low': [100.0] * 4, 'Close': [100.0] * 4,
    })
    p = tmp_path / 'TZ.csv'
    df.to_csv(p, index=False)

    merged = merge_stock_data([str(p)])
    assert merged.index.tz is None
    assert merged.index[0] == pd.Timestamp('2020-03-26')

    dh = DCAshund('Close')
    result = dh.simulate(merged, '2020-03-26', '2020-03-31', weights=[1.0], dca=100)
    assert len(result) == 1
    assert result['cumulative_investment'].iloc[-1] == 100


def test_holiday_contribution_snaps_to_next_trading_day():
    # A contribution date falling on a market holiday must be moved to the
    # next trading day, not silently dropped.
    index = pd.date_range('2020-01-01', '2020-12-31', freq='B')
    index = index[index != pd.Timestamp('2020-05-01')]  # May 1st holiday (a Friday)
    frames = {('A', pt): np.full(len(index), 100.0) for pt in ['Open', 'High', 'Low', 'Close']}
    data = pd.DataFrame(frames, index=index)
    data.columns = pd.MultiIndex.from_tuples(data.columns)

    dh = DCAshund('Close')
    result = dh.simulate(data, '2020-01-01', '2020-12-01', weights=[1.0], dca=100)
    assert len(result) == 12
    assert result['cumulative_investment'].iloc[-1] == 1200
    # The May contribution landed on the next trading day, Monday May 4th.
    assert pd.Timestamp('2020-05-04') in result.index


def test_no_contribution_after_end_date():
    # The weekend roll must not push a contribution past the requested end date.
    dh = DCAshund('Close')
    data = _make_data({'A': 100}, start='2021-01-01', end='2021-12-31')
    # 2021-05-30 is a Sunday: the rolled date (Mon May 31st) is out of range.
    result = dh.simulate(data, '2021-01-30', '2021-05-30', weights=[1.0], dca=100)
    assert result.index.max() <= pd.Timestamp('2021-05-30')


def test_simulate_outside_data_range_raises():
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    with pytest.raises(ValueError, match='available data'):
        dh.simulate(data, '2030-01-01', '2030-06-01', weights=[1.0])


def test_start_after_end_raises():
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    with pytest.raises(ValueError, match='start_date'):
        dh.simulate(data, '2020-06-01', '2020-01-01', weights=[1.0])


def test_multi_entry_points_past_data_end():
    # Entry dates beyond the available data must be skipped, not crash.
    dh = DCAshund('Close')
    data = _make_data({'A': 100}, start='2020-01-01', end='2020-03-31')
    df = dh.simulate_multi_entry_points(
        data, '2020-01-01', '2020-06-01', frequency='1M', weights=[1.0],
    )
    assert len(df) == 3  # entries for Jan, Feb, Mar only


def test_frequency_without_number_raises_clear_error():
    dh = DCAshund('Close')
    data = _make_data({'A': 100})
    with pytest.raises(ValueError, match='frequency'):
        dh.simulate_multi_entry_points(data, '2020-01-01', '2020-02-01', frequency='D', weights=[1.0])


def test_merge_stock_data_no_overlap_raises(tmp_path):
    a = pd.DataFrame({'Date': ['2019-01-01', '2019-06-01'],
                      'Open': [1, 1], 'High': [1, 1], 'Low': [1, 1], 'Close': [1, 1]})
    b = pd.DataFrame({'Date': ['2020-01-01', '2020-06-01'],
                      'Open': [1, 1], 'High': [1, 1], 'Low': [1, 1], 'Close': [1, 1]})
    pa, pb = tmp_path / 'A.csv', tmp_path / 'B.csv'
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    with pytest.raises(ValueError, match='overlap'):
        merge_stock_data([str(pa), str(pb)])


def test_clean_number_handles_french_formats():
    from dcashund.utils import _clean_number
    assert _clean_number('8 251.72') == '8251.72'
    assert _clean_number('8 251,72') == '8251.72'
    assert _clean_number('8 251,72') == '8251.72'
    assert _clean_number('8\xa0251,72') == '8251.72'
    assert float(_clean_number('1 234 567,89')) == 1234567.89


def test_prices_not_rounded_in_output():
    dh = DCAshund('Close')
    data = _make_data({'A': 123.4567})
    result = dh.simulate(data, '2020-01-01', '2020-06-01', weights=[1.0], dca=100)
    assert (result['A'] == 123.4567).all()
    # computed columns are rounded
    assert (result['value'] == result['value'].round(2)).all()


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
