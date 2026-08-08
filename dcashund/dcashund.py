#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# DCAshund
#

import calendar
import re

import numpy as np
import pandas as pd
from pandas.tseries.offsets import DateOffset


class DCAshund:
    def __init__(self, price_type):
        if price_type not in ['Open', 'Close', 'Low', 'High']:
            raise ValueError("price_type must be either 'Open', 'Close', 'Low' or 'High'")
        self.price_type = price_type

    def _generate_monthly_dates(self, start_date, end_date):
        """
        Generate all dates within a period that are the specified day of the month.

        Parameters
        ----------
        start_date : str
            The start date of the period in 'YYYY-MM-DD' format.
        end_date : str
            The end date of the period in 'YYYY-MM-DD' format.

        Returns
        -------
        dates : pandas.DatetimeIndex
            A DatetimeIndex containing all dates within the specified period.

        """
        # Parse the start and end dates
        start_date_parsed = pd.to_datetime(start_date)
        end_date_parsed = pd.to_datetime(end_date)

        # Create an empty list to store the dates
        dates = []

        # Generate all dates within the specified period
        current_date = start_date_parsed
        while current_date <= end_date_parsed:
            # Append the current date to the list
            dates.append(current_date)

            # Calculate the next date
            year = current_date.year
            month = current_date.month % 12 + 1
            day = start_date_parsed.day

            # Adjust the year if necessary
            if month == 1 and current_date.month == 12:
                year += 1

            # Adjust the day if necessary
            day = min(day, calendar.monthrange(year, month)[1])

            # Update the current date
            current_date = pd.to_datetime(f"{year}-{month:02d}-{day:02d}")

        # Convert dates to 'YYYY-MM-DD' format
        dates = [date + pd.offsets.BDay(1) if date.weekday() > 4 else date for date in dates]
        dates = [date.strftime('%Y-%m-%d') for date in dates]

        # Ensure that dates is of dtype datetime64[ns]
        dates = pd.to_datetime(dates)

        return dates

    def simulate(self, data, start_date, end_date, weights=None, dca=100, entry_fee=0):
        """
        Simulate the performance of a portfolio over a period of time.

        Parameters
        ----------
        data : pandas.DataFrame
            A dataframe containing the historical prices of the portfolio.
        start_date : str
            The start date of the period in 'YYYY-MM-DD' format.
        end_date : str
            The end date of the period in 'YYYY-MM-DD' format.
        weights : list, optional
            A list of weights for each asset in the portfolio. Each weight is
            the proportion of the invested money that goes into that asset at
            each contribution. If N is the number of assets in the portfolio,
            the list must contain N weights that sum to 1.
            If no weights are provided, the function assumes an equal weighting for all assets.
        dca : float, optional
            The amount of money to invest each month. The default is 100.
        entry_fee : float, optional
            The entry fee to pay when buying assets. The default is 0.

        Returns
        -------
        df : pandas.DataFrame
            A dataframe containing the performance of the portfolio.

        Raises
        ------
        ValueError
            If start_date is after end_date, or if no contribution date falls
            within the available data.

        """
        assert entry_fee >= 0, f'entry fee must be positive or equal to zero'
        assert dca > 0, f'dca value must be superior than zero'

        data = data.xs(self.price_type, level=1, axis=1)

        # Ensure that data.index is timezone-naive datetime64[ns] at day resolution
        index = pd.to_datetime(data.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        data.index = index.normalize()
        data = data.sort_index()

        # Define weights after handling missing data
        if weights is None:
            weights = np.ones(len(data.columns)) / len(data.columns)

        msg_error = f'weights must have the same length as the number of columns in history'
        assert len(weights) == len(data.columns), msg_error
        assert np.isclose(np.sum(weights), 1), f'weights must sum to 1'

        # Convert start_date and end_date to datetime
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)

        if start_date > end_date:
            raise ValueError(f'start_date ({start_date.date()}) must not be after end_date ({end_date.date()})')

        # Generate monthly dates
        drange = self._generate_monthly_dates(start_date, end_date)

        # Snap each contribution date to the next available trading day, so
        # contributions falling on market holidays are not silently dropped.
        positions = data.index.searchsorted(drange)
        positions = positions[positions < len(data.index)]
        dates = data.index[positions].unique()
        # Keep only contributions within the requested period
        dates = dates[dates <= end_date]

        if len(dates) == 0:
            msg_error = (f'no contribution date between {start_date.date()} and {end_date.date()} '
                         f'falls within the available data ({data.index.min().date()} to {data.index.max().date()})')
            raise ValueError(msg_error)

        df = data.loc[dates].copy()
        asset_columns = list(df.columns)

        # Subtracts the entry fee from the DCA
        dca_after_fee = dca * (1 - entry_fee)

        # Money invested in each asset at each contribution, per the weights
        invested_per_asset = dca_after_fee * np.asarray(weights, dtype=float)

        # Number of shares of each asset bought at each contribution
        shares = invested_per_asset / df[asset_columns]

        # Compute the cumulative investment
        # The amount invested is the DCA value, not the DCA after fee
        df['cumulative_investment'] = dca * np.arange(1, len(df) + 1)

        # Compute the value of the portfolio at each contribution date
        df['value'] = (shares.cumsum() * df[asset_columns]).sum(axis=1)

        # Compute the performance
        df['perf'] = ((df['value'] / df['cumulative_investment']) * 100.) - 100.

        columns = ['cumulative_investment', 'value', 'perf']
        df[columns] = df[columns].round(decimals=2)

        return df

    def simulate_multi_entry_points(self, data, start_date, end_date, frequency='1D', weights=None, dca=100, entry_fee=0):
        """
        Simulate the performance of a portfolio over a period of time starting
        at different entry points following a given frequency.

        Parameters
        ----------
        data : pandas.DataFrame
            A dataframe containing the historical prices of the portfolio.
        start_date : str
            The start date of the period in 'YYYY-MM-DD' format.
        end_date : str
            The end date of the period in 'YYYY-MM-DD' format.
        frequency : str
            The frequency of the entry points. The default is '1D'.
            Allowed: 'XM', 'XW', 'XD' for X months, weeks or days, respectively.
            Replace X by a number.
        weights : list, optional
            A list of weights for each asset in the portfolio.
            If N  is the number of assets in the portfolio,
            the list must contain N weights that sum to 1.
            If no weights are provided, the function assumes an equal weighting for all assets.
        dca : float, optional
            The amount of money to invest each month. The default is 100.
        entry_fee : float, optional
            The entry fee to pay when buying assets. The default is 0.

        Returns
        -------
        df : pandas.DataFrame
            A dataframe containing the performance of the portfolio.

        """
        index = []
        data_results = []

        match = re.fullmatch(r'(\d+)([DWM])', frequency)
        if match is None:
            raise ValueError("frequency must be either 'XM', 'XW' or 'XD' for X months, weeks or days, respectively (e.g. '1M').")

        offset = int(match.group(1))
        unit = {'D': 'days', 'W': 'weeks', 'M': 'months'}[match.group(2)]
        date_offset = DateOffset(**{unit: offset})

        for date in pd.date_range(start_date, end_date, freq=date_offset):
            try:
                results = self.simulate(data, date, end_date, weights=weights, dca=dca, entry_fee=entry_fee)
            except ValueError:
                # No tradable contribution date for this entry point
                # (e.g. the entry date is past the end of the available data)
                continue

            index.append(results.index[0])
            data_results.append((results["cumulative_investment"].iloc[-1], results["perf"].iloc[-1], results['value'].iloc[-1]))

        df = pd.DataFrame(data=data_results, index=index, columns=['cumulative_investment', 'perf', 'value'])
        df.index = pd.to_datetime(df.index)

        # If we have dataset with only business days data, we will have duplicates
        # since we are using DateOffset to generate the dates.
        df = df[~df.index.duplicated(keep='first')]
        # It happens that dates are not sorted
        df.sort_index(inplace=True)

        return df
