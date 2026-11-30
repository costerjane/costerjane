#!/usr/bin/env python3
"""Unit tests for TID 5-minute average map helpers."""

from __future__ import annotations

import datetime as dt

import numpy as np

import plot_tid_map as tid


def test_window_doy_bounds() -> None:
    start = tid.parse_hhmm("16:35")
    doy0, doy1, t0, t1 = tid.window_doy_bounds(2026, 174, start, 5.0)
    assert t0 == dt.datetime(2026, 6, 23, 16, 35, tzinfo=dt.timezone.utc)
    assert t1 == dt.datetime(2026, 6, 23, 16, 40, tzinfo=dt.timezone.utc)
    assert abs(doy0 - (174.0 + (16 * 60 + 35) / (24 * 60))) < 1e-9
    assert abs(doy1 - doy0 - 5.0 / (24.0 * 60.0)) < 1e-9
    print("window_doy_bounds OK", t0, t1, doy0, doy1)


def test_average_on_grid() -> None:
    # Two points in same 1° cell, one elsewhere.
    pts = np.array(
        [
            [40.1, -100.2, 0.10],
            [40.4, -100.4, 0.20],
            [10.2, -50.1, -0.05],
        ],
        dtype=np.float64,
    )
    lon_e, lat_e, mean, count = tid.average_on_grid(
        pts, dlat=1.0, dlon=1.0, min_count=1
    )
    assert mean.shape == (lat_e.size - 1, lon_e.size - 1)
    # Cell containing (40, -100)
    lat_i = int(np.searchsorted(lat_e, 40.1, side="right") - 1)
    lon_i = int(np.searchsorted(lon_e, -100.2, side="right") - 1)
    assert count[lat_i, lon_i] == 2
    assert abs(mean[lat_i, lon_i] - 0.15) < 1e-9
    print("average_on_grid OK", float(mean[lat_i, lon_i]))


def test_iter_window_starts() -> None:
    starts = tid.iter_window_starts(
        2026, 174, tid.parse_hhmm("00:00"), tid.parse_hhmm("00:20"), 5.0
    )
    assert [s.strftime("%H:%M") for s in starts] == [
        "00:00",
        "00:05",
        "00:10",
        "00:15",
    ]
    print("iter_window_starts OK", len(starts))


def test_smooth_mean_field() -> None:
    lon_e = np.arange(-180.0, 181.0, 3.0)
    lat_e = np.arange(-90.0, 91.0, 3.0)
    mean = np.full((lat_e.size - 1, lon_e.size - 1), np.nan)
    # Put a compact patch of values near (40N, 100W).
    lat_i = int(np.searchsorted(lat_e, 40.0, side="right") - 1)
    lon_i = int(np.searchsorted(lon_e, -100.0, side="right") - 1)
    mean[lat_i - 1 : lat_i + 2, lon_i - 1 : lon_i + 2] = 0.1
    mean[lat_i, lon_i] = 0.2
    fine_lon, fine_lat, sm = tid.smooth_mean_field(
        lon_e,
        lat_e,
        mean,
        fine_deg=1.0,
        smooth_sigma_deg=1.0,
        max_gap_deg=4.0,
    )
    assert sm.shape == (fine_lat.size - 1, fine_lon.size - 1)
    assert np.isfinite(sm).sum() > 0
    # Far from the patch should stay empty.
    assert not np.isfinite(sm[0, 0])
    print("smooth_mean_field OK", int(np.isfinite(sm).sum()))


if __name__ == "__main__":
    test_window_doy_bounds()
    test_average_on_grid()
    test_iter_window_starts()
    test_smooth_mean_field()
    print("all tests passed")
