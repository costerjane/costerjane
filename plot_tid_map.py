#!/usr/bin/env python3
"""Plot averaged differential-TEC (TID) maps and optional time-range movies.

Reads the large GNSS TID HDF5 product used by the legacy notebook
(``tecs`` rows: day-of-year fraction, lat, lon, dTEC, …) without loading
the full file into memory.  Points inside one UT window are binned onto a
regular lat/lon grid and averaged (mean) per cell.

Examples
--------
Single window, all four views::

    python plot_tid_map.py --hdf5 data/tid/tid_doy174.h5 \\
      --year 2026 --doy 174 --time 16:35 --minutes 5 --all-views

First half of day as movies (enter start/end yourself)::

    python plot_tid_map.py --hdf5 data/tid/tid_doy174.h5 \\
      --year 2026 --doy 174 --start 00:00 --end 12:00 \\
      --minutes 5 --step-minutes 5 --all-views --movie
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import numpy as np
from cartopy.feature.nightshade import Nightshade
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import binned_statistic_2d

# Column layout of the ``tecs`` dataset (float32, N x 10).
COL_DOY = 0
COL_LAT = 1
COL_LON = 2
COL_DTEC = 3

DEFAULT_HDF5 = Path("data/tid/tid_doy174.h5")
DEFAULT_OUTDIR = Path("figures")


def doy_fraction_to_datetime(year: int, doy_frac: float) -> dt.datetime:
    """Convert year + fractional day-of-year to an aware UTC datetime."""
    day = int(np.floor(doy_frac))
    frac = float(doy_frac - day)
    base = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(
        days=day - 1
    )
    return base + dt.timedelta(days=frac)


def parse_hhmm(text: str) -> dt.time:
    parts = text.strip().split(":")
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(f"Expected HH:MM, got {text!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    second = int(parts[2]) if len(parts) == 3 else 0
    return dt.time(hour, minute, second, tzinfo=dt.timezone.utc)


def window_doy_bounds(
    year: int, doy: int, start: dt.time, minutes: float
) -> tuple[float, float, dt.datetime, dt.datetime]:
    """Return (doy0, doy1, t0, t1) for a UT window on ``doy``."""
    t0 = dt.datetime(
        year,
        1,
        1,
        tzinfo=dt.timezone.utc,
    ) + dt.timedelta(days=doy - 1, hours=start.hour, minutes=start.minute, seconds=start.second)
    t1 = t0 + dt.timedelta(minutes=minutes)
    year_start = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc)
    doy0 = 1.0 + (t0 - year_start).total_seconds() / 86400.0
    doy1 = 1.0 + (t1 - year_start).total_seconds() / 86400.0
    return doy0, doy1, t0, t1


def _coarse_time_index(dset: h5py.Dataset, step: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """Stride the file for a monotonic DOY index used in binary search."""
    n = dset.shape[0]
    idx = np.arange(0, n, step, dtype=np.int64)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    times = np.empty(idx.size, dtype=np.float64)
    for i, row in enumerate(idx):
        times[i] = float(dset[row, COL_DOY])
    return idx, times


def find_row_range(
    dset: h5py.Dataset, doy0: float, doy1: float, step: int = 100_000
) -> tuple[int, int]:
    """Binary-search a time-sorted ``tecs`` table for ``[doy0, doy1)``."""
    coarse_idx, coarse_t = _coarse_time_index(dset, step=step)
    i_lo = int(np.searchsorted(coarse_t, doy0, side="left"))
    i_hi = int(np.searchsorted(coarse_t, doy1, side="left"))
    # Expand one coarse step so local refine cannot miss the edge.
    left = int(coarse_idx[max(0, i_lo - 1)])
    right = int(coarse_idx[min(len(coarse_idx) - 1, i_hi)])
    local = dset[left : right + 1, COL_DOY]
    a = left + int(np.searchsorted(local, doy0, side="left"))
    b = left + int(np.searchsorted(local, doy1, side="left"))
    return a, b


def load_window(
    hdf5: Path,
    doy0: float,
    doy1: float,
    *,
    dtec_abs_max: float | None = 5.0,
) -> np.ndarray:
    """Return Nx3 array of (lat, lon, dTEC) for the DOY window."""
    with h5py.File(hdf5, "r") as h:
        if "tecs" not in h:
            raise KeyError(f"{hdf5} has no 'tecs' dataset")
        dset = h["tecs"]
        a, b = find_row_range(dset, doy0, doy1)
        if b <= a:
            return np.empty((0, 3), dtype=np.float64)
        block = dset[a:b, :]
    lat = block[:, COL_LAT].astype(np.float64)
    lon = block[:, COL_LON].astype(np.float64)
    dtec = block[:, COL_DTEC].astype(np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(dtec)
    ok &= (lat >= -90.0) & (lat <= 90.0) & (lon >= -180.0) & (lon <= 180.0)
    if dtec_abs_max is not None:
        ok &= np.abs(dtec) <= dtec_abs_max
    return np.column_stack([lat[ok], lon[ok], dtec[ok]])


def average_on_grid(
    points: np.ndarray,
    *,
    dlat: float = 1.0,
    dlon: float = 1.0,
    min_count: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean-average dTEC on a regular lat/lon grid.

    Returns
    -------
    lon_edges, lat_edges, mean_grid, count_grid
        ``mean_grid`` has shape (n_lat, n_lon) with NaN where count < min_count.
    """
    if points.size == 0:
        lon_edges = np.arange(-180.0, 180.0 + dlon, dlon)
        lat_edges = np.arange(-90.0, 90.0 + dlat, dlat)
        empty = np.full((lat_edges.size - 1, lon_edges.size - 1), np.nan)
        return lon_edges, lat_edges, empty, np.zeros_like(empty)

    lat = points[:, 0]
    lon = points[:, 1]
    dtec = points[:, 2]
    lon_edges = np.arange(-180.0, 180.0 + dlon * 0.5, dlon)
    lat_edges = np.arange(-90.0, 90.0 + dlat * 0.5, dlat)
    mean, _, _, _ = binned_statistic_2d(
        lon, lat, dtec, statistic="mean", bins=[lon_edges, lat_edges]
    )
    count, _, _, _ = binned_statistic_2d(
        lon, lat, dtec, statistic="count", bins=[lon_edges, lat_edges]
    )
    # binned_statistic_2d returns (n_lon_bins, n_lat_bins); transpose for map.
    mean = mean.T
    count = count.T
    mean = mean.astype(np.float64)
    mean[count < min_count] = np.nan
    return lon_edges, lat_edges, mean, count.astype(np.int32)


def _nan_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smooth that ignores NaNs (normalized by weight)."""
    if sigma <= 0:
        return arr.copy()
    mask = np.isfinite(arr)
    filled = np.where(mask, arr, 0.0)
    weight = mask.astype(np.float64)
    sm = gaussian_filter(filled, sigma=sigma, mode="nearest")
    sw = gaussian_filter(weight, sigma=sigma, mode="nearest")
    out = sm / np.maximum(sw, 1e-12)
    out[sw < 0.05] = np.nan
    return out


def smooth_mean_field(
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    mean_grid: np.ndarray,
    *,
    fine_deg: float = 0.5,
    smooth_sigma_deg: float = 1.5,
    max_gap_deg: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate coarse bin means onto a finer grid and lightly blur.

    Returns fine ``lon_edges``, ``lat_edges``, and a smoothed mean array
    shaped ``(n_lat_fine, n_lon_fine)``.  Empty ocean/gaps stay NaN so
    color does not bleed across continents with no data.
    """
    lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    Lon, Lat = np.meshgrid(lon_c, lat_c)
    ok = np.isfinite(mean_grid)
    if not np.any(ok):
        lon_e = np.arange(-180.0, 180.0 + fine_deg, fine_deg)
        lat_e = np.arange(-90.0, 90.0 + fine_deg, fine_deg)
        empty = np.full((lat_e.size - 1, lon_e.size - 1), np.nan)
        return lon_e, lat_e, empty

    pts = np.column_stack([Lon[ok].ravel(), Lat[ok].ravel()])
    vals = mean_grid[ok].ravel()

    lon_e = np.arange(-180.0, 180.0 + fine_deg * 0.5, fine_deg)
    lat_e = np.arange(-90.0, 90.0 + fine_deg * 0.5, fine_deg)
    flon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    flat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    FLon, FLat = np.meshgrid(flon_c, flat_c)

    interp = griddata(pts, vals, (FLon, FLat), method="linear")
    tree = cKDTree(pts)
    dist, _ = tree.query(np.column_stack([FLon.ravel(), FLat.ravel()]), k=1)
    dist = dist.reshape(FLon.shape)
    too_far = dist > max_gap_deg
    interp[too_far] = np.nan

    if smooth_sigma_deg > 0:
        sigma_pix = smooth_sigma_deg / fine_deg
        interp = _nan_gaussian(interp, sigma_pix)
        interp[too_far] = np.nan

    return lon_e, lat_e, interp


FOUR_VIEWS = ("global", "conus", "npolar", "spolar")


def _normalize_region(region: str) -> str:
    region = region.lower()
    aliases = {
        "globe": "global",
        "world": "global",
        "usa": "conus",
        "us": "conus",
        "america": "americas",
        "nh": "npolar",
        "north": "npolar",
        "np": "npolar",
        "arctic": "npolar",
        "sh": "spolar",
        "south": "spolar",
        "sp": "spolar",
        "antarctic": "spolar",
    }
    return aliases.get(region, region)


def _map_layout(
    region: str, central_longitude: float
) -> tuple[object, list[float] | None, str, tuple[float, float], bool]:
    """Return projection, extent, short projection label, figsize, draw_labels."""
    region = _normalize_region(region)
    if region in ("global", "americas"):
        return (
            ccrs.Mollweide(central_longitude=central_longitude),
            None,
            "Mollweide",
            (16.0, 9.0),
            False,
        )
    if region == "conus":
        return (
            ccrs.PlateCarree(central_longitude=central_longitude),
            [-130.0, -60.0, 20.0, 55.0],
            "Plate Carrée",
            (14.0, 8.0),
            True,
        )
    if region == "npolar":
        # Looking down on the North Pole; outer rim near 20°N.
        # Note: cartopy 0.26 pcolormesh breaks with central_longitude=-90 here,
        # so keep the default (0°) pole orientation.
        _ = central_longitude
        return (
            ccrs.NorthPolarStereo(),
            [-180.0, 180.0, 20.0, 90.0],
            "North Polar Stereo",
            (10.0, 10.0),
            False,
        )
    if region == "spolar":
        # Looking down on the South Pole; outer rim near 20°S.
        _ = central_longitude
        return (
            ccrs.SouthPolarStereo(),
            [-180.0, 180.0, -90.0, -20.0],
            "South Polar Stereo",
            (10.0, 10.0),
            False,
        )
    raise ValueError(f"Unknown region {region!r}")


def _subset_grid_to_extent(
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    mean_grid: np.ndarray,
    extent: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip the binned grid to ``[lon0, lon1, lat0, lat1]`` for polar plots."""
    lon0, lon1, lat0, lat1 = extent
    i0 = max(0, int(np.searchsorted(lon_edges, lon0, side="left") - 1))
    i1 = min(len(lon_edges) - 1, int(np.searchsorted(lon_edges, lon1, side="right")))
    j0 = max(0, int(np.searchsorted(lat_edges, lat0, side="left") - 1))
    j1 = min(len(lat_edges) - 1, int(np.searchsorted(lat_edges, lat1, side="right")))
    if i1 <= i0 or j1 <= j0:
        return lon_edges, lat_edges, mean_grid
    return lon_edges[i0 : i1 + 1], lat_edges[j0 : j1 + 1], mean_grid[j0:j1, i0:i1]


def _add_circular_boundary(ax) -> None:
    """Clip a polar-stereo axes to a circular map frame."""
    theta = np.linspace(0, 2 * np.pi, 361)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    ax.set_boundary(mpath.Path(verts * 0.5 + 0.5), transform=ax.transAxes)


def plot_tid_average_map(
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    mean_grid: np.ndarray,
    *,
    t0: dt.datetime,
    t1: dt.datetime,
    n_points: int,
    n_cells: int,
    out_path: Path,
    region: str = "global",
    vmin: float = -0.2,
    vmax: float = 0.2,
    central_longitude: float = -90.0,
    marker_size: float = 36.0,
    style: str = "dots",
    fine_deg: float = 0.5,
    smooth_sigma_deg: float = 1.5,
    max_gap_deg: float = 2.5,
    dpi: float = 120.0,
) -> Path:
    """Draw and save one averaged dTEC map.

    Views
    -----
    - ``global`` / ``americas``: equal-area Mollweide
    - ``conus``: Plate Carrée regional zoom
    - ``npolar`` / ``spolar``: geographic polar stereographic (looking down)

    ``style="dots"`` draws filled lat/lon bins that tile.  ``style="smooth"``
    interpolates and blurs neighboring cells.
    """
    _ = marker_size  # CLI compatibility; tiled / smooth styles ignore it
    region_l = _normalize_region(region)
    projection, extent, proj_note, figsize, draw_labels = _map_layout(
        region_l, central_longitude
    )

    plot_lon_e, plot_lat_e, plot_grid = lon_edges, lat_edges, mean_grid
    if region_l in ("npolar", "spolar") and extent is not None:
        plot_lon_e, plot_lat_e, plot_grid = _subset_grid_to_extent(
            lon_edges, lat_edges, mean_grid, extent
        )
        # Drop the singular polar-cap row that breaks cartopy GeoQuadMesh.
        if region_l == "npolar" and plot_lat_e[-1] >= 89.999:
            plot_lat_e = plot_lat_e[:-1]
            plot_grid = plot_grid[:-1, :]
        if region_l == "spolar" and plot_lat_e[0] <= -89.999:
            plot_lat_e = plot_lat_e[1:]
            plot_grid = plot_grid[1:, :]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": projection})
    if extent is None:
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    if region_l in ("npolar", "spolar"):
        _add_circular_boundary(ax)

    ax.add_feature(cfeature.LAND, facecolor="0.88", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="0.95", zorder=0)
    coast_res = "110m" if region_l in ("npolar", "spolar") else "50m"
    ax.coastlines(resolution=coast_res, linewidth=0.6, color="0.2", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor="0.35", zorder=3)

    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    style_l = style.lower()
    plot_data = np.ma.masked_invalid(plot_grid)
    if style_l == "smooth":
        plot_lon_e, plot_lat_e, plot_grid = smooth_mean_field(
            lon_edges,
            lat_edges,
            mean_grid,
            fine_deg=fine_deg,
            smooth_sigma_deg=smooth_sigma_deg,
            max_gap_deg=max_gap_deg,
        )
        if region_l in ("npolar", "spolar") and extent is not None:
            plot_lon_e, plot_lat_e, plot_grid = _subset_grid_to_extent(
                plot_lon_e, plot_lat_e, plot_grid, extent
            )
        plot_data = np.ma.masked_invalid(plot_grid)
        mappable = ax.pcolormesh(
            plot_lon_e,
            plot_lat_e,
            plot_data,
            transform=ccrs.PlateCarree(),
            cmap="RdYlBu_r",
            norm=norm,
            shading="auto",
            zorder=2,
            alpha=0.92,
        )
        render_note = "smoothed blend"
    else:
        # Filled lat/lon rectangles so neighboring bins touch and fully
        # cover each cell (scatter marker size cannot do this in map coords).
        mappable = ax.pcolormesh(
            plot_lon_e,
            plot_lat_e,
            plot_data,
            transform=ccrs.PlateCarree(),
            cmap="RdYlBu_r",
            norm=norm,
            shading="flat",
            zorder=2,
            alpha=1.0,
            linewidth=0,
            antialiased=False,
            rasterized=True,
        )
        mappable.set_edgecolor("face")
        render_note = "filled square bins"

    try:
        ax.add_feature(Nightshade(t0.replace(tzinfo=None), alpha=0.18), zorder=4)
    except Exception:
        pass

    gl = ax.gridlines(
        draw_labels=draw_labels,
        linewidth=0.4,
        color="0.5",
        alpha=0.6,
        linestyle="--",
    )
    if draw_labels:
        gl.top_labels = False
        gl.right_labels = False

    cbar = fig.colorbar(mappable, ax=ax, shrink=0.72, pad=0.03, extend="both")
    cbar.set_label(r"Mean $\Delta$TEC (TECU)", fontsize=11)

    dlat = float(np.diff(lat_edges[:2])[0]) if lat_edges.size > 1 else 0.0
    dlon = float(np.diff(lon_edges[:2])[0]) if lon_edges.size > 1 else 0.0
    title = (
        f"GNSS differential TEC (TID) — {minutes_label(t0, t1)} average"
        f"  ({proj_note}, {dlat:g}°×{dlon:g}° bins, {render_note})\n"
        f"{t0:%Y-%m-%d %H:%M}–{t1:%H:%M} UT  ·  "
        f"{n_points:,} pierce points → {n_cells:,} grid cells"
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.text(
        0.02,
        0.02,
        "Mean pierce-point ΔTEC in lat/lon bins.  "
        "Global: Mollweide; CONUS: Plate Carrée; poles: geographic polar stereo.  "
        "Color scale centered at 0 (RdYlBu_r).",
        fontsize=8,
        color="0.35",
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def minutes_label(t0: dt.datetime, t1: dt.datetime) -> str:
    mins = (t1 - t0).total_seconds() / 60.0
    if abs(mins - round(mins)) < 1e-6:
        return f"{int(round(mins))}-min"
    return f"{mins:.1f}-min"


def iter_window_starts(
    year: int,
    doy: int,
    start: dt.time,
    end: dt.time,
    step_minutes: float,
) -> list[dt.time]:
    """Return UT window-start times in ``[start, end)`` stepped by ``step_minutes``."""
    if step_minutes <= 0:
        raise ValueError("step_minutes must be positive")
    day0 = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1)
    t = day0 + dt.timedelta(
        hours=start.hour, minutes=start.minute, seconds=start.second
    )
    t_end = day0 + dt.timedelta(
        hours=end.hour, minutes=end.minute, seconds=end.second
    )
    if t_end <= t:
        raise ValueError(f"end time {end.isoformat()} must be after start {start.isoformat()}")
    step = dt.timedelta(minutes=step_minutes)
    starts: list[dt.time] = []
    while t < t_end:
        starts.append(t.timetz().replace(tzinfo=dt.timezone.utc))
        t = t + step
    return starts


def write_movie_from_frames(
    frame_paths: list[Path],
    out_mp4: Path,
    *,
    fps: float = 8.0,
) -> Path:
    """Assemble ordered PNG frames into an H.264 MP4 with ffmpeg."""
    if not frame_paths:
        raise ValueError("No frames to assemble")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = out_mp4.with_suffix(".ffconcat.txt")
    # concat demuxer with explicit durations keeps timing stable
    lines = ["ffconcat version 1.0\n"]
    dur = 1.0 / float(fps)
    for frame in frame_paths:
        lines.append(f"file '{frame.resolve()}'\n")
        lines.append(f"duration {dur:.6f}\n")
    # Repeat last frame without duration for concat demuxer requirements.
    lines.append(f"file '{frame_paths[-1].resolve()}'\n")
    list_file.write_text("".join(lines))

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-vsync",
        "vfr",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed ({proc.returncode}): {proc.stderr[-2000:]}"
        )
    list_file.unlink(missing_ok=True)
    return out_mp4


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Map averaged differential-TEC (TID) windows. "
            "Use --time for one frame, or --start/--end for a time series / movie."
        )
    )
    p.add_argument(
        "--hdf5",
        type=Path,
        default=DEFAULT_HDF5,
        help="Path to TID HDF5 with a 'tecs' dataset",
    )
    p.add_argument("--year", type=int, default=2026, help="Calendar year for DOY")
    p.add_argument("--doy", type=int, default=174, help="Day of year (1–366)")
    p.add_argument(
        "--time",
        type=parse_hhmm,
        default=None,
        help="Single-window start UT as HH:MM (ignored if --start/--end given)",
    )
    p.add_argument(
        "--start",
        type=parse_hhmm,
        default=None,
        help="First window-start UT (HH:MM) for a time range",
    )
    p.add_argument(
        "--end",
        type=parse_hhmm,
        default=None,
        help="End of range UT (HH:MM); window starts run while start < end",
    )
    p.add_argument(
        "--step-minutes",
        type=float,
        default=None,
        help="Advance between window starts (default: same as --minutes)",
    )
    p.add_argument(
        "--minutes",
        type=float,
        default=5.0,
        help="Averaging window length in minutes (default 5)",
    )
    p.add_argument("--dlat", type=float, default=1.0, help="Latitude bin size (deg)")
    p.add_argument("--dlon", type=float, default=1.0, help="Longitude bin size (deg)")
    p.add_argument(
        "--min-count",
        type=int,
        default=3,
        help="Minimum pierce points per cell to keep the mean",
    )
    p.add_argument(
        "--dtec-abs-max",
        type=float,
        default=5.0,
        help="Drop |dTEC| outliers above this before averaging (TECU)",
    )
    p.add_argument("--vmin", type=float, default=-0.2)
    p.add_argument("--vmax", type=float, default=0.2)
    p.add_argument(
        "--region",
        choices=("americas", "conus", "global", "npolar", "spolar", "nh", "sh"),
        default="global",
        help="Map view: global/americas (Mollweide), conus, npolar, spolar",
    )
    p.add_argument(
        "--all-views",
        action="store_true",
        help="Write all four views: global, conus, npolar, spolar",
    )
    p.add_argument(
        "--marker-size",
        type=float,
        default=36.0,
        help="Scatter marker size when --style dots (matplotlib s)",
    )
    p.add_argument(
        "--style",
        choices=("smooth", "dots"),
        default="dots",
        help="dots = filled square bins that tile/touch (default); smooth = blended field",
    )
    p.add_argument(
        "--fine-deg",
        type=float,
        default=0.5,
        help="Fine grid spacing (deg) used for smooth blending",
    )
    p.add_argument(
        "--smooth-sigma",
        type=float,
        default=1.5,
        help="Gaussian blur sigma in degrees for --style smooth",
    )
    p.add_argument(
        "--max-gap-deg",
        type=float,
        default=2.5,
        help="Do not fill smooth color farther than this from a filled bin",
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help="Output directory for PNG / MP4 products",
    )
    p.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Directory for movie frames (default: <outdir>/tid_frames/<run>)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output PNG path for a single frame (not for ranges)",
    )
    p.add_argument(
        "--movie",
        action="store_true",
        help="After a time range, assemble one MP4 per view with ffmpeg",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=8.0,
        help="Movie frames per second (default 8)",
    )
    p.add_argument(
        "--dpi",
        type=float,
        default=120.0,
        help="Figure DPI (default 120; use ~100 for faster movies)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    hdf5 = args.hdf5
    if not hdf5.exists():
        print(f"HDF5 not found: {hdf5}", file=sys.stderr)
        return 1

    step = args.step_minutes if args.step_minutes is not None else args.minutes
    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None:
            print("Provide both --start and --end for a time range.", file=sys.stderr)
            return 2
        starts = iter_window_starts(
            args.year, args.doy, args.start, args.end, step
        )
    else:
        start_time = args.time if args.time is not None else parse_hhmm("16:35")
        starts = [start_time]

    regions = list(FOUR_VIEWS) if args.all_views else [_normalize_region(args.region)]
    bin_tag = f"{args.dlat:g}x{args.dlon:g}deg"
    range_mode = len(starts) > 1 or args.movie

    # Calendar date label for this DOY (for folders / movie names).
    day0 = dt.datetime(args.year, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(
        days=args.doy - 1
    )
    date_tag = day0.strftime("%Y%m%d")
    if range_mode:
        end_label = (
            args.end.strftime("%H%M")
            if args.end is not None
            else starts[-1].strftime("%H%M")
        )
        run_tag = (
            f"{date_tag}_"
            f"{starts[0].strftime('%H%M')}-{end_label}_"
            f"{args.minutes:g}min"
        )
        frames_root = args.frames_dir or (args.outdir / "tid_frames" / run_tag)
        frames_root.mkdir(parents=True, exist_ok=True)
    else:
        frames_root = args.outdir
        run_tag = ""

    frames_by_region: dict[str, list[Path]] = {r: [] for r in regions}
    print(
        f"Processing {len(starts)} window start(s); "
        f"avg={args.minutes:g} min; step={step:g} min; views={regions}"
    )

    for i, start_time in enumerate(starts):
        doy0, doy1, t0, t1 = window_doy_bounds(
            args.year, args.doy, start_time, args.minutes
        )
        points = load_window(hdf5, doy0, doy1, dtec_abs_max=args.dtec_abs_max)
        lon_edges, lat_edges, mean_grid, _count = average_on_grid(
            points,
            dlat=args.dlat,
            dlon=args.dlon,
            min_count=args.min_count,
        )
        n_cells = int(np.isfinite(mean_grid).sum())
        print(
            f"[{i + 1}/{len(starts)}] {t0:%H:%M}–{t1:%H:%M} UT  "
            f"n={len(points):,}  cells={n_cells:,}",
            flush=True,
        )

        stamp = f"{t0:%Y%m%d_%H%M}-{t1:%H%M}"
        for region in regions:
            if (
                not range_mode
                and args.out is not None
                and not args.all_views
                and len(starts) == 1
            ):
                out_path = args.out
            elif range_mode:
                out_path = (
                    frames_root
                    / region
                    / f"frame_{i:04d}_{stamp}_{bin_tag}_{args.style}_{region}.png"
                )
            else:
                out_path = (
                    args.outdir
                    / f"tid_dtec_{stamp}_{args.minutes:g}min_avg_{bin_tag}_{args.style}_{region}.png"
                )
            written = plot_tid_average_map(
                lon_edges,
                lat_edges,
                mean_grid,
                t0=t0,
                t1=t1,
                n_points=len(points),
                n_cells=n_cells,
                out_path=out_path,
                region=region,
                vmin=args.vmin,
                vmax=args.vmax,
                marker_size=args.marker_size,
                style=args.style,
                fine_deg=args.fine_deg,
                smooth_sigma_deg=args.smooth_sigma,
                max_gap_deg=args.max_gap_deg,
                dpi=args.dpi,
            )
            frames_by_region[region].append(written)

    if args.movie:
        if len(starts) < 2:
            print(
                "Warning: --movie with a single window still writes a 1-frame MP4.",
                file=sys.stderr,
            )
        for region, frames in frames_by_region.items():
            if not frames:
                continue
            end_label = (
                args.end.strftime("%H%M")
                if args.end is not None
                else starts[-1].strftime("%H%M")
            )
            mp4_name = (
                f"tid_dtec_{date_tag}_"
                f"{starts[0].strftime('%H%M')}-{end_label}_"
                f"{args.minutes:g}min_{bin_tag}_{args.style}_{region}.mp4"
            )
            mp4_path = args.outdir / mp4_name
            written = write_movie_from_frames(frames, mp4_path, fps=args.fps)
            print(f"Wrote movie {written}  ({len(frames)} frames @ {args.fps:g} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
