#!/usr/bin/env python3
"""Global ROTI/TEC map (Plate Carrée).

TEC: median in 3°×3° bins over a UT window
ROTI: magenta x markers, size ∝ value in [roti_min, roti_max]

Example:
  python make_roti_tec_global.py \\
      --tec gps260704g.002.hdf5 \\
      --roti roti_185_2026.h5 \\
      --start 2026-07-04T05:00:00 \\
      --end   2026-07-04T05:20:00 \\
      --out   roti_tec_global_2026-07-04_0500-0520.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import matplotlib.pyplot as plt
import numpy as np

ROTI_MIN, ROTI_MAX = 0.2, 1.0
SIZE_MIN, SIZE_MAX = 12.0, 140.0
MARKER_COLOR = "#E6007A"
BIN_DEG = 3.0
TEC_VMIN, TEC_VMAX = 0.0, 40.0


def parse_utc(s: str) -> datetime:
    """Parse ISO-like UTC time, e.g. 2026-07-04T05:00:00."""
    dt = datetime.fromisoformat(s.replace("Z", ""))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_tec_median_3deg(tec_path: Path, t0: float, t1: float):
    """Median TEC in 3°×3° bins over all 1° cells and times in [t0, t1)."""
    with h5py.File(tec_path, "r") as f:
        ts = f["Data/Array Layout/timestamps"][:]
        lat1 = f["Data/Array Layout/gdlat"][:]
        lon1 = f["Data/Array Layout/glon"][:]
        idx = np.where((ts >= t0) & (ts < t1))[0]
        if idx.size == 0:
            raise ValueError("No TEC timestamps in requested window")
        tec_stack = f["Data/Array Layout/2D Parameters/tec"][:, :, idx]
        print(
            "TEC frames:",
            [
                datetime.fromtimestamp(float(ts[i]), timezone.utc).isoformat()
                for i in idx
            ],
        )

    lat_edges = np.arange(-90.0, 90.0 + BIN_DEG, BIN_DEG)
    lon_edges = np.arange(-180.0, 180.0 + BIN_DEG, BIN_DEG)
    nlat_b = len(lat_edges) - 1
    nlon_b = len(lon_edges) - 1
    tec3 = np.full((nlat_b, nlon_b), np.nan, dtype=float)

    lat_bin = np.clip(np.digitize(lat1, lat_edges) - 1, 0, nlat_b - 1)
    lon_bin = np.clip(np.digitize(lon1, lon_edges) - 1, 0, nlon_b - 1)

    for i in range(nlat_b):
        lat_m = lat_bin == i
        if not lat_m.any():
            continue
        for j in range(nlon_b):
            lon_m = lon_bin == j
            if not lon_m.any():
                continue
            block = tec_stack[np.ix_(lat_m, lon_m)]
            vals = block[np.isfinite(block)]
            if vals.size:
                tec3[i, j] = float(np.median(vals))

    return lat_edges, lon_edges, tec3


def load_roti(roti_path: Path, t0: float, t1: float):
    """Load ROTI pierce points in [t0, t1) with ROTI in [ROTI_MIN, ROTI_MAX]."""
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    with h5py.File(roti_path, "r") as f:
        d = f["Data/Table Layout"]
        n = d.shape[0]
        for i in range(0, n, 3_000_000):
            sl = slice(i, min(i + 3_000_000, n))
            ut = d["ut1_unix"][sl]
            m = (ut >= t0) & (ut < t1)
            if not m.any():
                continue
            rows = d[sl][m]
            lon = np.asarray(rows["glon"], dtype=float)
            lat = np.asarray(rows["gdlat"], dtype=float)
            roti = np.asarray(rows["roti"], dtype=float)
            lon = np.where(lon > 180.0, lon - 360.0, lon)
            sel = (roti >= ROTI_MIN) & (roti <= ROTI_MAX)
            if sel.any():
                chunks.append((lon[sel], lat[sel], roti[sel]))
    if not chunks:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )
    return (
        np.concatenate([c[0] for c in chunks]),
        np.concatenate([c[1] for c in chunks]),
        np.concatenate([c[2] for c in chunks]),
    )


def roti_to_size(roti: np.ndarray) -> np.ndarray:
    frac = (roti - ROTI_MIN) / (ROTI_MAX - ROTI_MIN)
    return SIZE_MIN + frac * (SIZE_MAX - SIZE_MIN)


def make_plot(
    tec_path: Path,
    roti_path: Path,
    t0: datetime,
    t1: datetime,
    out_path: Path,
) -> None:
    t0s, t1s = t0.timestamp(), t1.timestamp()
    lat_edges, lon_edges, tec = load_tec_median_3deg(tec_path, t0s, t1s)
    rlon, rlat, roti = load_roti(roti_path, t0s, t1s)
    print(f"TEC grid: {tec.shape[0]} x {tec.shape[1]} ({BIN_DEG:.0f} deg bins)")
    print(f"ROTI points: {len(roti)}")

    sizes = roti_to_size(roti)
    order = np.argsort(roti)
    rlon, rlat, roti, sizes = rlon[order], rlat[order], roti[order], sizes[order]

    fig = plt.figure(figsize=(14, 7.2), dpi=150)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_global()
    ax.set_facecolor("white")

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(alpha=0.0)
    tec_masked = np.ma.masked_invalid(tec)

    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        tec_masked,
        cmap=cmap,
        vmin=TEC_VMIN,
        vmax=TEC_VMAX,
        transform=ccrs.PlateCarree(),
        shading="flat",
        zorder=1,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"), linewidth=0.5, edgecolor="k", zorder=2
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("110m"), linewidth=0.3, edgecolor="0.3", zorder=2
    )
    ax.gridlines(
        draw_labels=False,
        linewidth=0.4,
        color="0.5",
        alpha=0.5,
        linestyle="--",
        zorder=3,
    )
    ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())

    ax.scatter(
        rlon,
        rlat,
        s=sizes,
        c=MARKER_COLOR,
        marker="x",
        linewidths=1.15,
        alpha=0.95,
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    cbar = fig.colorbar(
        mesh, ax=ax, orientation="vertical", fraction=0.025, pad=0.02, extend="max"
    )
    cbar.set_label("Total Electron Content [TECU]", fontsize=10)
    cbar.set_ticks([0, 5, 10, 15, 20, 25, 30, 35, 40])

    handles = []
    for v in [0.2, 0.4, 0.6, 0.8, 1.0]:
        s = float(roti_to_size(np.array([v]))[0])
        handles.append(
            ax.scatter(
                [],
                [],
                s=s,
                c=MARKER_COLOR,
                marker="x",
                linewidths=1.2,
                label=f"ROTI {v:.1f}",
            )
        )
    leg = ax.legend(
        handles=handles,
        loc="upper right",
        framealpha=0.92,
        fontsize=8,
        title="ROTI [TECU/s]",
        title_fontsize=9,
        borderpad=0.8,
        labelspacing=1.15,
        handletextpad=0.9,
        scatterpoints=1,
    )
    leg.set_zorder(10)

    ax.set_title(
        f"ROTI/TEC map for {t0.strftime('%Y-%m-%d %H:%M:%S')}+00:00 - "
        f"{t1.strftime('%H:%M:%S')}",
        fontsize=13,
        pad=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path, dpi=150, bbox_inches="tight", facecolor="white", pad_inches=0.15
    )
    print(f"wrote {out_path}")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tec", type=Path, required=True, help="Madrigal TEC HDF5")
    p.add_argument("--roti", type=Path, required=True, help="Madrigal ROTI HDF5")
    p.add_argument("--start", required=True, help="UTC start, e.g. 2026-07-04T05:00:00")
    p.add_argument("--end", required=True, help="UTC end, e.g. 2026-07-04T05:20:00")
    p.add_argument("--out", type=Path, required=True, help="Output PNG path")
    args = p.parse_args()

    make_plot(args.tec, args.roti, parse_utc(args.start), parse_utc(args.end), args.out)


if __name__ == "__main__":
    main()
