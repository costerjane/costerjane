# Plotting scripts

## Dependencies

```bash
pip install h5py numpy matplotlib cartopy aacgmv2
```

## 1. Global ROTI / TEC map

`make_roti_tec_global.py`

- TEC: median in **3°×3°** bins over the UT window  
- ROTI: magenta `x`, size ∝ 0.2–1.0 TECU/s  
- Projection: Plate Carrée  

```bash
python plots/make_roti_tec_global.py \
  --tec  gps260704g.002.hdf5 \
  --roti roti_185_2026.h5 \
  --start 2026-07-04T05:00:00 \
  --end   2026-07-04T05:20:00 \
  --out   roti_tec_global_2026-07-04_0500-0520.png
```

## 2. Polar AACGM / MLT scintillation + TEC map

`make_scin_tec_mlt_polar.py`

- Converts geographic → AACGM **mlat / mlon / MLT** (`aacgmv2`, 350 km)  
- Radial: magnetic latitude (90° center → 40° rim)  
- Angle: MLT with **12 at top**  
- TEC dots (0–35 TECU); σφ sized circles  

```bash
python plots/make_scin_tec_mlt_polar.py \
  --tec  gps260322g.002.hdf5 \
  --scin scin_20260322.001.hdf5 \
  --start 2026-03-22T14:00:00 \
  --end   2026-03-22T14:20:00 \
  --out   scin_tec_mlt_polar_2026-03-22_1400-1420.png
```
