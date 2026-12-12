# TheAmter
Comparison of 3D scanning data with the reference CAD model for quantitative assessment of dimensional shrinkage and geometric fidelity.

Python pipeline that compares 3D scans of paste-extruded (wood-based paste)
specimens with their CAD reference and reports the signed geometric
deviation on five walls (front, back, left, right, top).

## What the script does

1. Scales the CAD reference anisotropically with the sample's
   shrinkage-based factors (S_x, S_y, S_z).
2. Aligns the scan to the scaled CAD: PCA initialisation with the
   24 proper axis rotations, then multi-stage point-to-plane ICP.
3. Levels the scan to its bottom plane (pitch and roll), if a valid
   bottom plane is found.
4. Extracts the five CAD walls with their outward normals.
5. Computes the signed deviation d = (p − c) · n of each scan point p
   to its closest point c on the assigned CAD wall.
   d > 0: scan outside the CAD; d < 0: scan inside the CAD.
6. Writes deviation maps and per-wall deviation statistics.

## Files

| File | Content |
|---|---|
| `TheAmter.py` | analysis script |
| `main.stl` | reference CAD (unscaled) |
| `SCM_low_2.stl`, `MLV_1.stl`, `MMV_1.stl`, `SA_1.stl`, `SA_MHPC_1-1_2.stl` | 3D scans of five example specimens |

Scaling factors used for each sample (S = 1 − directional shrinkage):

| Sample | S_x | S_y | S_z |
|---|---|---|---|
| SCM_low_2 | 0.93 | 0.95 | 0.84 |
| MLV_1 | 0.90 | 0.91 | 0.85 |
| MMV_1 | 0.90 | 0.91 | 0.88 |
| SA_1 | 0.92 | 0.92 | 0.86 |
| SA_MHPC_1-1_2 | 0.88 | 0.92 | 0.76 |

## Installation

Python 3.9–3.11 is recommended (Open3D wheels).

```
pip install -r requirements.txt
```

## Usage

Run from the repository folder:

```
python TheAmter.py SCM_low_2     # one sample
python TheAmter.py ALL           # all samples
```

To add a sample, put `<name>.stl` next to the script and add
`"<name>": (S_x, S_y, S_z)` to `SAMPLES` at the top of `TheAmter.py`.

## Output (`outputs/<sample>/`)

| File | Content |
|---|---|
| `<wall>_scan_deviation_mm.png` | deviation map (±6 mm, grey = CAD area without scan data) |
| `deviations_per_wall_<sample>.csv` | n, mean, mean \|d\|, std, median, p95 \|d\|, robust mean/std, coverage |
| `point_deviations_<sample>.csv` | per-point deviations (wall, u, v, d) |
| `<sample>_cad_vs_scan_3views.png` | CAD/scan overlay after alignment |
| `run_info.txt` | scaling, ICP fitness/RMSE, leveling, seed |

Random seeds are fixed, so repeated runs give the same result.

## Citation

If you use this code, please cite:

> [authors], [title], [journal], [year]. DOI: [doi]

## License

Code: MIT (see `LICENSE`).
