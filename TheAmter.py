# -*- coding: utf-8 -*-
"""
TheAmter - CAD-to-scan deviation analysis of paste-extruded specimens
=====================================================================

For every sample the script
  1. scales the CAD reference anisotropically (S_x, S_y, S_z),
  2. aligns the scan to the scaled CAD (PCA initialisation with the
     24 proper axis rotations, multi-stage point-to-plane ICP),
  3. levels the scan to its bottom plane (pitch + roll), if a valid
     bottom plane is found,
  4. extracts five CAD walls (front, back, left, right, top),
  5. computes the signed deviation d = (p - c) . n of each scan point
     p to its closest point c on the CAD wall (n = outward CAD normal),
  6. writes deviation maps, per-wall deviation statistics and, if
     enabled, the per-point deviations.

Sign convention: d > 0 -> scan outside the CAD (red),
                 d < 0 -> scan inside the CAD  (blue).

The script stops at the per-wall deviations. Any further evaluation
(ranking, combined scores) is left to the user.

Folder layout (relative to this file)
-------------------------------------
Everything in one folder:
  TheAmter.py, main.stl, <sample>.stl ...
main.stl is the unscaled reference CAD. Each scan is named
<sample>.stl, with <sample> a key in SAMPLES. Results go to
outputs/<sample>/ (created automatically).

Usage
-----
  python TheAmter.py              -> runs SAMPLE_NAME below
  python TheAmter.py MLV_1        -> runs one sample
  python TheAmter.py ALL          -> runs every sample in SAMPLES

Required packages: numpy, open3d, pyvista, vtk, matplotlib
"""

import os
import sys
import copy
import warnings
import itertools
from pathlib import Path

import numpy as np
import open3d as o3d
import pyvista as pv
import vtk
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

warnings.filterwarnings("ignore", message=r".*default value of `algorithm`.*")


# ============================================================
# 1. SAMPLES AND SCALING FACTORS  (S = 1 - directional shrinkage)
# ============================================================

# sample name (= scan file name without .stl): (S_x, S_y, S_z)
SAMPLES = {
    "SCM_low_2":     (0.93, 0.95, 0.84),
    "MLV_1":         (0.90, 0.91, 0.85),
    "MMV_1":         (0.90, 0.91, 0.88),
    "SA_1":          (0.92, 0.92, 0.86),
    "SA_MHPC_1-1_2": (0.88, 0.92, 0.76),
}

SAMPLE_NAME = "SCM_low_2"          # or "ALL"
if len(sys.argv) > 1:
    SAMPLE_NAME = sys.argv[1]


# ============================================================
# 2. PATHS
# ============================================================

# main.stl and all scan STLs are in the same folder as this script
BASE_DIR = Path(__file__).resolve().parent
REF_STL = BASE_DIR / "main.stl"
SCAN_DIR = BASE_DIR
OUTPUT_BASE = BASE_DIR / "outputs"

SAVE_OVERLAY_SCREENSHOT = True     # CAD vs. scan, three views
SAVE_POINT_DEVIATIONS = True       # per-point CSV (wall, u, v, d)


# ============================================================
# 3. SETTINGS
# ============================================================

RANDOM_SEED = 42

# --- alignment ---
VOXEL = 1.2
PCA_SAMPLE_N = 120_000
ICP_SAMPLE_N = 150_000

PLANE_DIST = 0.35
PLANE_ITERS = 5000
TRY_MANY_PLANES = 3

CAND_ICP_MAX_CORR = 6.0
CAND_ICP_ITERS = 40
N_REFINE_CANDIDATES = 3
AMBIGUITY_FITNESS_TOL = 0.01
AMBIGUITY_MIN_ANGLE_DEG = 90.0

ICP_STAGES = [("icp_coarse", 3.0), ("icp_mid", 1.5), ("icp_fine", 0.8)]
EXTRA_FINE_MAX_CORR = 0.5

# --- bottom-datum leveling ---
LEVEL_TO_BOTTOM = True
BOTTOM_BAND_MM = 8.0
BOTTOM_PLANE_DIST = 0.35
BOTTOM_PLANE_ITERS = 4000
LEVEL_MAX_TILT_DEG = 5.0
LEVEL_MIN_INLIERS = 2000
LEVEL_MIN_SPAN_FRAC = 0.5

# --- CAD wall detection ---
DOT_FRONT = 0.50
DOT_TOP = 0.75
DOT_BACK = 0.50
FRONT_BAND_MM = 45.0
TOP_BAND_MM = 6.0
BACK_BAND_MM = 12.0
SIDE_BAND_MM = 10.0
SIDE_MAX_ABS_NZ = 0.70
KEEP_REGIONS = 1

# front = y_min (-Y normals), back = y_max (+Y normals)
WALL_DIRECTIONS = {
    "front": np.array([0.0, -1.0, 0.0]),
    "back":  np.array([0.0, 1.0, 0.0]),
    "left":  np.array([-1.0, 0.0, 0.0]),
    "right": np.array([1.0, 0.0, 0.0]),
    "top":   np.array([0.0, 0.0, 1.0]),
}

# --- deviation ---
SURFACES = ["front", "back", "left", "right", "top"]
SURFACE_BAND_MM = {"front": 40.0, "back": 12.0, "left": 16.0,
                   "right": 16.0, "top": 12.0}
EDGE_LATERAL_TOL_MM = 0.5          # closest point must lie along the normal
UV_FOOTPRINT_MARGIN_MM = 3.0
N_SAMPLES_SCAN = 600_000
MIN_POINTS_PER_WALL = 200

# --- maps ---
COLOR_RANGE_MM = 6.0               # same colour scale for all samples
COLORMAP = "RdBu_r"
MISSING_COLOR = "#c8c8c8"          # CAD area without scan data
GRID_MM = 1.0
CAD_COVERAGE_DENSITY = 16.0        # CAD samples per mm^2 (coverage)
PREVIEW_MAX_TRIANGLES = 600_000    # 3-view picture only


# ============================================================
# 4. GENERAL HELPERS
# ============================================================

def set_seeds(seed=RANDOM_SEED):
    np.random.seed(seed)
    o3d.utility.random.seed(seed)


def nanstats(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    keys = ["n", "mean", "abs_mean", "std", "median",
            "p95_abs", "robust_mean", "robust_std"]
    if x.size == 0:
        return {k: (0 if k == "n" else np.nan) for k in keys}

    med = float(np.median(x))
    sigma_robust = 1.4826 * float(np.median(np.abs(x - med)))
    if sigma_robust > 0:
        keep = np.abs(x - med) <= 3.0 * sigma_robust
        xr = x[keep] if keep.any() else x
    else:
        xr = x

    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "abs_mean": float(np.mean(np.abs(x))),
        "std": float(np.std(x)),
        "median": med,
        "p95_abs": float(np.percentile(np.abs(x), 95.0)),
        "robust_mean": float(np.mean(xr)),
        "robust_std": float(np.std(xr)),
    }


def rotation_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rotation_matrix_from_vectors(a, b):
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]],
                   [v[2], 0, -v[0]],
                   [-v[1], v[0], 0]], dtype=float)
    return np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s**2 + 1e-12))


# ============================================================
# 5. MESH HELPERS
# ============================================================

def read_binary_stl_numpy(path):
    """Memory-light binary STL reader; returns None for ASCII STL."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), dtype="<u4")[0])
        if size != 84 + 50 * n:
            return None
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", 9), ("a", "<u2")])
        data = np.fromfile(f, dtype=rec, count=n)

    V = np.ascontiguousarray(data["v"].reshape(-1, 3))
    del data
    key = V.view(np.dtype((np.void, V.dtype.itemsize * 3))).ravel()
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    verts = V[first].astype(np.float64)
    tris = inv.reshape(-1, 3).astype(np.int32)
    ok = ((tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2])
          & (tris[:, 0] != tris[:, 2]))
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),
                                     o3d.utility.Vector3iVector(tris[ok]))


def load_mesh(path):
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    m = read_binary_stl_numpy(path)
    if m is None or len(m.triangles) == 0:
        m = o3d.io.read_triangle_mesh(path, enable_post_processing=True)
    if len(m.triangles) == 0:
        raise RuntimeError(f"Mesh has 0 triangles: {path}")
    m.compute_vertex_normals()
    return m


def scale_mesh_xyz(mesh, sx, sy, sz):
    m = copy.deepcopy(mesh)
    V = np.asarray(m.vertices, dtype=float)
    c = V.mean(axis=0)
    m.vertices = o3d.utility.Vector3dVector(
        (V - c) * np.array([sx, sy, sz], float) + c)
    m.compute_vertex_normals()
    return m


def mesh_to_pcd(mesh, n_points, voxel):
    pcd = mesh.sample_points_uniformly(number_of_points=int(n_points))
    if voxel and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel))
    pcd.estimate_normals()
    return pcd


def rotate_mesh(mesh, R, center):
    m = copy.deepcopy(mesh)
    T = np.eye(4)
    T[:3, :3] = R
    m.translate(-center)
    m.transform(T)
    m.translate(center)
    m.compute_vertex_normals()
    return m


def o3dmesh_to_pyvista(m):
    v = np.asarray(m.vertices)
    f = np.asarray(m.triangles)
    faces = np.hstack([np.full((f.shape[0], 1), 3, dtype=np.int64), f]).ravel()
    return pv.PolyData(v, faces)


def pyvista_tri_arrays(poly):
    poly = poly.triangulate()
    faces = np.asarray(poly.faces).reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise RuntimeError("Patch is not purely triangular.")
    return np.asarray(poly.points, float), faces[:, 1:].astype(np.int64)


# ============================================================
# 6. CAD BOTTOM TO XY
# ============================================================

def orient_mesh_bottom_to_xy(mesh):
    m = copy.deepcopy(mesh)
    work = m.sample_points_uniformly(number_of_points=int(PCA_SAMPLE_N))
    work.estimate_normals()
    best = None

    for _ in range(int(TRY_MANY_PLANES)):
        plane, inliers = work.segment_plane(
            distance_threshold=float(PLANE_DIST), ransac_n=3,
            num_iterations=int(PLANE_ITERS))
        if len(inliers) < 5000:
            break
        n = np.array(plane[:3], float)
        n /= np.linalg.norm(n) + 1e-12
        if n[2] < 0:
            n = -n
        R = rotation_matrix_from_vectors(n, np.array([0.0, 0.0, 1.0]))
        test = rotate_mesh(m, R, np.asarray(m.get_center()))
        test.translate((0, 0, -float(np.asarray(test.vertices)[:, 2].min())))
        score = (len(inliers), abs(n[2]))
        if best is None or score > best[0]:
            best = (score, test)
        work = work.select_by_index(inliers, invert=True)

    if best is None:
        m.translate((0, 0, -float(np.asarray(m.vertices)[:, 2].min())))
        return m
    return best[1]


# ============================================================
# 7. PCA + ICP ALIGNMENT
# ============================================================

def pca_frame(points_xyz):
    P = np.asarray(points_xyz, float)
    c = P.mean(axis=0)
    Q = P - c
    w, V = np.linalg.eigh((Q.T @ Q) / max(1, Q.shape[0] - 1))
    V = V[:, np.argsort(w)[::-1]]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
    return c, V


def all_proper_axis_rotations_24():
    mats = []
    for perm in itertools.permutations([0, 1, 2]):
        P = np.zeros((3, 3), float)
        for i, j in enumerate(perm):
            P[i, j] = 1.0
        for s in itertools.product([1.0, -1.0], repeat=3):
            Q = np.diag(s) @ P
            if np.linalg.det(Q) > 0.0:
                mats.append(Q)
    return mats


Q24 = all_proper_axis_rotations_24()


def icp(src, tgt, init_T, max_corr, iters=30):
    return o3d.pipelines.registration.registration_icp(
        src, tgt, float(max_corr), init_T,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=int(iters)))


def refine_icp(src, tgt, init_T, stages, verbose=True):
    T, reg = init_T.copy(), None
    for name, max_corr in stages:
        reg = icp(src, tgt, T, max_corr)
        T = reg.transformation
        if verbose:
            print(f"   {name}: fitness={reg.fitness:.4f} "
                  f"rmse={reg.inlier_rmse:.4f} max_corr={max_corr}")
    return T, reg


def best_candidate_alignment(scan_pcd, ref_pcd, ref_center):
    """24 PCA candidates -> quick ICP -> refine best N -> pick winner."""
    cs, Rs = pca_frame(np.asarray(scan_pcd.points))

    quick = []
    for Q in Q24:
        R = Q @ Rs.T
        T0 = np.eye(4)
        T0[:3, :3] = R
        T0[:3, 3] = ref_center - R @ cs
        reg = icp(scan_pcd, ref_pcd, T0, CAND_ICP_MAX_CORR, CAND_ICP_ITERS)
        quick.append((reg.fitness, reg.inlier_rmse, reg.transformation))
    quick.sort(key=lambda r: (-r[0], r[1]))

    chosen = []
    for f, rmse, T in quick:
        if all(rotation_angle_deg(T[:3, :3], c[2][:3, :3]) > 30.0
               for c in chosen):
            chosen.append((f, rmse, T))
        if len(chosen) >= N_REFINE_CANDIDATES:
            break

    refined = []
    for k, (f0, _, T) in enumerate(chosen):
        T_ref, reg = refine_icp(scan_pcd, ref_pcd, T, ICP_STAGES,
                                verbose=False)
        refined.append((reg.fitness, reg.inlier_rmse, T_ref, reg))
        print(f"   candidate {k + 1}: quick fitness={f0:.4f} -> "
              f"refined fitness={reg.fitness:.4f} rmse={reg.inlier_rmse:.4f}")
    refined.sort(key=lambda r: (-round(r[0], 4), r[1]))
    best = refined[0]

    ambiguous = False
    for other in refined[1:]:
        angle = rotation_angle_deg(best[2][:3, :3], other[2][:3, :3])
        if (best[0] - other[0] < AMBIGUITY_FITNESS_TOL
                and angle >= AMBIGUITY_MIN_ANGLE_DEG):
            ambiguous = True
            print(f"   WARNING: orientation ambiguous ({angle:.0f} deg, "
                  f"fitness {other[0]:.4f} vs {best[0]:.4f}). "
                  f"Check the 3-view image.")
    return best[2], best[3], ambiguous


# ============================================================
# 8. BOTTOM-DATUM LEVELING
# ============================================================

def find_scan_bottom_plane(mesh):
    pcd = mesh.sample_points_uniformly(number_of_points=int(PCA_SAMPLE_N))
    if VOXEL and VOXEL > 0:
        pcd = pcd.voxel_down_sample(float(VOXEL))
    P = np.asarray(pcd.points)

    zmin = float(P[:, 2].min())
    Pb = P[P[:, 2] <= zmin + float(BOTTOM_BAND_MM)]
    if Pb.shape[0] < 100:
        return None, None, False, "too few points near z_min"

    pcd_b = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pb))
    plane, inl = pcd_b.segment_plane(float(BOTTOM_PLANE_DIST), 3,
                                     int(BOTTOM_PLANE_ITERS))
    n = np.array(plane[:3], float)
    n /= np.linalg.norm(n) + 1e-12
    if n[2] < 0:
        n = -n

    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    Pin = Pb[np.asarray(inl, dtype=int)]
    frac = np.ptp(Pin[:, :2], axis=0) / np.maximum(np.ptp(P[:, :2], axis=0),
                                                    1e-9)

    if len(inl) < LEVEL_MIN_INLIERS:
        return n, Pin, False, f"only {len(inl)} plane inliers"
    if tilt > LEVEL_MAX_TILT_DEG:
        return n, Pin, False, f"plane tilt {tilt:.1f} deg"
    if np.any(frac < LEVEL_MIN_SPAN_FRAC):
        return n, Pin, False, (f"plane covers only "
                               f"{frac[0]:.0%} x {frac[1]:.0%} of footprint")
    return n, Pin, True, (f"tilt {tilt:.2f} deg, {len(inl)} inliers, "
                          f"span {frac[0]:.0%} x {frac[1]:.0%}")


def level_to_bottom_datum(mesh):
    n, Pin, ok, msg = find_scan_bottom_plane(mesh)
    print(f"   bottom plane: {msg}")
    if not ok:
        print("   -> leveling skipped, best-fit alignment kept.")
        return mesh, None

    R = rotation_matrix_from_vectors(n, np.array([0.0, 0.0, 1.0]))
    c = np.asarray(mesh.get_center())
    leveled = rotate_mesh(mesh, R, c)
    dz = -float(np.median(((Pin - c) @ R.T + c)[:, 2]))
    leveled.translate((0.0, 0.0, dz))

    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    print(f"   -> leveled: tilt {tilt:.3f} deg, dz={dz:+.3f} mm")
    return leveled, {"tilt_deg": tilt, "dz_mm": dz}


# ============================================================
# 9. CAD WALL PATCHES  (outward normals from the closed CAD)
# ============================================================

def cad_surface_with_normals(ref_poly):
    vtk_poly = ref_poly.extract_surface().triangulate().clean()
    nrm = vtk.vtkPolyDataNormals()
    nrm.SetInputData(vtk_poly)
    nrm.ComputeCellNormalsOn()
    nrm.ComputePointNormalsOff()
    nrm.ConsistencyOn()
    nrm.AutoOrientNormalsOn()
    nrm.SplittingOff()
    nrm.Update()

    surf = pv.wrap(nrm.GetOutput())
    cn = np.asarray(surf.cell_data["Normals"], float)
    cn /= np.linalg.norm(cn, axis=1)[:, None] + 1e-12
    surf.cell_data["CadNormal"] = cn
    return surf, cn, np.asarray(surf.cell_centers().points)


def keep_largest_regions(poly, keep_n=1):
    if poly is None or poly.n_cells < 5:
        return poly
    conn = poly.connectivity()
    if "RegionId" not in conn.cell_data:
        return poly
    sized = conn.compute_cell_sizes(length=False, area=True, volume=False)
    region = np.asarray(sized.cell_data["RegionId"])
    area = np.asarray(sized.cell_data["Area"])
    if region.size == 0:
        return poly
    areas = np.bincount(region, weights=area)
    chosen = np.argsort(-areas)[:max(1, int(keep_n))]
    ids = np.where(np.isin(region, chosen[areas[chosen] > 1e-12]))[0]
    if ids.size == 0:
        return poly
    return conn.extract_cells(ids).extract_surface().triangulate()


def finish_patch(surf, ids, name):
    if ids.size == 0:
        return None
    patch = surf.extract_cells(ids).extract_surface().triangulate()
    patch = keep_largest_regions(patch, KEEP_REGIONS)
    if patch is None or patch.n_cells == 0:
        return None
    cn = np.asarray(patch.cell_data["CadNormal"])
    if float(cn.mean(axis=0) @ WALL_DIRECTIONS[name]) < 0:
        print(f"   WARNING: {name} patch normals pointed inwards - flipped.")
        patch.cell_data["CadNormal"] = -cn
    return patch


def detect_patches(ref_poly):
    surf, cn, centers = cad_surface_with_normals(ref_poly)
    xmin, xmax, ymin, ymax, zmin, zmax = ref_poly.bounds

    def by_normal(name, dot_min, axis, from_, band):
        keep = (cn @ WALL_DIRECTIONS[name]) >= dot_min
        if from_ == "max":
            keep &= centers[:, axis] >= [xmax, ymax, zmax][axis] - band
        else:
            keep &= centers[:, axis] <= [xmin, ymin, zmin][axis] + band
        return finish_patch(surf, np.where(keep)[0], name)

    def side(name):
        if name == "left":
            mpos = centers[:, 0] <= xmin + SIDE_BAND_MM
        else:
            mpos = centers[:, 0] >= xmax - SIDE_BAND_MM
        mnz = np.abs(cn[:, 2]) <= SIDE_MAX_ABS_NZ
        mside = (cn @ WALL_DIRECTIONS[name]) >= 0.10
        for mask in (mpos & mnz & mside, mpos & mnz, mpos):
            ids = np.where(mask)[0]
            if ids.size:
                return finish_patch(surf, ids, name)
        return None

    return {
        "top":   by_normal("top", DOT_TOP, 2, "max", TOP_BAND_MM),
        "front": by_normal("front", DOT_FRONT, 1, "min", FRONT_BAND_MM),
        "back":  by_normal("back", DOT_BACK, 1, "max", BACK_BAND_MM),
        "left":  side("left"),
        "right": side("right"),
    }


# ============================================================
# 10. CLOSEST POINT + SIGNED DISTANCE
# ============================================================

class PatchDistance:
    """Vectorised closest point on a CAD patch (Open3D RaycastingScene)."""

    def __init__(self, patch):
        V, F = pyvista_tri_arrays(patch)
        self.normals = np.asarray(
            patch.triangulate().cell_data["CadNormal"], float)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)),
                                 o3d.core.Tensor(F.astype(np.uint32)))

    def query(self, pts):
        ans = self.scene.compute_closest_points(
            o3d.core.Tensor(pts.astype(np.float32)))
        cp = ans["points"].numpy().astype(float)
        n = self.normals[ans["primitive_ids"].numpy().astype(np.int64)]
        diff = pts - cp
        sd = np.einsum("ij,ij->i", diff, n)
        dist2 = np.einsum("ij,ij->i", diff, diff)
        lateral = np.sqrt(np.clip(dist2 - sd**2, 0.0, None))
        return cp, sd, np.sqrt(dist2), lateral


# ============================================================
# 11. UV PROJECTION + RASTER
# ============================================================

def wall_uv_basis(name, patch_points_xyz):
    origin = np.asarray(patch_points_xyz, float).mean(axis=0)
    if name in ("front", "back"):
        u, v = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    elif name in ("left", "right"):
        u, v = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    else:
        u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    return origin, u, v


def project_uv(P, origin, u, v):
    Q = P - origin
    return Q @ u, Q @ v


def raster(uu, vv, values, extent, grid_mm):
    umin, umax, vmin, vmax = extent
    nx = int(np.ceil((umax - umin) / grid_mm))
    ny = int(np.ceil((vmax - vmin) / grid_mm))
    ix = np.floor((uu - umin) / grid_mm).astype(int)
    iy = np.floor((vv - vmin) / grid_mm).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(values)
    idx = iy[ok] * nx + ix[ok]
    sums = np.bincount(idx, weights=values[ok], minlength=nx * ny)
    cnts = np.bincount(idx, minlength=nx * ny)
    img = np.full(nx * ny, np.nan)
    m = cnts > 0
    img[m] = sums[m] / cnts[m]
    return img.reshape(ny, nx), m.reshape(ny, nx)


def cad_patch_points(patch, density=CAD_COVERAGE_DENSITY):
    V, F = pyvista_tri_arrays(patch)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                  o3d.utility.Vector3iVector(F))
    n = max(1000, int(m.get_surface_area() * density))
    return np.asarray(m.sample_points_uniformly(number_of_points=n).points)


def save_map_png(img, missing, extent, out_path, vrange):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=220)
    ax.set_xlabel("u (mm)", fontsize=20)
    ax.set_ylabel("v (mm)", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)
    ax.imshow(np.ma.masked_where(~missing, missing.astype(float)),
              origin="lower", extent=extent, aspect="equal",
              cmap=ListedColormap([MISSING_COLOR]), vmin=0, vmax=1)
    im = ax.imshow(img, origin="lower", extent=extent, aspect="equal",
                   cmap=COLORMAP, vmin=-vrange, vmax=vrange)
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("deviation (mm)", fontsize=20)
    cb.ax.tick_params(labelsize=14)
    cb.ax.axhline(0, color="black", lw=0.5, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_overlay(ref_poly, scan_poly, out_path):
    pl = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(2100, 700),
                    border=False)
    for i, (label, view) in enumerate([("FRONT view", "xz"),
                                       ("SIDE view", "yz"),
                                       ("TOP view", "xy")]):
        pl.subplot(0, i)
        pl.add_mesh(ref_poly, style="wireframe", line_width=1.2,
                    color="black")
        pl.add_mesh(scan_poly, opacity=0.55, color="tomato")
        pl.add_text(label, font_size=9, color="black", position="upper_edge")
        if view == "xz":
            pl.view_xz(negative=True)
        elif view == "yz":
            pl.view_yz()
        else:
            pl.view_xy()
        pl.set_background("white")
    pl.show(screenshot=str(out_path), auto_close=True)


# ============================================================
# 12. WALL ASSIGNMENT
# ============================================================

def assign_walls(walls, scan_pts, cad_patches):
    """
    A scan point is a candidate for a wall if
      - |d| <= SURFACE_BAND_MM[wall], and
      - its closest CAD point is reached along the wall normal
        (lateral offset <= EDGE_LATERAL_TOL_MM, i.e. not an edge clamp).
    Each point is then owned by ONE wall: the candidate with the smallest
    Euclidean point-to-patch distance. Corners are not counted twice.
    """
    score = np.full((len(walls), len(scan_pts)), np.inf)
    cache = {}
    for k, name in enumerate(walls):
        cp, sd, dist, lat = PatchDistance(cad_patches[name]).query(scan_pts)
        valid = (np.abs(sd) <= SURFACE_BAND_MM[name]) & \
                (lat <= EDGE_LATERAL_TOL_MM)
        score[k, valid] = dist[valid]
        cache[name] = (cp, sd)

    owner = np.argmin(score, axis=0)
    has_owner = np.isfinite(score.min(axis=0))

    per_wall = {}
    for k, name in enumerate(walls):
        sel = has_owner & (owner == k)
        cp, sd = cache[name]
        patch = cad_patches[name]
        origin, u_ax, v_ax = wall_uv_basis(name, patch.points)
        uu, vv = project_uv(cp[sel], origin, u_ax, v_ax)
        d = sd[sel]

        pu, pv_ = project_uv(np.asarray(patch.points), origin, u_ax, v_ax)
        mrg = UV_FOOTPRINT_MARGIN_MM
        extent = (pu.min() - mrg, pu.max() + mrg,
                  pv_.min() - mrg, pv_.max() + mrg)
        in_uv = ((uu >= extent[0]) & (uu <= extent[1])
                 & (vv >= extent[2]) & (vv <= extent[3]))

        per_wall[name] = {"uu": uu[in_uv], "vv": vv[in_uv], "d": d[in_uv],
                          "extent": extent, "origin": origin,
                          "u": u_ax, "v": v_ax}
        print(f"   {name:>5s}: assigned={int(in_uv.sum())}")
    return per_wall


# ============================================================
# 13. ONE SAMPLE
# ============================================================

def resolve_sample(name):
    req = name.strip()
    if req.lower().endswith(".stl"):
        req = req[:-4]
    hits = [n for n in SAMPLES if n.casefold() == req.casefold()]
    if len(hits) != 1:
        raise ValueError(f"Unknown sample: {name}\nAvailable: {list(SAMPLES)}")
    sample = hits[0]
    scans = [p for p in SCAN_DIR.iterdir()
             if p.is_file() and p.suffix.casefold() == ".stl"
             and p.stem.casefold() == sample.casefold()]
    if len(scans) != 1:
        raise FileNotFoundError(f"Expected one file {sample}.stl in "
                                f"{SCAN_DIR}, found {len(scans)}.")
    return sample, scans[0]


def run_sample(sample_name):
    set_seeds()
    sample, scan_stl = resolve_sample(sample_name)
    sx, sy, sz = SAMPLES[sample]
    out_dir = OUTPUT_BASE / sample
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Sample: {sample}   scale: {sx}, {sy}, {sz}")
    print(f"Scan:   {scan_stl}")
    print(f"Output: {out_dir}")
    print("=" * 60)

    # --- CAD ---
    ref_oriented = orient_mesh_bottom_to_xy(
        scale_mesh_xyz(load_mesh(REF_STL), sx, sy, sz))
    ref_pcd = mesh_to_pcd(ref_oriented, ICP_SAMPLE_N, VOXEL)
    ref_center = ref_pcd.get_center()

    # --- scan ---
    scan = load_mesh(scan_stl)
    scan.remove_duplicated_vertices()
    scan.remove_unreferenced_vertices()
    scan.compute_vertex_normals()
    print(f"Scan triangles: {len(scan.triangles):,}")
    scan_pcd = mesh_to_pcd(scan, ICP_SAMPLE_N, VOXEL)

    print(f"\n1) 24-axis candidates + refinement of the best "
          f"{N_REFINE_CANDIDATES}...")
    T, _, ambiguous = best_candidate_alignment(scan_pcd, ref_pcd, ref_center)

    print("\n2) Extra-fine ICP...")
    scan_pcd.transform(T)
    T_extra, reg_extra = refine_icp(scan_pcd, ref_pcd, np.eye(4),
                                    [("icp_extra_fine", EXTRA_FINE_MAX_CORR)])
    scan.transform(T_extra @ T)
    scan.compute_vertex_normals()

    level_info = None
    if LEVEL_TO_BOTTOM:
        print("\n3) Bottom-datum leveling...")
        scan, level_info = level_to_bottom_datum(scan)

    # --- CAD walls ---
    print("\n4) Detecting CAD walls...")
    ref_poly = o3dmesh_to_pyvista(ref_oriented)
    cad_patches = detect_patches(ref_poly)
    walls = [w for w in SURFACES if cad_patches.get(w) is not None
             and cad_patches[w].n_cells >= 10]
    if not walls:
        raise RuntimeError("No CAD wall patches were identified.")

    if SAVE_OVERLAY_SCREENSHOT:
        try:
            light = (scan.simplify_quadric_decimation(PREVIEW_MAX_TRIANGLES)
                     if len(scan.triangles) > PREVIEW_MAX_TRIANGLES else scan)
            save_overlay(ref_poly, o3dmesh_to_pyvista(light),
                         out_dir / f"{sample}_cad_vs_scan_3views.png")
            print("   saved 3-view comparison")
        except Exception as e:
            print(f"   3-view screenshot skipped: {e}")

    # --- deviations ---
    print("\n5) Sampling scan and computing deviations...")
    spcd = scan.sample_points_uniformly(number_of_points=int(N_SAMPLES_SCAN))
    per_wall = assign_walls(walls, np.asarray(spcd.points, float),
                            cad_patches)

    vrange = float(COLOR_RANGE_MM)
    rows, point_rows = [], []
    for name in SURFACES:
        w = per_wall.get(name)
        if w is None or w["d"].size < MIN_POINTS_PER_WALL:
            print(f"[SKIP] {name}")
            continue

        st = nanstats(w["d"])
        cu, cv = project_uv(cad_patch_points(cad_patches[name]),
                            w["origin"], w["u"], w["v"])
        _, cad_occ = raster(cu, cv, np.zeros_like(cu), w["extent"], GRID_MM)
        img, scan_occ = raster(w["uu"], w["vv"], w["d"], w["extent"],
                               GRID_MM)
        coverage = 100.0 * (cad_occ & scan_occ).sum() / max(cad_occ.sum(), 1)
        save_map_png(img, cad_occ & ~scan_occ, w["extent"],
                     out_dir / f"{name}_scan_deviation_mm.png", vrange)

        print(f"[DEV] {name:>5s} | mean={st['mean']:+.3f} "
              f"|d|={st['abs_mean']:.3f} median={st['median']:+.3f} "
              f"std={st['std']:.3f} r_std={st['robust_std']:.3f} "
              f"coverage={coverage:.1f}%")
        rows.append({"surface": name, **st, "coverage_pct": coverage})
        if SAVE_POINT_DEVIATIONS:
            point_rows.append((name, w["uu"], w["vv"], w["d"]))

    # --- outputs ---
    cols = ["surface", "n", "mean", "abs_mean", "std", "median",
            "p95_abs", "robust_mean", "robust_std", "coverage_pct"]
    with open(out_dir / f"deviations_per_wall_{sample}.csv", "w",
              encoding="utf-8") as f:
        f.write("surface,n_points,mean_mm,abs_mean_mm,std_mm,median_mm,"
                "p95_abs_mm,robust_mean_mm,robust_std_mm,coverage_pct\n")
        for r in rows:
            f.write(",".join(str(r[c]) if c in ("surface", "n")
                             else f"{r[c]:.6f}" for c in cols) + "\n")

    if SAVE_POINT_DEVIATIONS:
        with open(out_dir / f"point_deviations_{sample}.csv", "w",
                  encoding="utf-8") as f:
            f.write("surface,u_mm,v_mm,d_mm\n")
            for name, uu, vv, d in point_rows:
                for a, b, c in zip(uu, vv, d):
                    f.write(f"{name},{a:.3f},{b:.3f},{c:.4f}\n")

    with open(out_dir / "run_info.txt", "w", encoding="utf-8") as f:
        f.write(f"Sample: {sample}\nCAD: {REF_STL.name}\n"
                f"Scan: {scan_stl.name}\n")
        f.write(f"Scaling factors (S_x, S_y, S_z): {sx}, {sy}, {sz}\n")
        f.write(f"Final ICP fitness / RMSE: {reg_extra.fitness:.4f} / "
                f"{reg_extra.inlier_rmse:.4f} mm\n")
        f.write(f"Orientation ambiguous: {ambiguous}\n")
        f.write(f"Bottom leveling: "
                f"{level_info if level_info else 'not applied'}\n")
        f.write(f"Colour range: +/-{vrange:.1f} mm ({COLORMAP}); "
                f"grey = CAD area without scan data\n")
        f.write(f"Random seed: {RANDOM_SEED}\n")
        f.write("Note: n_points are surface samples, not independent "
                "measurements.\n")

    print(f"\nDone: {sample} -> {out_dir}\n")


# ============================================================
# 14. MAIN
# ============================================================

def main():
    if not REF_STL.is_file():
        raise FileNotFoundError(f"Reference CAD not found: {REF_STL}")
    if not SCAN_DIR.is_dir():
        raise FileNotFoundError(f"Scan directory not found: {SCAN_DIR}")

    names = list(SAMPLES) if SAMPLE_NAME.upper() == "ALL" else [SAMPLE_NAME]
    for name in names:
        try:
            run_sample(name)
        except FileNotFoundError as e:
            if len(names) == 1:
                raise
            print(f"[SKIP SAMPLE] {name}: {e}")


if __name__ == "__main__":
    main()