#!/usr/bin/env python3
"""Large land--water ERA5 domain for the n_o ~ N experiment (Section 5.3).

The domain is a rectangle in a Lambert conformal conic (LCC) projection of the
sphere centred on the north-eastern United States and the western North
Atlantic.  Projected coordinates are in units of degrees of great-circle arc
(1 unit = 111.19 km), so that inverse ranges kappa are directly comparable with
the degree-based values of the Massachusetts experiment (Table 1), while the
conformal projection keeps the local metric isotropic over the 30+ degrees of
latitude spanned by the domain (scale error below ~7%).

Sub-commands
------------
explore   print n_o, land fraction and the expected number of DoFs for a set
          of candidate rectangles
data      build the observation files: ERA5 grid points inside the interior
          rectangle (projected coordinates), the n_r = 46 July monthly means
          1979--2024 minus a single global scalar (as in Section 5.3), plus a
          lon/lat file and metadata
mesh      Gmsh mesh of the interior rectangle and an exterior pad; each cell is
          tagged land/water from the ERA5 land--sea mask at its centroid
          (MaterialID 1 interior land, 2 interior water, 3 exterior land,
          4 exterior water, as in generate_ma_mesh.py)
check     compare the RDA monthly means with the CDS file of the MA experiment

Data: NCAR RDA mirror of ERA5 (ds633.1 monthly means of daily means, 1979--2022;
ds633.0 hourly analyses averaged over July for 2023 and 2024), downloaded by
download_era5_rda.sh.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
# data folder: $WM_DATA, else "data" next to the repository (the layout of cluster_jobs/env.sh)
DATA = os.environ.get("WM_DATA", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data")))

R_DEG = 180.0 / np.pi  # sphere radius in "degree" units -> 1 unit = 1 deg of arc

# ------------------------------------------------------------------ projection
PROJ = dict(phi1=30.0, phi2=50.0, phi0=40.0, lam0=-74.0)


class LCC:
    def __init__(self, phi1, phi2, phi0, lam0):
        p1, p2, p0 = np.radians([phi1, phi2, phi0])
        self.n = np.log(np.cos(p1) / np.cos(p2)) / np.log(
            np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2))
        self.F = np.cos(p1) * np.tan(np.pi / 4 + p1 / 2) ** self.n / self.n
        self.rho0 = R_DEG * self.F / np.tan(np.pi / 4 + p0 / 2) ** self.n
        self.lam0 = np.radians(lam0)

    def fwd(self, lon, lat):
        rho = R_DEG * self.F / np.tan(np.pi / 4 + np.radians(lat) / 2) ** self.n
        th = self.n * (np.radians(lon) - self.lam0)
        return rho * np.sin(th), self.rho0 - rho * np.cos(th)

    def inv(self, x, y):
        rho = np.sqrt(x ** 2 + (self.rho0 - y) ** 2)
        th = np.arctan2(x, self.rho0 - y)
        lat = 2 * np.arctan((R_DEG * self.F / rho) ** (1.0 / self.n)) - np.pi / 2
        lon = self.lam0 + th / self.n
        return np.degrees(lon), np.degrees(lat)

    def scale(self, lat):
        """Point scale factor k(lat) of the projection."""
        p = np.radians(lat)
        return self.n * R_DEG * self.F / np.tan(np.pi / 4 + p / 2) ** self.n / (R_DEG * np.cos(p))


proj = LCC(**PROJ)


def set_proj(lam0, phi0):
    """Re-centre the projection (standard parallels phi0 -/+ 10 degrees)."""
    global proj, PROJ
    PROJ = dict(phi1=phi0 - 10.0, phi2=phi0 + 10.0, phi0=phi0, lam0=lam0)
    proj = LCC(**PROJ)
    return proj


# Domain B (chosen for the experiment): ice-free box over the eastern/central
# US, the Gulf of Mexico, the Caribbean edge and the western North Atlantic.
DOMAIN_B = dict(lam0=-82.0, phi0=34.0, rect=(-22.4, 33.6, -15.75, 19.25))

RAW = os.environ.get("ERA5_RAW", os.path.join(DATA, "era5_raw"))
LSM_FILE = "e5.oper.invariant.128_172_lsm.ll025sc.1979010100_1979010100.nc"


def load_lsm():
    import xarray as xr
    ds = xr.open_dataset(os.path.join(RAW, LSM_FILE))
    lsm = ds["LSM"].values[0].astype(float)  # (721, 1440), lat 90 -> -90, lon 0 -> 359.75
    lat = ds["latitude"].values.astype(float)
    lon = ds["longitude"].values.astype(float)
    ds.close()
    return lon, lat, lsm


def grid_subset(lon, lat, box):
    """Index ranges of the 0.25 deg grid covering the lon/lat box (lon in -180..180)."""
    lon_w = np.where(lon > 180, lon - 360, lon)
    jj = np.where((lon_w >= box[0]) & (lon_w <= box[1]))[0]
    ii = np.where((lat >= box[2]) & (lat <= box[3]))[0]
    return ii, jj, lon_w


def interior_points(rect, lon, lat, inset=0.0):
    """ERA5 grid points whose projected coordinates are inside the rectangle."""
    x0, x1, y0, y1 = rect
    # lon/lat bounding box of the rectangle (generous)
    xs = np.linspace(x0, x1, 200)
    ys = np.linspace(y0, y1, 200)
    X, Y = np.meshgrid(xs, ys)
    LO, LA = proj.inv(X, Y)
    box = (LO.min() - 1, LO.max() + 1, LA.min() - 1, LA.max() + 1)
    ii, jj, lon_w = grid_subset(lon, lat, box)
    LON, LAT = np.meshgrid(lon_w[jj], lat[ii])
    px, py = proj.fwd(LON, LAT)
    inside = (px > x0 + inset) & (px < x1 - inset) & (py > y0 + inset) & (py < y1 - inset)
    return ii, jj, LON, LAT, px, py, inside


def load_elevation():
    """ERA5 surface elevation (m) from the invariant geopotential (param 128.129)."""
    import xarray as xr
    ds = xr.open_dataset(os.path.join(RAW, "e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc"))
    name = [v for v in ds.data_vars if v.upper() == "Z"][0]
    z = ds[name].values[0].astype(float) / 9.80665
    ds.close()
    return z


# Seven-region scheme "b7" (domain B): physically defined sub-regions.
#   code  region                                   MaterialID interior/exterior
#   0     northern lowland (July-mean skt < 26 C)  1 / 3
#   1     warm Atlantic    (July-mean SST >= 24 C)  2 / 4
#   2     highland land    (ERA5 elevation >= 1000 m) 5 / 6
#   3     cool Atlantic    (July-mean SST < 24 C)   7 / 8
#   4     southern lowland (July-mean skt >= 26 C)  9 / 10
#   5     Gulf of Mexico and Caribbean Sea           11 / 12
#   6     Great Lakes (inland water)                 13 / 14
B7_NAMES = ["northern lowland", "warm Atlantic", "highland", "cool Atlantic", "southern lowland",
            "Gulf of Mexico & Caribbean", "Great Lakes"]
B7_MAT = [(1, 3), (2, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14)]


def classify_b7(lon_w, lat, lsm, elev, clim, t_land=26.0, t_sea=24.0, z_high=1000.0, sigma=2.0, min_size=60):
    """Region code (0..6) of every point of a lon/lat grid (lat descending).

    The July climatology is smoothed separately over land and over water
    (Gaussian, sigma grid points) before the isotherm thresholds are applied,
    and connected fragments smaller than min_size grid points are merged into
    the surrounding region, so that the regions are contiguous.  The Caribbean
    is the water south of the Greater Antilles (lat < 21.5 N west of 74 W,
    lat < 18.5 N between 74 W and 64 W); the Gulf of Mexico is the water west
    of 81 W between 17.8 N and 31 N.
    """
    from scipy.ndimage import gaussian_filter, label
    LON, LAT = np.meshgrid(lon_w, lat)
    land = lsm >= 0.5
    lab, _ = label(~land)
    i0 = int(np.argmin(np.abs(lat - 30.0)))
    j0 = int(np.argmin(np.abs(lon_w + 60.0)))
    ocean = lab == lab[i0, j0]
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    ocean = ocean | (np.isin(lab, edge[edge > 0]))

    def masked_smooth(field, mask):
        f = np.where(mask & np.isfinite(field), field, 0.0)
        w = gaussian_filter(mask.astype(float), sigma)
        return np.where(mask, gaussian_filter(f, sigma) / np.maximum(w, 1e-12), np.nan)

    cl_land = masked_smooth(clim, land)
    cl_sea = masked_smooth(clim, ~land)
    gulf = ocean & (LON < -81.0) & (LAT > 17.8) & (LAT < 31.0)
    carib = ocean & (((LON < -74.0) & (LAT < 21.5)) | ((LON >= -74.0) & (LON < -64.0) & (LAT < 18.5)))
    reg = np.full(lsm.shape, 1, dtype=int)
    reg[land & (elev < z_high) & (cl_land < t_land)] = 0
    reg[land & (elev < z_high) & (cl_land >= t_land)] = 4
    reg[land & (elev >= z_high)] = 2
    reg[ocean & (cl_sea < t_sea)] = 3
    reg[gulf | carib] = 5
    reg[(~land) & (~ocean)] = 6
    # merge small fragments (within land or within water) into their neighbours
    for it in range(3):
        changed = 0
        for k in range(7):
            labk, nk = label(reg == k)
            if nk == 0:
                continue
            sizes = np.bincount(labk.ravel())
            for comp in np.where(sizes[1:] < min_size)[0] + 1:
                mk = labk == comp
                ring = np.zeros_like(mk)
                ring[1:] |= mk[:-1]; ring[:-1] |= mk[1:]; ring[:, 1:] |= mk[:, :-1]; ring[:, :-1] |= mk[:, 1:]
                ring &= ~mk
                same_kind = ring & (land == land[mk][0])
                cand = reg[same_kind] if same_kind.any() else reg[ring]
                cand = cand[cand != k]
                if k == 6 or cand.size == 0:
                    continue
                reg[mk] = np.bincount(cand).argmax()
                changed += 1
        if changed == 0:
            break
    return reg


def b7_grid(box=(-130.0, -20.0, 5.0, 66.0), clim_file=None):
    """Region codes on the 0.25 deg grid of the smoothness map (lon/lat/clim)."""
    clim_file = clim_file or os.path.join(DATA, "era5_large/smoothness_map.npz")
    sm = np.load(clim_file)
    lon, lat, lsm_full = load_lsm()
    lon_w = np.where(lon > 180, lon - 360, lon)
    ii = np.array([int(np.argmin(np.abs(lat - a))) for a in sm["lat"]])
    jj = np.array([int(np.argmin(np.abs(lon_w - o))) for o in sm["lon"]])
    lsm = lsm_full[np.ix_(ii, jj)]
    elev = load_elevation()[np.ix_(ii, jj)]
    return sm["lon"], sm["lat"], classify_b7(sm["lon"], sm["lat"], lsm, elev, sm["clim"])


def bilinear_lsm(lsm, lon_w_grid, lat_grid, qlon, qlat):
    """Bilinear interpolation of the 0.25 deg land--sea mask at (qlon, qlat)."""
    from scipy.interpolate import RegularGridInterpolator
    lat_asc = lat_grid[::-1]
    order = np.argsort(lon_w_grid)
    f = RegularGridInterpolator((lat_asc, lon_w_grid[order]), lsm[::-1][:, order],
                                bounds_error=False, fill_value=0.0)
    return f(np.column_stack([qlat, qlon]))


CANDIDATES = {
    # name: (x0, x1, y0, y1) in projected degree units around (lam0, phi0) = (-70, 40)
    "A_30x24": (-15.0, 15.0, -12.0, 12.0),
    "B_36x26": (-18.0, 18.0, -13.0, 13.0),
    "C_40x28": (-20.0, 20.0, -14.0, 14.0),
    "D_44x30": (-22.0, 22.0, -15.0, 15.0),
    "E_40x30s": (-20.0, 20.0, -16.0, 14.0),
    "F_48x30": (-24.0, 24.0, -15.0, 15.0),
    "G_44x32w": (-25.0, 19.0, -16.0, 16.0),
}


def cmd_explore(args):
    lon, lat, lsm = load_lsm()
    for name, rect in CANDIDATES.items():
        ii, jj, LON, LAT, px, py, inside = interior_points(rect, lon, lat)
        L = lsm[np.ix_(ii, jj)]
        n_o = int(inside.sum())
        land = float((L[inside] >= 0.5).mean())
        area = (rect[1] - rect[0]) * (rect[3] - rect[2])
        lo_c, la_c = proj.inv(np.array([rect[0], rect[1], rect[0], rect[1], 0.0]),
                              np.array([rect[2], rect[2], rect[3], rect[3], 0.0]))
        print(f"{name:10s} rect={rect} area={area:6.0f} n_o={n_o:6d} land={land:.3f} "
              f"N(h=.20)~{area / (0.866 * 0.20 ** 2):7.0f} N(h=.22)~{area / (0.866 * 0.22 ** 2):7.0f} "
              f"N(h=.25)~{area / (0.866 * 0.25 ** 2):7.0f}  corners lon={np.round(lo_c, 1)} lat={np.round(la_c, 1)}")


def july_fields(ii, jj):
    """July monthly means 1979-2024 on the index subset; returns (years, array[n_r, ni, nj])."""
    import xarray as xr
    years, fields = [], []
    for y in range(1979, 2023):
        f = os.path.join(RAW, f"e5.moda.an.sfc.128_235_skt.ll025sc.{y}010100_{y}120100.nc")
        ds = xr.open_dataset(f)
        v = ds["SKT"]
        t = ds["time"].values
        k = int(np.where(t.astype("datetime64[M]").astype(int) % 12 + 1 == 7)[0][0])
        fields.append(v.isel(time=k).values[np.ix_(ii, jj)].astype(float))
        years.append(y)
        ds.close()
    for y in (2023, 2024):
        f = os.path.join(RAW, f"e5.oper.an.sfc.128_235_skt.ll025sc.{y}070100_{y}073123.nc")
        ds = xr.open_dataset(f)
        v = ds["SKT"]
        assert v.shape[0] == 744, f"{f}: expected 744 hourly fields, got {v.shape[0]}"
        sub = v.isel(latitude=slice(int(ii[0]), int(ii[-1]) + 1),
                     longitude=slice(int(jj[0]), int(jj[-1]) + 1)).values.astype(float)
        fields.append(sub.mean(axis=0))
        years.append(y)
        ds.close()
    return np.array(years), np.stack(fields)


def cmd_data(args):
    rect = tuple(args.rect)
    lon, lat, lsm = load_lsm()
    ii, jj, LON, LAT, px, py, inside = interior_points(rect, lon, lat, inset=args.inset)
    # the 0.25 deg longitude indices must be contiguous for the hourly subsetting
    assert np.all(np.diff(jj) == 1) and np.all(np.diff(ii) == 1), "non-contiguous subset (dateline?)"
    years, F = july_fields(ii, jj)
    sel = inside.ravel()
    Y = F.reshape(F.shape[0], -1).T[sel]  # (n_o, n_r), Kelvin
    good = np.all(np.isfinite(Y), axis=1)
    coords = np.column_stack([px.ravel()[sel], py.ravel()[sel]])[good]
    lonlat = np.column_stack([LON.ravel()[sel], LAT.ravel()[sel]])[good]
    land = (lsm[np.ix_(ii, jj)].ravel()[sel] >= 0.5)[good]
    Y = Y[good]
    grand = float(Y.mean())
    Yc = Y - grand  # single global scalar, as in Section 5.3
    os.makedirs(args.outdir, exist_ok=True)
    np.savetxt(os.path.join(args.outdir, "obs_coords.txt"), coords, fmt="%.10f",
               header="x y (LCC, degree units)")
    np.savetxt(os.path.join(args.outdir, "obs_lonlat.txt"), np.column_stack([lonlat, land]),
               fmt="%.4f %.4f %d", header="lon lat era5_land(lsm>=0.5)")
    np.savetxt(os.path.join(args.outdir, "obs_replicates.txt"), Yc, fmt="%.8e")
    meta = dict(rect=rect, inset=args.inset, proj=PROJ, n_o=int(Y.shape[0]), n_r=int(Y.shape[1]),
                years=[int(years[0]), int(years[-1])], grand_mean_K=grand,
                land_fraction=float(land.mean()), source="NCAR RDA ds633.1/ds633.0 ERA5 skt, July")
    with open(os.path.join(args.outdir, "obs_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


def cmd_mesh(args):
    import gmsh
    rect = tuple(args.rect)
    x0, x1, y0, y1 = rect
    w = args.pad
    lon, lat, lsm = load_lsm()
    lon_w = np.where(lon > 180, lon - 360, lon)

    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("era5_large")
    geo = gmsh.model.geo
    hi, he = args.h, args.h_ext
    pi = [geo.addPoint(x0, y0, 0, hi), geo.addPoint(x1, y0, 0, hi),
          geo.addPoint(x1, y1, 0, hi), geo.addPoint(x0, y1, 0, hi)]
    pe = [geo.addPoint(x0 - w, y0 - w, 0, he), geo.addPoint(x1 + w, y0 - w, 0, he),
          geo.addPoint(x1 + w, y1 + w, 0, he), geo.addPoint(x0 - w, y1 + w, 0, he)]
    li = [geo.addLine(pi[k], pi[(k + 1) % 4]) for k in range(4)]
    le = [geo.addLine(pe[k], pe[(k + 1) % 4]) for k in range(4)]
    ci = geo.addCurveLoop(li)
    ce = geo.addCurveLoop(le)
    s_int = geo.addPlaneSurface([ci])
    s_ext = geo.addPlaneSurface([ce, ci])
    geo.synchronize()
    gmsh.model.addPhysicalGroup(2, [s_int], tag=1, name="interior")
    gmsh.model.addPhysicalGroup(2, [s_ext], tag=2, name="exterior")
    gmsh.model.addPhysicalGroup(1, le, tag=12, name="outer")
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay: near-equilateral triangles
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    gmsh.model.mesh.generate(2)
    if args.optimize:
        gmsh.model.mesh.optimize("Laplace2D")

    node_tags, node_xyz, _ = gmsh.model.mesh.getNodes()
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    xyz = node_xyz.reshape(-1, 3)
    tris, inter = [], []
    for surf, is_int in ((s_int, True), (s_ext, False)):
        _, _, en = gmsh.model.mesh.getElements(dim=2, tag=surf)
        conn = np.array(en[0], dtype=np.int64).reshape(-1, 3)
        for t in conn:
            tris.append([tag_to_idx[int(t[0])], tag_to_idx[int(t[1])], tag_to_idx[int(t[2])]])
            inter.append(is_int)
    gmsh.finalize()
    tris = np.array(tris)
    inter = np.array(inter)
    cx = xyz[tris, 0].mean(axis=1)
    cy = xyz[tris, 1].mean(axis=1)
    clon, clat = proj.inv(cx, cy)
    land = bilinear_lsm(lsm, lon_w, lat, clon, clat) >= 0.5
    region = np.where(inter, np.where(land, 1, 2), np.where(land, 3, 4))
    if args.scheme == "b7":
        # nearest-grid-point region of the cell centroid (same grid as the data)
        glon, glat, greg = b7_grid()
        jn = np.clip(np.round((clon - glon[0]) / (glon[1] - glon[0])).astype(int), 0, len(glon) - 1)
        inn = np.clip(np.round((clat - glat[0]) / (glat[1] - glat[0])).astype(int), 0, len(glat) - 1)
        code = greg[inn, jn]
        region = np.array([B7_MAT[c][0] if it else B7_MAT[c][1] for c, it in zip(code, inter)])
        for c, nm in enumerate(B7_NAMES):
            print(f"  region {c} {nm:28s}: interior cells {int((region == B7_MAT[c][0]).sum()):6d}, "
                  f"exterior {int((region == B7_MAT[c][1]).sum()):5d}")
    elif args.highland > 0:
        # land cells whose ERA5 elevation exceeds the threshold form a separate
        # highland region: MaterialID 5 (interior) / 6 (exterior)
        elev = bilinear_lsm(load_elevation(), lon_w, lat, clon, clat)
        high = land & (elev >= args.highland)
        region = np.where(high, np.where(inter, 5, 6), region)
    if args.scheme != "b7" and args.cold_sst > 0:
        # water cells whose 1979-2024 July-mean skin temperature is below the
        # threshold (subpolar / ice-influenced water: Labrador Sea, Hudson Bay,
        # Gulf of St. Lawrence) form a separate region: MaterialID 7 / 8
        from scipy.interpolate import RegularGridInterpolator
        sm = np.load(args.clim_file)
        f = RegularGridInterpolator((sm["lat"][::-1], sm["lon"]), sm["clim"][::-1], bounds_error=False,
                                    fill_value=np.nan)
        cl = f(np.column_stack([clat, clon]))
        cold = (~land) & np.isfinite(cl) & (cl < args.cold_sst)
        region = np.where(cold, np.where(inter, 7, 8), region)
    n_nodes = xyz.shape[0]
    is_int_node = np.zeros(n_nodes, bool)
    is_int_node[np.unique(tris[inter])] = True
    on_ext_node = np.zeros(n_nodes, bool)
    on_ext_node[np.unique(tris[~inter])] = True
    n_free = int((is_int_node & ~on_ext_node).sum())
    print(f"mesh: {n_nodes} nodes, {len(tris)} triangles; interior cells {int(inter.sum())} "
          f"(land {int((region == 1).sum())}, water {int((region == 2).sum())}); exterior cells "
          f"{int((~inter).sum())} (land {int((region == 3).sum())}, water {int((region == 4).sum())}); "
          f"highland interior/exterior {int((region == 5).sum())}/{int((region == 6).sum())}; "
          f"cold water interior/exterior {int((region == 7).sum())}/{int((region == 8).sum())}; "
          f"free (interior) DoFs ~ {n_free}")
    with open(args.out, "w") as f:
        f.write("# vtk DataFile Version 3.0\nERA5 large land-water domain (LCC degree units)\nASCII\n"
                "DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {n_nodes} double\n")
        for c in xyz:
            f.write(f"{c[0]:.12g} {c[1]:.12g} 0\n")
        f.write(f"\nCELLS {len(tris)} {4 * len(tris)}\n")
        for t in tris:
            f.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        f.write(f"\nCELL_TYPES {len(tris)}\n" + "5\n" * len(tris))
        f.write(f"\nCELL_DATA {len(tris)}\nSCALARS MaterialID int 1\nLOOKUP_TABLE default\n")
        for r in region:
            f.write(f"{int(r)}\n")
    info = dict(rect=rect, pad=w, h=hi, h_ext=he, n_nodes=int(n_nodes), n_cells=int(len(tris)),
                n_free_est=n_free, highland_threshold_m=args.highland, cells_interior_land=int((region == 1).sum()),
                cells_interior_highland=int((region == 5).sum()), cold_sst_C=args.cold_sst,
                cells_interior_cold_water=int((region == 7).sum()),
                cells_interior_water=int((region == 2).sum()), proj=PROJ)
    with open(os.path.splitext(args.out)[0] + "_info.json", "w") as f:
        json.dump(info, f, indent=1)


def cmd_check(args):
    """Compare the RDA July means with the CDS monthly-mean file used in Section 5.3."""
    import xarray as xr
    cds = xr.open_dataset(args.cds)
    v = cds["skt"]
    tname = "valid_time" if "valid_time" in v.dims else "time"
    clat = cds["latitude"].values
    clon = cds["longitude"].values
    lon, lat, lsm = load_lsm()
    lon_w = np.where(lon > 180, lon - 360, lon)
    ii = np.array([int(np.argmin(np.abs(lat - a))) for a in clat])
    jj = np.array([int(np.argmin(np.abs(lon_w - (o if o <= 180 else o - 360)))) for o in clon])
    years, F = july_fields(np.arange(ii.min(), ii.max() + 1), np.arange(jj.min(), jj.max() + 1))
    F = F[:, ii - ii.min()][:, :, jj - jj.min()]
    tv = cds[tname].values
    cy = tv.astype("datetime64[Y]").astype(int) + 1970
    diffs = []
    for k, y in enumerate(years):
        m = np.where(cy == y)[0]
        if len(m):
            d = np.abs(v.isel({tname: int(m[0])}).values - F[k])
            diffs.append((int(y), float(np.nanmax(d))))
    print("max |RDA - CDS| per year (K):")
    print(diffs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("explore")
    d = sub.add_parser("data")
    d.add_argument("--proj", type=float, nargs=2, default=None, metavar=("LAM0", "PHI0"))
    d.add_argument("--rect", type=float, nargs=4, required=True)
    d.add_argument("--inset", type=float, default=0.02)
    d.add_argument("--outdir", required=True)
    m = sub.add_parser("mesh")
    m.add_argument("--proj", type=float, nargs=2, default=None, metavar=("LAM0", "PHI0"))
    m.add_argument("--rect", type=float, nargs=4, required=True)
    m.add_argument("--pad", type=float, default=3.0)
    m.add_argument("--h", type=float, default=0.22)
    m.add_argument("--h_ext", type=float, default=0.8)
    m.add_argument("--optimize", type=int, default=1)
    m.add_argument("--highland", type=float, default=0.0, help="elevation threshold (m) of the highland region; 0 = off")
    m.add_argument("--scheme", default="", help="'b7': the seven-region scheme of domain B")
    m.add_argument("--cold_sst", type=float, default=0.0, help="July-mean SST threshold (C) of the cold-water region; 0 = off")
    m.add_argument("--clim_file", default=os.path.join(DATA, "era5_large/smoothness_map.npz"))
    m.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--cds", required=True)
    args = p.parse_args()
    if getattr(args, "proj", None):
        set_proj(*args.proj)
    dict(explore=cmd_explore, data=cmd_data, mesh=cmd_mesh, check=cmd_check)[args.cmd](args)


if __name__ == "__main__":
    main()
