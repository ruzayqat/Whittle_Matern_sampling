#!/usr/bin/env python3
"""
Generate a 2D mesh of eastern Massachusetts (including Cape Cod) using
real state boundary data from PublicaMundi / US Census GeoJSON.

The western border is a straight cut at lon = -71.5°.

Regions (4-region land/water scheme):
  1 = Interior land  (MA land + NH/RI land, merged → one id/color)
  2 = Interior water (Atlantic, Mass Bay, Cape Cod Bay, Buzzards Bay)
  3 = Exterior land
  4 = Exterior water

Fractional-order mapping (set in the solver .prm by user_index):
  land  (ids 1, 3) → s_land
  water (ids 2, 4) → s_water
"""

import gmsh
import numpy as np
import sys

# ── Eastern MA boundary (lon, lat) ────────────────────────────────────────
# Clipped from the full MA GeoJSON polygon at longitude -71.5°.
# Goes clockwise: NW cut corner → north border east → coast south around
# Cape Cod → RI border → SW cut corner → straight north along cut line.
MA_EAST = [
    # -- North crossing on the cut line --
    [-71.50, 42.702071],
    # -- Northern border going east --
    [-71.295430, 42.696281],
    [-71.185891, 42.789389],
    # -- Coast: Newburyport → Boston → South Shore --
    [-70.917521, 42.887974],
    [-70.818936, 42.871543],
    [-70.780598, 42.696281],
    [-70.824413, 42.553880],
    [-70.983245, 42.422434],
    [-70.988722, 42.269079],
    [-70.769644, 42.247172],
    [-70.638197, 42.088340],
    [-70.660105, 41.962371],
    [-70.550566, 41.929509],
    # -- Cape Cod canal area (north side) --
    [-70.539613, 41.814493],
    # -- Cape Cod elbow & Provincetown --
    [-70.260289, 41.715908],
    [-69.937149, 41.809016],   # Provincetown tip
    # -- Outer Cape going south --
    [-70.008349, 41.672093],
    # -- South Cape → Buzzards Bay --
    [-70.484843, 41.551600],
    [-70.660105, 41.546123],
    [-70.764167, 41.639231],
    [-70.928475, 41.611847],
    [-70.933952, 41.540646],
    # -- RI border --
    [-71.120168, 41.496831],
    [-71.196845, 41.677570],
    [-71.224230, 41.710431],
    [-71.328292, 41.781632],
    [-71.383061, 42.017140],
    # -- South crossing on the cut line --
    [-71.50, 42.017140],
    # (cut line back north → closes at first point)
]

# ── Land polygons for water/land classification ──────────────────────────
# Anything outside MA and NOT inside one of these → water.
_LAND_WEST = [
    # Everything west of the cut line
    (-75.0, 39.0), (-71.40, 39.0), (-71.40, 47.0), (-75.0, 47.0),
]
_LAND_NH = [
    # NH land: north of MA border, between cut line and coast
    (-71.40, 42.80), (-70.75, 42.80), (-70.75, 44.50), (-71.40, 44.50),
]
_LAND_RI = [
    # RI land: south-southwest of MA, between Narragansett Bay coast & cut
    (-71.90, 41.10), (-71.12, 41.10), (-71.12, 41.70), (-71.90, 41.70),
]
_LAND_AREAS = [_LAND_WEST, _LAND_NH, _LAND_RI]


def _point_in_polygon(x, y, polygon):
    """Ray-casting point-in-polygon test."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _is_water(lon, lat):
    """Return True if (lon, lat) is NOT inside any known land polygon → water."""
    for poly in _LAND_AREAS:
        if _point_in_polygon(lon, lat, poly):
            return False
    return True


def generate_ma_mesh(
    mesh_size_interior=0.065,
    mesh_size_exterior=0.16,
    mesh_size_lakes=0.02,
    ocean_buffer=0.25,
    exterior_pad=0.40,
    output_file="ma_domain.msh",
):
    """Generate 2D mesh of eastern MA with water/land/exterior regions."""

    coords = MA_EAST[:]
    if coords[0] == coords[-1]:
        coords = coords[:-1]

    n_pts = len(coords)
    print(f"MA boundary: {n_pts} points")

    # ── Bounding boxes ───────────────────────────────────────────────────
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    lon_min, lon_max = min(lons), max(lons)
    lat_min, lat_max = min(lats), max(lats)

    int_x0 = lon_min - ocean_buffer
    int_x1 = lon_max + ocean_buffer
    int_y0 = lat_min - ocean_buffer
    int_y1 = lat_max + ocean_buffer

    ext_x0 = int_x0 - exterior_pad
    ext_x1 = int_x1 + exterior_pad
    ext_y0 = int_y0 - exterior_pad
    ext_y1 = int_y1 + exterior_pad

    print(f"MA bbox:      lon=[{lon_min:.2f}, {lon_max:.2f}], "
          f"lat=[{lat_min:.2f}, {lat_max:.2f}]")
    print(f"Interior box: [{int_x0:.2f}, {int_x1:.2f}] x "
          f"[{int_y0:.2f}, {int_y1:.2f}]")
    print(f"Exterior box: [{ext_x0:.2f}, {ext_x1:.2f}] x "
          f"[{ext_y0:.2f}, {ext_y1:.2f}]")

    # ── Build Gmsh geometry ──────────────────────────────────────────────
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 3)
    gmsh.model.add("ma_domain")

    # -- MA boundary --
    ma_pts = []
    for lon, lat in coords:
        tag = gmsh.model.geo.addPoint(lon, lat, 0.0, mesh_size_interior)
        ma_pts.append(tag)

    ma_lines = []
    for i in range(n_pts):
        j = (i + 1) % n_pts
        tag = gmsh.model.geo.addLine(ma_pts[i], ma_pts[j])
        ma_lines.append(tag)

    ma_loop = gmsh.model.geo.addCurveLoop(ma_lines)

    # -- Interior rectangle --
    p_int = [
        gmsh.model.geo.addPoint(int_x0, int_y0, 0.0, mesh_size_interior),
        gmsh.model.geo.addPoint(int_x1, int_y0, 0.0, mesh_size_interior),
        gmsh.model.geo.addPoint(int_x1, int_y1, 0.0, mesh_size_interior),
        gmsh.model.geo.addPoint(int_x0, int_y1, 0.0, mesh_size_interior),
    ]
    int_lines = [
        gmsh.model.geo.addLine(p_int[0], p_int[1]),
        gmsh.model.geo.addLine(p_int[1], p_int[2]),
        gmsh.model.geo.addLine(p_int[2], p_int[3]),
        gmsh.model.geo.addLine(p_int[3], p_int[0]),
    ]
    int_loop = gmsh.model.geo.addCurveLoop(int_lines)

    # -- Exterior rectangle --
    p_ext = [
        gmsh.model.geo.addPoint(ext_x0, ext_y0, 0.0, mesh_size_exterior),
        gmsh.model.geo.addPoint(ext_x1, ext_y0, 0.0, mesh_size_exterior),
        gmsh.model.geo.addPoint(ext_x1, ext_y1, 0.0, mesh_size_exterior),
        gmsh.model.geo.addPoint(ext_x0, ext_y1, 0.0, mesh_size_exterior),
    ]
    ext_lines = [
        gmsh.model.geo.addLine(p_ext[0], p_ext[1]),
        gmsh.model.geo.addLine(p_ext[1], p_ext[2]),
        gmsh.model.geo.addLine(p_ext[2], p_ext[3]),
        gmsh.model.geo.addLine(p_ext[3], p_ext[0]),
    ]
    ext_loop = gmsh.model.geo.addCurveLoop(ext_lines)

    # ── Surfaces ─────────────────────────────────────────────────────────
    ma_land_surf = gmsh.model.geo.addPlaneSurface([ma_loop])
    ocean_surf = gmsh.model.geo.addPlaneSurface([int_loop, ma_loop])
    exterior_surf = gmsh.model.geo.addPlaneSurface([ext_loop, int_loop])

    gmsh.model.geo.synchronize()

    # ── Physical groups ──────────────────────────────────────────────────
    gmsh.model.addPhysicalGroup(2, [ma_land_surf], tag=1, name="ma_land")
    gmsh.model.addPhysicalGroup(2, [ocean_surf], tag=2, name="interior")
    gmsh.model.addPhysicalGroup(2, [exterior_surf], tag=3, name="exterior")
    # Only mark the exterior rectangle edges as physical (true domain boundary).
    # Internal curves (MA boundary, interior rect) are NOT physical groups,
    # so they won't appear as 1D elements in the .msh file and won't
    # confuse deal.II's read_msh() (which rejects boundary ids on internal faces).
    gmsh.model.addPhysicalGroup(1, ext_lines, tag=12, name="exterior_rect")

    # ── Mesh refinement around small lakes on the left side ────────────
    # Three clusters of interior water features that need finer resolution.
    lake_boxes = [
        # SW lakes (MA/RI border area)
        {"xmin": -71.42, "xmax": -71.24, "ymin": 41.70, "ymax": 42.02},
        # NW lakes (north of MA border, near NH)
        {"xmin": -71.42, "xmax": -71.18, "ymin": 42.70, "ymax": 42.82},
        # S lakes (Narragansett Bay area)
        {"xmin": -71.14, "xmax": -70.98, "ymin": 41.24, "ymax": 41.52},
    ]
    field_ids = []
    for i, box in enumerate(lake_boxes):
        fid = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(fid, "VIn", mesh_size_lakes)
        gmsh.model.mesh.field.setNumber(fid, "VOut", mesh_size_interior)
        gmsh.model.mesh.field.setNumber(fid, "XMin", box["xmin"])
        gmsh.model.mesh.field.setNumber(fid, "XMax", box["xmax"])
        gmsh.model.mesh.field.setNumber(fid, "YMin", box["ymin"])
        gmsh.model.mesh.field.setNumber(fid, "YMax", box["ymax"])
        gmsh.model.mesh.field.setNumber(fid, "ZMin", -1.0)
        gmsh.model.mesh.field.setNumber(fid, "ZMax", 1.0)
        gmsh.model.mesh.field.setNumber(fid, "Thickness", 0.03)
        field_ids.append(fid)

    min_field = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", field_ids)
    gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

    # ── Generate mesh ────────────────────────────────────────────────────
    print("Generating 2D mesh...")
    gmsh.model.mesh.generate(2)

    node_tags, _, _ = gmsh.model.mesh.getNodes()
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=2)
    n_elems = sum(len(t) for t in elem_tags)
    print(f"Mesh: {len(node_tags)} nodes, {n_elems} triangles")

    # ── Write output ─────────────────────────────────────────────────────
    gmsh.write(output_file)
    print(f"Written to {output_file}")

    vtk_file = output_file.rsplit(".", 1)[0] + ".vtk"
    _write_vtk_with_regions(gmsh, vtk_file,
                            ma_land_surf, ocean_surf, exterior_surf)
    print(f"Written to {vtk_file}")

    gmsh.finalize()


def _write_vtk_with_regions(gmsh, vtk_file, ma_surf, ocean_surf, ext_surf):
    """
    Write VTK with 4 region IDs (land/water, interior/exterior):
      1 = interior land (MA land + NH/RI land, merged),
      2 = interior water,
      3 = exterior land,
      4 = exterior water
    """
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    n_nodes = len(node_tags)
    coords = node_coords.reshape(-1, 3)

    triangles = []
    regions = []

    def _collect(surf_tag, region_id, classify=False,
                 water_id=2, land_id=3):
        et_list, _, en_list = gmsh.model.mesh.getElements(dim=2, tag=surf_tag)
        for et, enodes in zip(et_list, en_list):
            for i in range(0, len(enodes), 3):
                tri = [tag_to_idx[int(enodes[i + k])] for k in range(3)]
                triangles.append(tri)
                if classify:
                    cx = (coords[tri[0]][0] + coords[tri[1]][0] +
                          coords[tri[2]][0]) / 3.0
                    cy = (coords[tri[0]][1] + coords[tri[1]][1] +
                          coords[tri[2]][1]) / 3.0
                    regions.append(water_id if _is_water(cx, cy) else land_id)
                else:
                    regions.append(region_id)

    _collect(ma_surf, 1)
    _collect(ocean_surf, 0, classify=True, water_id=2, land_id=1)
    _collect(ext_surf,  0, classify=True, water_id=4, land_id=3)

    n_tri = len(triangles)
    print(f"VTK: {n_nodes} nodes, {n_tri} triangles")
    print(f"     interior land={regions.count(1)}, "
          f"interior water={regions.count(2)}, "
          f"exterior land={regions.count(3)}, "
          f"exterior water={regions.count(4)}")

    region_rgb = {
        1: (34, 139, 34),       # forest green  – interior land (MA + NH/RI)
        2: (135, 186, 230),     # light blue    – interior water
        3: (150, 115, 75),      # dark brown    – exterior land
        4: (55, 95, 140),       # dark blue     – exterior water
    }

    with open(vtk_file, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Eastern MA mesh - land / water / other-land / exterior\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {n_nodes} double\n")
        for c in coords:
            f.write(f"{c[0]} {c[1]} {c[2]}\n")
        f.write(f"\nCELLS {n_tri} {n_tri * 4}\n")
        for tri in triangles:
            f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")
        f.write(f"\nCELL_TYPES {n_tri}\n")
        for _ in range(n_tri):
            f.write("5\n")
        f.write(f"\nCELL_DATA {n_tri}\n")
        # deal.II's GridIn::read_vtk only reads a cell scalar named
        # "MaterialID"; the region ids (1-4) are stored there.
        f.write("SCALARS MaterialID int 1\n")
        f.write("LOOKUP_TABLE default\n")
        for r in regions:
            f.write(f"{r}\n")
        f.write("\nCOLOR_SCALARS RGB 3\n")
        for r in regions:
            rgb = region_rgb[r]
            f.write(f"{rgb[0]/255:.4f} {rgb[1]/255:.4f} {rgb[2]/255:.4f}\n")


if __name__ == "__main__":
    # usage: generate_ma_mesh.py [output.msh] [size_factor]
    # size_factor scales all mesh sizes; 0.675 gives ma_domain_fine (about twice the DoF of ma_domain).
    out = sys.argv[1] if len(sys.argv) > 1 else "ma_domain.msh"
    fac = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    generate_ma_mesh(mesh_size_interior=0.065 * fac, mesh_size_exterior=0.16 * fac,
                     mesh_size_lakes=0.02 * fac, output_file=out)
