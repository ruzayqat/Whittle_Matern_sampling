#!/usr/bin/env python3
"""
Generate a mesh of NY state + surrounding ocean inside a rectangular domain.

Two physical surfaces:
  1 = interior (NY state + ocean buffer)
  2 = exterior (rectangular frame around interior)

The interior boundary is a simplified NY state polygon with an ocean buffer,
and the exterior is a rectangle slightly larger.
"""

import gmsh
import numpy as np
import sys

# ── NY State boundary (lon, lat) from public GeoJSON (simplified) ──────────
# Original data from PublicaMundi / US Census
NY_RAW = [
    [-73.343806, 45.013027], [-73.332852, 44.804903], [-73.387622, 44.618687],
    [-73.294514, 44.437948], [-73.321898, 44.246255], [-73.436914, 44.043608],
    [-73.349283, 43.769761], [-73.404052, 43.687607], [-73.245221, 43.523299],
    [-73.278083, 42.833204], [-73.267129, 42.745573], [-73.508114, 42.08834],
    [-73.486206, 42.050002], [-73.55193,  41.294184], [-73.48073,  41.21203],
    [-73.727192, 41.102491], [-73.655992, 40.987475], [-73.22879,  40.905321],
    [-73.141159, 40.965568], [-72.774204, 40.965568], [-72.587988, 40.998429],
    [-72.28128,  41.157261], [-72.259372, 41.042245], [-72.100541, 40.992952],
    [-72.467496, 40.845075], [-73.239744, 40.625997], [-73.562884, 40.582182],
    [-73.776484, 40.593136], [-73.935316, 40.543843], [-74.022947, 40.708151],
    [-73.902454, 40.998429], [-74.236547, 41.14083],  [-74.69661,  41.359907],
    [-74.740426, 41.431108], [-74.89378,  41.436584], [-75.074519, 41.60637],
    [-75.052611, 41.754247], [-75.173104, 41.869263], [-75.249781, 41.863786],
    [-75.35932,  42.000709], [-79.76278,  42.000709], [-79.76278,  42.252649],
    [-79.76278,  42.269079], [-79.149363, 42.55388],  [-79.050778, 42.690804],
    [-78.853608, 42.783912], [-78.930285, 42.953697], [-79.012439, 42.986559],
    [-79.072686, 43.260406], [-78.486653, 43.375421], [-77.966344, 43.369944],
    [-77.75822,  43.34256],  [-77.533665, 43.233021], [-77.391265, 43.276836],
    [-76.958587, 43.271359], [-76.695693, 43.34256],  [-76.41637,  43.523299],
    [-76.235631, 43.528776], [-76.230154, 43.802623], [-76.137046, 43.961454],
    [-76.3616,   44.070993], [-76.312308, 44.196962], [-75.912491, 44.366748],
    [-75.764614, 44.514625], [-75.282643, 44.848718], [-74.828057, 45.018503],
    [-74.148916, 44.991119], [-73.343806, 45.013027],
]

# ── Water body polygons (simplified boundaries) ──────────────────────────
# Used to classify triangles outside NY as water vs neighbouring-state land.

LAKE_ONTARIO = [
    (-82.00, 43.05), (-82.00, 44.35), (-75.70, 44.35), (-75.70, 43.55),
    (-76.10, 43.30), (-76.70, 43.10), (-77.50, 43.00), (-78.50, 43.05),
    (-79.20, 43.05),
]

LAKE_ERIE = [
    (-82.00, 41.35), (-82.00, 42.95), (-79.10, 42.95), (-78.80, 42.55),
    (-79.10, 42.05), (-79.80, 41.35),
]

ATLANTIC_OCEAN = [
    (-74.05, 40.50), (-74.05, 38.50), (-70.00, 38.50), (-70.00, 41.40),
    (-71.90, 41.25), (-72.10, 41.00), (-72.50, 40.85), (-73.30, 40.62),
    (-73.60, 40.55), (-73.95, 40.50),
]

LONG_ISLAND_SOUND = [
    (-73.75, 40.90), (-73.75, 41.22), (-73.20, 41.25), (-72.60, 41.25),
    (-72.00, 41.15), (-72.00, 40.98), (-72.50, 40.90), (-73.20, 40.88),
]

LAKE_CHAMPLAIN = [
    (-73.45, 43.55), (-73.45, 47.00), (-73.20, 47.00), (-73.20, 43.55),
]

WATER_BODIES = [LAKE_ONTARIO, LAKE_ERIE, ATLANTIC_OCEAN,
                LONG_ISLAND_SOUND, LAKE_CHAMPLAIN]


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
    """Return True if (lon, lat) falls inside any known water body polygon."""
    for poly in WATER_BODIES:
        if _point_in_polygon(lon, lat, poly):
            return True
    return False


def douglas_peucker(coords, epsilon):
    """Simplify a polygon using the Ramer-Douglas-Peucker algorithm."""
    if len(coords) <= 2:
        return coords

    # Find the point with the maximum distance from the line (first, last)
    start = np.array(coords[0])
    end = np.array(coords[-1])
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)

    if line_len < 1e-15:
        dists = [np.linalg.norm(np.array(c) - start) for c in coords]
    else:
        line_unit = line_vec / line_len
        dists = []
        for c in coords:
            v = np.array(c) - start
            proj = np.dot(v, line_unit)
            perp = v - proj * line_unit
            dists.append(np.linalg.norm(perp))

    max_idx = int(np.argmax(dists))
    max_dist = dists[max_idx]

    if max_dist > epsilon:
        left = douglas_peucker(coords[: max_idx + 1], epsilon)
        right = douglas_peucker(coords[max_idx:], epsilon)
        return left[:-1] + right
    else:
        return [coords[0], coords[-1]]


def generate_ny_mesh(
    mesh_size_interior=0.15,
    mesh_size_exterior=0.4,
    simplify_eps=0.02,
    ocean_buffer=0.5,      # degrees of ocean around NY
    exterior_pad=1.0,       # degrees of exterior rectangle beyond interior
    output_file="ny_domain.msh",
):
    """
    Generate a 2D mesh with:
      - Interior: NY state + ocean buffer  (Physical Surface 1)
      - Exterior: rectangular frame        (Physical Surface 2)
    """

    # ── 1. Simplify NY boundary ──────────────────────────────────────────
    # Remove duplicate closing point if present
    coords = NY_RAW[:]
    if coords[0] == coords[-1]:
        coords = coords[:-1]

    coords_simplified = douglas_peucker(coords, simplify_eps)
    # Remove closing duplicate from DP result
    if coords_simplified[0] == coords_simplified[-1]:
        coords_simplified = coords_simplified[:-1]

    n_pts = len(coords_simplified)
    print(f"NY boundary: {len(NY_RAW)} pts -> {n_pts} pts (eps={simplify_eps})")

    # ── 2. Compute bounding boxes ────────────────────────────────────────
    lons = [c[0] for c in coords_simplified]
    lats = [c[1] for c in coords_simplified]
    ny_lon_min, ny_lon_max = min(lons), max(lons)
    ny_lat_min, ny_lat_max = min(lats), max(lats)

    # Interior bounding box (NY + ocean buffer)
    int_x0 = ny_lon_min - ocean_buffer
    int_x1 = ny_lon_max + ocean_buffer
    int_y0 = ny_lat_min - ocean_buffer
    int_y1 = ny_lat_max + ocean_buffer

    # Exterior bounding box
    ext_x0 = int_x0 - exterior_pad
    ext_x1 = int_x1 + exterior_pad
    ext_y0 = int_y0 - exterior_pad
    ext_y1 = int_y1 + exterior_pad

    print(f"NY bbox:      lon=[{ny_lon_min:.2f}, {ny_lon_max:.2f}], "
          f"lat=[{ny_lat_min:.2f}, {ny_lat_max:.2f}]")
    print(f"Interior box: [{int_x0:.2f}, {int_x1:.2f}] x [{int_y0:.2f}, {int_y1:.2f}]")
    print(f"Exterior box: [{ext_x0:.2f}, {ext_x1:.2f}] x [{ext_y0:.2f}, {ext_y1:.2f}]")

    # ── 3. Build Gmsh geometry ───────────────────────────────────────────
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 3)
    gmsh.model.add("ny_domain")

    # -- NY state boundary points and curve loop --
    ny_point_tags = []
    for i, (lon, lat) in enumerate(coords_simplified):
        tag = gmsh.model.geo.addPoint(lon, lat, 0.0, mesh_size_interior)
        ny_point_tags.append(tag)

    ny_line_tags = []
    for i in range(n_pts):
        j = (i + 1) % n_pts
        tag = gmsh.model.geo.addLine(ny_point_tags[i], ny_point_tags[j])
        ny_line_tags.append(tag)

    ny_loop = gmsh.model.geo.addCurveLoop(ny_line_tags)

    # -- Interior rectangle (NY + ocean buffer) --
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

    # ── 4. Define surfaces ──────────────────────────────────────────────
    # NY land: inside the NY boundary curve loop
    ny_land_surf = gmsh.model.geo.addPlaneSurface([ny_loop])

    # Ocean: interior rectangle minus the NY land (hole = ny_loop)
    ocean_surf = gmsh.model.geo.addPlaneSurface([int_loop, ny_loop])

    # Exterior: rectangular frame between ext_loop and int_loop
    exterior_surf = gmsh.model.geo.addPlaneSurface([ext_loop, int_loop])

    # Synchronize
    gmsh.model.geo.synchronize()

    # ── 5. Physical groups ──────────────────────────────────────────
    gmsh.model.addPhysicalGroup(2, [ny_land_surf], tag=1, name="land")
    gmsh.model.addPhysicalGroup(2, [ocean_surf], tag=2, name="ocean")
    gmsh.model.addPhysicalGroup(2, [exterior_surf], tag=3, name="exterior")

    # Physical curves for boundary conditions
    gmsh.model.addPhysicalGroup(1, ny_line_tags, tag=10, name="ny_coastline")
    gmsh.model.addPhysicalGroup(1, int_lines, tag=11, name="interior_boundary")
    gmsh.model.addPhysicalGroup(1, ext_lines, tag=12, name="exterior_boundary")

    # ── 6. Generate mesh ────────────────────────────────────────────
    print("Generating 2D mesh...")
    gmsh.model.mesh.generate(2)

    # Get mesh statistics
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=2)
    n_elems = sum(len(t) for t in elem_tags)
    print(f"Mesh: {len(node_tags)} nodes, {n_elems} triangles")

    # ── 7. Write output ─────────────────────────────────────────────
    gmsh.write(output_file)
    print(f"Written to {output_file}")

    # Write a clean VTK with only triangles and a "Region" field
    vtk_file = output_file.rsplit(".", 1)[0] + ".vtk"
    _write_vtk_with_regions(gmsh, vtk_file,
                            ny_land_surf, ocean_surf, exterior_surf)
    print(f"Written to {vtk_file}")

    gmsh.finalize()


def _write_vtk_with_regions(gmsh, vtk_file, ny_surf, ocean_surf, ext_surf):
    """
    Write a VTK file with 2D triangles tagged by region:
      1 = NY state (land)
      2 = Interior water (Lake Ontario, Erie, Atlantic, LI Sound, Champlain)
      3 = Interior other land (neighbouring states / Canada)
      4 = Exterior water (darker)
      5 = Exterior other land (darker)
    Triangles on *ocean_surf* and *ext_surf* are classified per-centroid
    using _is_water().
    """
    # Collect all nodes
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    n_nodes = len(node_tags)
    coords = node_coords.reshape(-1, 3)

    triangles = []  # (n1, n2, n3)
    regions = []    # region ID per triangle

    def _collect(surf_tag, region_id, classify=False,
                 water_id=2, land_id=3):
        et_list, _, en_list = gmsh.model.mesh.getElements(dim=2, tag=surf_tag)
        for et, enodes in zip(et_list, en_list):
            for i in range(0, len(enodes), 3):
                tri = [tag_to_idx[int(enodes[i + k])] for k in range(3)]
                triangles.append(tri)
                if classify:
                    cx = (coords[tri[0]][0] + coords[tri[1]][0] + coords[tri[2]][0]) / 3.0
                    cy = (coords[tri[0]][1] + coords[tri[1]][1] + coords[tri[2]][1]) / 3.0
                    regions.append(water_id if _is_water(cx, cy) else land_id)
                else:
                    regions.append(region_id)

    _collect(ny_surf, 1)             # NY land
    _collect(ocean_surf, 0, classify=True, water_id=2, land_id=3)  # interior
    _collect(ext_surf,  0, classify=True, water_id=4, land_id=5)   # exterior

    n_tri = len(triangles)
    print(f"VTK: {n_nodes} nodes, {n_tri} triangles")
    print(f"     NY land={regions.count(1)}, "
          f"int water={regions.count(2)}, int land={regions.count(3)}, "
          f"ext water={regions.count(4)}, ext land={regions.count(5)}")

    # RGB colors per region (0-255)
    #   1 = NY land:       green
    #   2 = interior water: light blue
    #   3 = interior land:  light brown / tan
    #   4 = exterior water: dark blue   (darker version of 2)
    #   5 = exterior land:  dark brown  (darker version of 3)
    region_rgb = {
        1: (34, 139, 34),       # forest green
        2: (135, 186, 230),     # light steel blue
        3: (222, 184, 135),     # burlywood / tan
        4: (55, 95, 140),       # dark steel blue
        5: (150, 115, 75),      # dark tan / brown
    }

    with open(vtk_file, "w") as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("NY domain mesh – land / water / other-land / exterior\n")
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
            f.write("5\n")  # VTK_TRIANGLE
        f.write(f"\nCELL_DATA {n_tri}\n")
        # Integer region ID
        f.write("SCALARS Region int 1\n")
        f.write("LOOKUP_TABLE default\n")
        for r in regions:
            f.write(f"{r}\n")
        # Explicit RGB colours so ParaView shows correct shading
        f.write("\nCOLOR_SCALARS RGB 3\n")
        for r in regions:
            rgb = region_rgb[r]
            f.write(f"{rgb[0]/255:.4f} {rgb[1]/255:.4f} {rgb[2]/255:.4f}\n")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "ny_domain.msh"
    generate_ny_mesh(output_file=out)
