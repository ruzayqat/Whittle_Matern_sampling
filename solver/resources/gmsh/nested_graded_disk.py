#!/usr/bin/env python3
"""
Nested, varsigma-graded triangulations of the two-circle geometry, one Gmsh .msh file per level.

Geometry (as in generate_gmsh_graded_disk_in_square, dealii_utilities.cc): the square
G = [-R, R]^2 with R = R2 + 1, fragmented by the circle r = R2 (boundary of D), the circle
r = R2/2 and the line x = 0. Level 0 is a Gmsh mesh with uniform size h_init that resolves these
curves. Level l is obtained from level l-1 by longest-edge bisection (Rivara, with conforming
closure) until every triangle satisfies
    h_T <= c * target_l(T),
    target_l(T) = h_bound_l + (h_l - h_bound_l) * min(1, d_T / R2)^(1 - 1/varsigma),
    h_l = h_base * 2^(-l/2),   h_bound_l = h_l^varsigma * (2 R2)^(1 - varsigma),
which is the grading law of the Gmsh generator. Here h_T = sqrt(4|T|/sqrt(3)), so every bisection
divides h_T by exactly sqrt(2), and d_T is the distance of the vertices of T to the circle r = R2.
New nodes on the two circles are placed on the circle. Each level refines the previous one, so the
self-convergence errors carry no mesh-to-mesh scatter and the coarse-to-fine interpolation is exact
except on the cells touching the circles.

Usage: nested_graded_disk.py OUT_DIR [--varsigma 2.4] [--levels 2 6] [--c 1.0] [--h-init 0.25]
Writes OUT_DIR/level_<l>.msh (MSH 2.2, triangles only) and prints per-level statistics.
"""
import argparse
import math
import os
import sys

import numpy as np
import gmsh

sys.setrecursionlimit(100000)


def initial_mesh(R2, h_init):
    R = R2 + 1.0
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("nested_graded_disk_level0")
    occ = gmsh.model.occ
    sq = occ.addRectangle(-R, -R, 0.0, 2.0 * R, 2.0 * R)
    d1 = occ.addDisk(0.0, 0.0, 0.0, R2, R2)
    d2 = occ.addDisk(0.0, 0.0, 0.0, 0.5 * R2, 0.5 * R2)
    ln = occ.addLine(occ.addPoint(0.0, -R, 0.0), occ.addPoint(0.0, R, 0.0))
    occ.fragment([(2, sq)], [(2, d1), (2, d2), (1, ln)])
    occ.synchronize()
    for name, val in [("Mesh.MeshSizeMin", h_init), ("Mesh.MeshSizeMax", h_init),
                      ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.MeshSizeExtendFromBoundary", 1),
                      ("Mesh.Algorithm", 6), ("Mesh.Optimize", 1)]:
        gmsh.option.setNumber(name, val)
    gmsh.model.mesh.generate(2)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    index = {int(t): i for i, t in enumerate(tags)}
    pts = [[float(coords[3 * i]), float(coords[3 * i + 1])] for i in range(len(tags))]
    tris = []
    etypes, _, enodes = gmsh.model.mesh.getElements(2)
    for et, nodes in zip(etypes, enodes):
        assert et == 2, "only 3-node triangles expected"
        for k in range(0, len(nodes), 3):
            tris.append([index[int(nodes[k])], index[int(nodes[k + 1])], index[int(nodes[k + 2])]])
    # edges on the two circles: their midpoints are projected back onto the circle
    curve = {}
    for dim, tag in gmsh.model.getEntities(1):
        etypes, _, enodes = gmsh.model.mesh.getElements(dim, tag)
        segs = [(index[int(n[k])], index[int(n[k + 1])]) for et, n in zip(etypes, enodes)
                for k in range(0, len(n), 2)]
        r = np.array([math.hypot(*pts[i]) for s in segs for i in s])
        for radius in (R2, 0.5 * R2):
            if np.max(np.abs(r - radius)) < 1e-9:
                for a, b in segs:
                    curve[(min(a, b), max(a, b))] = radius
    gmsh.finalize()
    return pts, tris, curve


class Mesh:
    def __init__(self, pts, tris, curve):
        self.pts = pts
        self.tri = {}
        self.edge2tri = {}
        self.curve = dict(curve)
        self.next_id = 0
        for t in tris:
            self._add(self._ccw(t))

    def _ccw(self, t):
        (x0, y0), (x1, y1), (x2, y2) = (self.pts[i] for i in t)
        return t if (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0) > 0 else [t[0], t[2], t[1]]

    def _add(self, t):
        tid = self.next_id
        self.next_id += 1
        self.tri[tid] = t
        for k in range(3):
            e = self._key(t[k], t[(k + 1) % 3])
            self.edge2tri.setdefault(e, set()).add(tid)
        return tid

    def _remove(self, tid):
        t = self.tri.pop(tid)
        for k in range(3):
            e = self._key(t[k], t[(k + 1) % 3])
            s = self.edge2tri[e]
            s.discard(tid)
            if not s:
                del self.edge2tri[e]

    @staticmethod
    def _key(a, b):
        return (a, b) if a < b else (b, a)

    def _len2(self, e):
        (xa, ya), (xb, yb) = self.pts[e[0]], self.pts[e[1]]
        return (xa - xb) ** 2 + (ya - yb) ** 2

    def longest_edge(self, tid):
        t = self.tri[tid]
        # strict total order on edges (length, then node indices) keeps every LEPP acyclic
        return max((self._key(t[k], t[(k + 1) % 3]) for k in range(3)), key=lambda e: (self._len2(e), e))

    def bisect_edge(self, e):
        (xa, ya), (xb, yb) = self.pts[e[0]], self.pts[e[1]]
        mx, my = 0.5 * (xa + xb), 0.5 * (ya + yb)
        radius = self.curve.pop(e, None)
        if radius is not None:
            s = radius / math.hypot(mx, my)
            mx, my = s * mx, s * my
        m = len(self.pts)
        self.pts.append([mx, my])
        for tid in list(self.edge2tri[e]):
            t = self.tri[tid]
            k = next(k for k in range(3) if self._key(t[k], t[(k + 1) % 3]) == e)
            p, q, r = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            self._remove(tid)
            self._add([p, m, r])
            self._add([m, q, r])
        if radius is not None:
            self.curve[self._key(e[0], m)] = radius
            self.curve[self._key(m, e[1])] = radius

    def refine(self, tid):
        # Rivara: bisect the longest edge once it is also the longest edge of the neighbour
        while tid in self.tri:
            e = self.longest_edge(tid)
            nb = [n for n in self.edge2tri[e] if n != tid]
            if not nb or self.longest_edge(nb[0]) == e:
                self.bisect_edge(e)
                return
            self.refine(nb[0])

    def arrays(self):
        ids = np.fromiter(self.tri.keys(), dtype=np.int64)
        T = np.array([self.tri[i] for i in ids], dtype=np.int64)
        P = np.array(self.pts)
        return ids, P, T


def stats(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    area = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    angles = []
    for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
        e1, e2 = v - u, w - u
        cosv = np.sum(e1 * e2, 1) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1))
        angles.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
    angles = np.array(angles)
    return area, angles.min(), angles.max()


def write_msh(path, P, T):
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n" % len(P))
        for i, (x, y) in enumerate(P):
            f.write("%d %.17g %.17g 0\n" % (i + 1, x, y))
        f.write("$EndNodes\n$Elements\n%d\n" % len(T))
        for i, (p, q, r) in enumerate(T):
            f.write("%d 2 2 1 1 %d %d %d\n" % (i + 1, p + 1, q + 1, r + 1))
        f.write("$EndElements\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--domain-size", type=float, default=1.0, help="R2, radius of D")
    ap.add_argument("--varsigma", type=float, default=2.4)
    ap.add_argument("--levels", type=int, nargs=2, default=[2, 6])
    ap.add_argument("--c", type=float, default=1.0, help="refine while h_T > c * target")
    ap.add_argument("--h-init", type=float, default=0.25)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    R2, sig = args.domain_size, args.varsigma
    R = R2 + 1.0
    h_base = 2.0 * R / 8.0
    expo = 1.0 - 1.0 / sig
    os.makedirs(args.out_dir, exist_ok=True)
    mesh = Mesh(*initial_mesh(R2, args.h_init))
    _, P, T = mesh.arrays()
    area, amin, amax = stats(P, T)
    print(f"level 0 (gmsh, h_init={args.h_init}): {len(T)} cells, {len(P)} vertices, "
          f"angles [{amin:.1f}, {amax:.1f}]")
    for lev in range(args.levels[0], args.levels[1] + 1):
        h = h_base * 2.0 ** (-lev / 2.0)
        hb = h ** sig * (2.0 * R2) ** (1.0 - sig)
        sweeps = 0
        while True:
            ids, P, T = mesh.arrays()
            area, _, _ = stats(P, T)
            hT = np.sqrt(4.0 * area / math.sqrt(3.0))
            d = np.min(np.abs(np.hypot(P[T, 0], P[T, 1]) - R2), axis=1)
            target = hb + (h - hb) * np.minimum(1.0, d / R2) ** expo
            marked = ids[hT > args.c * target]
            if len(marked) == 0:
                break
            sweeps += 1
            for tid in marked:
                mesh.refine(int(tid))
        ids, P, T = mesh.arrays()
        area, amin, amax = stats(P, T)
        hT = np.sqrt(4.0 * area / math.sqrt(3.0))
        r = np.hypot(P[:, 0], P[:, 1])
        n_disk = int(np.sum(r <= R2 + 1e-12))
        print(f"level {lev}: h={h:.4f} h_bound={hb:.2e}: {len(T)} cells, {len(P)} vertices "
              f"({n_disk} in the closed disk), h_T in [{hT.min():.2e}, {hT.max():.3f}], "
              f"angles [{amin:.1f}, {amax:.1f}], {sweeps} sweeps")
        if not args.no_write:
            write_msh(os.path.join(args.out_dir, f"level_{lev}.msh"), P, T)


if __name__ == "__main__":
    main()
