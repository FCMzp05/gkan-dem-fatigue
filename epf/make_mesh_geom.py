import math
import sys

import gmsh

kind, h_fine, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
h_coarse = float(sys.argv[4]) if len(sys.argv) > 4 else 0.06
CH = h_fine
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add(kind)
g = gmsh.model.geo
P = g.addPoint


def band(x0, x1, y0, y1, thick=0.15):
    gmsh.model.mesh.field.add("Box", 1)
    for k, v in dict(VIn=h_fine, VOut=h_coarse, XMin=x0, XMax=x1, YMin=y0, YMax=y1, Thickness=thick).items():
        gmsh.model.mesh.field.setNumber(1, k, v)
    gmsh.model.mesh.field.setAsBackgroundMesh(1)


if kind == "ct":
    a0, W = (float(sys.argv[5]) if len(sys.argv) > 5 else 0.22), 1.0
    pts = [P(-0.25, -0.6, 0, h_coarse), P(1.0, -0.6, 0, h_coarse), P(1.0, 0.6, 0, h_coarse), P(-0.25, 0.6, 0, h_coarse),
           P(-0.25, CH / 2, 0, h_coarse), P(a0 - CH, CH / 2, 0, h_fine), P(a0, 0, 0, h_fine), P(a0 - CH, -CH / 2, 0, h_fine),
           P(-0.25, -CH / 2, 0, h_coarse)]
    lines = [g.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    loops = [g.addCurveLoop(lines)]
    R, hp = 0.125, 0.006
    for cy, phi in ((0.275, 90.0), (-0.275, 270.0)):
        c = P(0.0, cy, 0, h_coarse)
        angs = [phi - 10, phi + 10, phi + 100, phi + 190, phi + 280]
        sizes = [hp, hp, 0.02, 0.02, 0.02]
        ps = [P(R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a)), 0, s) for a, s in zip(angs, sizes)]
        arcs = [g.addCircleArc(ps[i], c, ps[(i + 1) % 5]) for i in range(5)]
        loops.append(g.addCurveLoop(arcs))
    g.addPlaneSurface(loops, 1)
    g.synchronize()
    band(a0 - 0.06, 1.0, -0.06, 0.06)
elif kind == "tpb":
    L, a0 = 2.35, 0.45
    sup, hp = 2.25, 0.0125
    pts = [P(-L, 0, 0, h_coarse), P(-0.025, 0, 0, hp), P(0.025, 0, 0, hp), P(L, 0, 0, h_coarse), P(L, 1, 0, h_coarse),
           P(sup + 0.025, 1, 0, hp), P(sup - 0.025, 1, 0, hp), P(CH / 2, 1, 0, h_coarse), P(CH / 2, 1 - a0 + CH, 0, h_fine),
           P(0, 1 - a0, 0, h_fine), P(-CH / 2, 1 - a0 + CH, 0, h_fine), P(-CH / 2, 1, 0, h_coarse), P(-sup + 0.025, 1, 0, hp),
           P(-sup - 0.025, 1, 0, hp), P(-L, 1, 0, h_coarse)]
    lines = [g.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    g.addPlaneSurface([g.addCurveLoop(lines)], 1)
    g.synchronize()
    band(-0.06, 0.06, 0.0, 1 - a0 + 0.1)
else:
    raise SystemExit("kind must be ct or tpb")
gmsh.model.addPhysicalGroup(2, [1], 1)
gmsh.model.mesh.generate(2)
gmsh.write(out)
n = len(gmsh.model.mesh.getNodes()[0])
print("nodes", n)
gmsh.finalize()
