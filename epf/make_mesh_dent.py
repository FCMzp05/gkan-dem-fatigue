import sys
import gmsh

h_fine = float(sys.argv[1])
out = sys.argv[2]
h_coarse = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
W = H = 1.0
a0 = 0.3
yc = H / 2
CH = h_fine
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("DENT")
P = gmsh.model.geo.addPoint
pts = [(0, 0, h_coarse), (W, 0, h_coarse),
       (W, yc - 0.5 * CH, h_coarse), (W - a0 + CH, yc - 0.5 * CH, h_fine), (W - a0, yc, h_fine), (W - a0 + CH, yc + 0.5 * CH, h_fine),
       (W, yc + 0.5 * CH, h_coarse), (W, H, h_coarse), (0, H, h_coarse),
       (0, yc + 0.5 * CH, h_coarse), (a0 - CH, yc + 0.5 * CH, h_fine), (a0, yc, h_fine), (a0 - CH, yc - 0.5 * CH, h_fine),
       (0, yc - 0.5 * CH, h_coarse)]
ids = [P(x, y, 0, h) for x, y, h in pts]
n = len(ids)
lines = [gmsh.model.geo.addLine(ids[i], ids[(i + 1) % n]) for i in range(n)]
gmsh.model.geo.addCurveLoop(lines, 1)
gmsh.model.geo.addPlaneSurface([1], 1)
gmsh.model.geo.synchronize()
gmsh.model.addPhysicalGroup(2, [1], 1)
gmsh.model.addPhysicalGroup(1, [lines[0]], 1)
gmsh.model.addPhysicalGroup(1, [lines[7]], 2)
gmsh.model.mesh.field.add("Box", 1)
gmsh.model.mesh.field.setNumber(1, "VIn", h_fine)
gmsh.model.mesh.field.setNumber(1, "VOut", h_coarse)
gmsh.model.mesh.field.setNumber(1, "XMin", a0 - 0.1)
gmsh.model.mesh.field.setNumber(1, "XMax", W - a0 + 0.1)
gmsh.model.mesh.field.setNumber(1, "YMin", yc - 0.15)
gmsh.model.mesh.field.setNumber(1, "YMax", yc + 0.15)
gmsh.model.mesh.field.setAsBackgroundMesh(1)
gmsh.model.mesh.generate(2)
gmsh.write(out)
print("nodes", len(gmsh.model.mesh.getNodes()[0]))
gmsh.finalize()
