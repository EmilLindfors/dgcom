#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["meshio", "numpy"]
# ///
"""A Gmsh mesh of quads with every element split in four, for a run to judge others by.

    uv run scripts/refine_mesh.py data/<coast>.msh data/<coast>_half.msh

Each quad is cut at its edges' midpoints and its centre: the same shores, half the
element size, the same tags on the boundary. Written in Gmsh's format 2.2. The case
takes it with `--set mesh.gmsh=...`; its step halves too, so the run costs about eight
times the coarse one's (`scripts/run_against_finer.py` compares the two).
"""
import sys

import meshio


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    mesh = meshio.read(sys.argv[1])
    points = [(float(p[0]), float(p[1])) for p in mesh.points]
    tags = {int(tag): (name, int(dim)) for name, (tag, dim) in mesh.field_data.items()}
    midpoints = {}

    def middle(a, b):
        key = (min(a, b), max(a, b))
        if key not in midpoints:
            (xa, ya), (xb, yb) = points[a], points[b]
            points.append(((xa + xb) / 2, (ya + yb) / 2))
            midpoints[key] = len(points) - 1
        return midpoints[key]

    lines, quads = [], []
    for block, physical in zip(mesh.cells, mesh.cell_data["gmsh:physical"]):
        if block.type == "line":
            for (a, b), tag in zip(block.data, physical):
                m = middle(a, b)
                lines += [((a, m), tag), ((m, b), tag)]
        elif block.type == "quad":
            for (a, b, c, d), tag in zip(block.data, physical):
                ab, bc, cd, da = middle(a, b), middle(b, c), middle(c, d), middle(d, a)
                corners = [points[i] for i in (a, b, c, d)]
                points.append(tuple(sum(p[i] for p in corners) / 4 for i in (0, 1)))
                o = len(points) - 1
                quads += [((a, ab, o, da), tag), ((ab, b, bc, o), tag)]
                quads += [((o, bc, c, cd), tag), ((da, o, cd, d), tag)]
        else:
            sys.exit(f"{sys.argv[1]}: {block.type} cells, only lines and quads are split")

    used = sorted({i for nodes, _ in lines + quads for i in nodes})
    number = {i: n + 1 for n, i in enumerate(used)}
    with open(sys.argv[2], "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write(f"$PhysicalNames\n{len(tags)}\n")
        f.writelines(f'{dim} {tag} "{name}"\n' for tag, (name, dim) in tags.items())
        f.write(f"$EndPhysicalNames\n$Nodes\n{len(used)}\n")
        f.writelines(f"{number[i]} {points[i][0]!r} {points[i][1]!r} 0\n" for i in used)
        f.write(f"$EndNodes\n$Elements\n{len(lines) + len(quads)}\n")
        cells = [(1, *cell) for cell in lines] + [(3, *cell) for cell in quads]
        for n, (kind, nodes, tag) in enumerate(cells, 1):
            f.write(f"{n} {kind} 2 {tag} {tag} {' '.join(str(number[i]) for i in nodes)}\n")
        f.write("$EndElements\n")
    print(f"{sys.argv[2]}: {len(quads)} quads, {len(used)} nodes")


if __name__ == "__main__":
    main()
