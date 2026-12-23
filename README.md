# JeGeom.jl

JeGeom reads Gmsh meshes, builds spectral-element geometry and manages
adaptive forests. Jexpresso uses JeGeom for mesh construction, partitioning
and restart. The solver handles field transfer, MPI assembly, time integration
and device storage.

| Mesh | Support |
|---|---|
| ASCII MSH 2.2 and 4.1 | Linear lines, triangles, quadrilaterals, tetrahedra and hexahedra, with physical groups |
| Quad4 | High-order planar and embedded surface elements, including spherical projection and latitude boundaries |
| Hex8 | High-order volume elements with oriented faces |
| Tri3 and Tet4 | Linear geometry and topology only |
| Adaptive grids | Distributed quadtrees and octrees through P4est.jl, plus a serial 2D reference implementation |

## Read a mesh and build a shell

Use Julia 1.11 or a compatible later release. Run the commands from the
JeGeom checkout. Set `JEGEOM_MSH_ROOT` to the `problems` directory of a
[Jexpresso](https://github.com/smarras79/Jexpresso) checkout containing
the example meshes.

```bash
export JEGEOM_MSH_ROOT=/path/to/Jexpresso/problems
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Start a single Julia process with `julia --project=.` in that shell.

```julia
using JeGeom

ctx = JeGeom.init!()
path = joinpath(ENV["JEGEOM_MSH_ROOT"], "ShallowWater",
                "NorthAtlanticReducedGravity20S75N",
                "north_atlantic_20-100km_20S-75N.msh")
md = read_gmsh(ctx, path)
m = domain(md)
@assert ncell(m) == 26968

hm = build_high_order(md, 4)
@assert npoin(hm) == 437915
radius, lon, lat = project_to_shell!(hm)
north = findfirst(==("north"), labels(m).tag_to_name)
snap_boundary_to_latitude!(hm, north, deg2rad(75.0))
write_vtu(hm, "na_nop4")
```

Open `na_nop4.vtu` to inspect the geometry. The
[shell example](examples/na_shell.jl) also refines every cell once and
builds a second high-order mesh with 107,872 elements and 1,738,811 nodes.

## Choose a mesh operation

- Use `domain(md)` for coordinates and cells, and `topology(md)` for
  incidence tables, boundary entities and physical labels. The reader
  parses on rank zero and broadcasts the result on the context communicator.
- Use `refine_uniform(md, 1)` for a single uniform split. For local changes,
  repartitioning and checkpoints, follow the [AMR guide](docs/amr.md).
- For translated boundaries, follow the [periodicity guide](docs/periodicity.md).
  The geometry keeps the image nodes. The solution can share one degree of
  freedom per orbit. The forest supports both matched and nonconforming seams.

The reader numbers nodes in file order. The distributed forest can reorder
roots for locality while preserving the original coarse cell index in
`Cell.tree`. Use `local_cells(F)` to index arrays stored in p4est order.

## Run the tests

Keep `JEGEOM_MSH_ROOT` set. The tests use meshes from the ShallowWater,
CompEuler, RadiativeTransfer, AdvDiff and Elasticity directories. The
two-rank command uses the MPI launcher selected by MPI.jl.

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=. test/runtests.jl`)'
```

The [reference checks](test/test_golden.jl) use JLD2 and three external
fingerprints in `test/data/` named `na.jld2`, `theta.jld2` and `hex3d.jld2`.
They compare cell corners and physical labels independently of numbering.
The public checkout skips these checks when the data directory is absent.
A direct script invocation also skips them if JLD2 is unavailable.
