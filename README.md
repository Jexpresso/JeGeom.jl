# JeGeom

A standalone spectral-element mesh library: gmsh I/O, SEM high-order meshes and
adaptive refinement. No physics or time integration.

## Status

| module | status |
|---|---|
| `io/gmsh.jl` — MSH 2.2/4.1, linear line/tri/quad/tet/hex, physical groups | done |
| `mesh/Mesh.jl` — `Dp × nnode` coordinates, CSR cells, cell measures | done |
| `mesh/Topology.jl` — unique edges/faces, incidence, boundary, `FaceLabeling` | done |
| `mesh/Periodicity.jl`, `Periodicity3D.jl` — periodic pairs, D4 face pairing, DOF maps | done |
| `sem/basis.jl` — LGL nodes, weights, derivative matrix | done |
| `sem/highorder.jl` — Quad4 high-order mesh (flat and shell) | done |
| `sem/highorder3d.jl` — Hex8 high-order mesh | done |
| `sem/exact_geometry.jl` — shell projection, latitude snap | done |
| `sem/metrics.jl` — element Jacobian and grid-quality range | done |
| `amr/QuadForest.jl` — serial 2D forest (reference backend), periodic-aware refinement | done |
| `amr/Backend.jl` — `AbstractForest{D}`, `Cell`, `Connectivity`, `FaceNeighbor` | interface frozen |
| `amr/P4estForest.jl` — p4est 2D/3D backend: connectivity, adapt/coarsen/balance, face neighbours, ghost, periodic closure | done |
| `partition/lnodes.jl` — parallel Lobatto-node global numbering (p4est lnodes) | done |
| `partition/partition_forest.jl` — periodic-aware weighted Morton partition (`QuadForest` + `P4estForest`) | done |
| regression against reference fingerprints | done |
| triangle/tet high-order | linear only (SEM high order is tensor-product Q/H) |
| ghost data exchange in CG, Jexpresso integration | next |

MPI is used from the start: every entry point takes a `JeGeom.Context`, and
`read_gmsh` parses on rank 0 and broadcasts.

## Quick start

```julia
using JeGeom

ctx = JeGeom.init!()
md  = read_gmsh(ctx, "north_atlantic_20-100km_20S-75N.msh")

domain(md)      # Mesh{2,3,Quad4,Float64}: 28 571 nodes, 26 968 cells
topology(md)    # 55 544 edges, 3 216 boundary edges; labels coast/south/north

hm = build_high_order(md, 4)               # 437 915 nodes
R, lon, lat = project_to_shell!(hm)
north = findfirst(==("north"), labels(domain(md)).tag_to_name)
snap_boundary_to_latitude!(hm, north, deg2rad(75))

md1 = refine_uniform(md, 1)                # 107 872 cells, 111 083 nodes
hm1 = build_high_order(md1, 4)             # 1 738 811 nodes
project_to_shell!(hm1; radius = R)

write_vtu(hm, "na_nop4")
```

## Tests

Set `JEGEOM_MSH_ROOT` to the `problems` directory of a Jexpresso checkout.
The default is `../Jexpresso/problems` relative to this repository.
For reference comparisons, place `na.jld2`, `theta.jld2` and `hex3d.jld2` in
the local `test/data/` directory. Only these comparisons are skipped when
the directory is absent.

```bash
export JEGEOM_MSH_ROOT=/path/to/Jexpresso/problems
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

On 2+ ranks:

```bash
julia --project=. -e 'using MPI; run(`$(mpiexec()) -n 2 $(Base.julia_cmd()) --project=. test/runtests.jl`)'
```

The reference fingerprints in `test/data/` are compared in a numbering-invariant
way (sorted cell corner coordinates, physical-group labels per dimension).

## Periodicity

The periodic design is in [docs/periodicity.md](docs/periodicity.md). Summary:

* the mesh keeps image nodes; the solution has one DOF per periodic orbit
  (`dof_of_node`);
* the forest `Connectivity` carries periodic face glues from the start;
* AMR uses periodic-aware marking first (conforming periodic faces); periodic
  non-conforming faces are a later extension.

## AMR

The AMR layer is documented in [docs/amr.md](docs/amr.md). The production
backend is p4est (through `P4est.jl`); the serial `QuadForest` implements the
same `AbstractForest` interface and serves as a single-rank reference.

## Design rules

* Deterministic numbering: nodes follow file order; no hidden renumbering.
* Physics-free: plain arrays; no RHS, time stepping or GPU code.
* Backend-agnostic AMR: `AbstractForest{D}`.
* MPI-first: rank-0 read + broadcast; deterministic partitions.
