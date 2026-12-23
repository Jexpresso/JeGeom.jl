# Adaptive mesh refinement

Use `P4estForest` for distributed Quad4 and Hex8 meshes. It wraps p4est
in two dimensions and p8est in three. A quadrilateral surface embedded
in three dimensions still uses a quadtree. `QuadForest` provides a serial
2D reference implementation of the same `AbstractForest{D}` interface.

## Refine, balance and save

The example uses the 10 by 10 mesh from the Jexpresso thermal bubble case.
Set `JEGEOM_MSH_ROOT` as shown in the [setup instructions](../README.md).
Start in a writable directory with a fresh checkpoint name. For an MPI
run, use a directory visible to all ranks. Every rank must participate in
the same sequence of collective operations, even with an empty mark list.

```julia
using JeGeom

ctx = JeGeom.init!()
path = joinpath(ENV["JEGEOM_MSH_ROOT"], "CompEuler", "theta",
                "hexa_TFI_10x10.msh")
md = read_gmsh(ctx, path)
F = P4estForest(md, ctx)
try
    marks = filter(c -> c.tree == 1, local_cells(F))
    refine!(F, marks)
    balance!(F)
    partition!(F; allow_coarsening=true)
    @assert last(global_first_quadrant(F)) == 103
    save_forest(F, "theta.p4est")
finally
    destroy!(F)
end
```

One root becomes four children. The other 99 roots stay at level zero.
To load on a different number of ranks, recreate `ctx` and `md` in the new
job and execute the following block on all ranks.

```julia
G = load_forest(md, "theta.p4est"; comm=JeGeom.comm(ctx))
try
    offsets = global_first_quadrant(G)
    @assert last(offsets) == 103
    @assert length(local_cells(G)) == offsets[rank(ctx)+2] - offsets[rank(ctx)+1]
finally
    destroy!(G)
end
```

The default communicator for `load_forest` is `MPI.COMM_SELF`. Supply the
simulation communicator for a distributed restart. For a periodic mesh also
supply the same `per` and `scheme` used at construction. Keep the original
coarse mesh. The checkpoint stores the forest and its connectivity. The
application saves solution fields and time history separately.

## Choose the right identifier

| Value | Meaning | Typical use |
|---|---|---|
| `Cell.tree`, `FaceNeighbor.tree` | One-based original coarse cell index | Read geometry and physical tags |
| `cell_key(c)` | Original tree, level and integer anchor | Match the same leaf across partitions |
| `local_cells(F)[i]` | Local leaf at one-based position `i` in p4est storage | Index element arrays and `lnodes_numbering(F, degree).cells` |
| `global_first_quadrant(F)[r+1] + i` | One-based global leaf number for local position `i` on zero-based rank `r` | Match `FaceNeighbor.gid` and fields on this forest |
| `forest_leaves(F)` | Local leaves sorted by `cell_key` | Compare leaf sets in a stable order |

A leaf's global position can change after adaptation. A local array in
p4est order must stay aligned with `local_cells(F)` even when the key-sorted
order differs. Each `Cell{D}` has a lower corner `x` in integer tree
coordinates and a side length of `cell_length(c)`. A root spans
`[0, 2^max_forest_level)` on each axis. `cell_parent` and `cell_children`
operate on these coordinates.

### Root order and older checkpoints

New forests default to `tree_order=:morton`. JeGeom averages each root's
Cartesian corner coordinates, quantizes the centroids in a common bounding
cube with 21 bits per axis and interleaves the bits. Missing axes are zero.
Spherical shells use all three Cartesian coordinates. Equal keys retain
input order. Use `tree_order=:input` to keep the original order.

When roots move, `save_forest` writes a version tag and the original cell
index of each tree into the connectivity attributes of the same file.
`load_forest` restores both mappings and checks the tree count and vertex
connectivity. Older files without these attributes retain input order so
the stored field positions remain valid. The file omits the MPI partition.

## Adaptation and data transfer

1. Mark local leaves for `refine!` or `coarsen!`. Refinement creates four
   children in 2D and eight in 3D. Coarsening requires an available family
   of sibling leaves. Submit complete sibling families to request a merge.
2. Call `balance!(F)` to limit the level difference across faces to one.
   The [periodic scheme](periodicity.md) controls whether partners must
   also match levels. Balancing can add leaves beyond the original marks.
3. Call `partition!(F; allow_coarsening=true)` to redistribute leaves while
   keeping coarsenable families together. This changes local ordering and
   ownership. Refresh face tables, node numbers and communication maps.
4. Transfer fields using the old and new mesh descriptions. `CellRelation`
   records a new cell, its old cells and a kind of `:same`, `:refined` or
   `:coarsened`. A single refine call's return value cannot describe all
   changes from balancing and repartitioning.

Jexpresso transfers state and reference fields across ranks and rebuilds
the metrics and constraints. Its spherical solver also transfers both
DynSGS history levels. On GPU runs the solver rebuilds device storage
when the mesh changes. JeGeom owns the mesh operations.

## Connectivity and face maps

`Connectivity{D}` describes the neighbouring tree, face and signed axis
permutation. The face query functions use zero-based face numbers
`2*d + s`, with zero-based axis `d` and side `s` equal to 0 or 1. Julia
arrays use one-based indices. In 2D, faces 0 and 1 are normal to the
first axis and faces 2 and 3 to the second.

- `face_kind(F, c, f)` returns `:boundary`, `:interior` or `:periodic`.
  `face_neighbors(F, c, f)` returns the adjacent leaves covering a face.
  On a distributed `P4estForest`, build `face_table(F)` collectively
  before looping over local cells. Avoid calling `face_neighbors` or
  `face_kind` inside rank-local loops. A query can rebuild the ghost
  layer and require MPI calls that other ranks never enter.
- A `FaceNeighbor` maps current reference coordinates to the neighbour by
  `r[perm[d]] = scale[d] * ξ[d] + shift[d]`. Its `lo` and `hi` delimit
  the shared piece in current coordinates. A ghost entry includes the
  remote owner and global leaf number.
- `face_interpolation_weights(basis, nb, f)` evaluates neighbour data at
  local face nodes. It accounts for orientation and tangential scaling.
  See [periodic and hanging faces](periodicity.md) for assembly details.

The p4est backend builds incidence from shared vertices, identifying
periodic copies for connectivity. It then assigns explicit face pairs
from the coarse topology. This resolves cases where different faces share
the same set of periodic vertex representatives. On Hex8 meshes the
corner correspondence determines the p8est orientation.

The serial `QuadForest` instead groups leaf edges by coarse edge or by
tree, axis and fixed coordinate. Two leaf edges are neighbours when their
intervals overlap on that entity. The same test works on planar and
embedded surfaces.

## Geometry, numbering and partitioning

On `QuadForest`, `cell_coords(F, c)` interpolates coarse corners in tree coordinates.
For a spherical Quad4 mesh, new corners are projected to the sphere.
`forest_mesh(F)` rebuilds linear geometry and inherits physical tags.
Use `build_high_order` for tensor-product LGL nodes. A curved boundary
such as a line of constant latitude also needs its boundary constraint
after refinement.

`lnodes_numbering(F, degree)` exposes p4est's parallel Lobatto numbering.
Columns of `element_nodes` follow local element order, with the first
reference axis varying fastest. The first `owned_count` local node IDs
belong to this rank. `global_node_ids` includes the global IDs of remote
nodes. Hanging-node codes describe dependencies on independent nodes.

For geometric entities identified by unique local integer keys,
`number_keys(keys, comm)` returns contiguous global IDs, the lowest rank
holding each key and the global count. Rebuild these arrays on the new
communicator after restart.

`partition_forest(F, np; periodic_aware=true, weights=nothing)` computes
a partition plan for serial or replicated forests. It groups periodic
partners before splitting the Morton sequence. Weights may be a vector
in `forest_leaves` order or a function of a cell. For spherical
`QuadForest` meshes the planner uses longitude and latitude. For
`P4estForest` it uses Cartesian x and y in 2D and all three axes in 3D.
These leaf keys are separate from the root keys used at construction.
Distributed `partition!` uses native p4est partitioning and may split
periodic partners across ranks.

## Regression tests

The [forest tests](../test/test_forest.jl) cover the serial reference,
geometry and adaptation. The [p4est tests](../test/test_p4est.jl) exercise
root ordering, remapping, checkpoint compatibility and face queries.
The [numbering tests](../test/test_lnodes.jl) and
[partition tests](../test/test_partition_forest.jl) check the corresponding
node and ownership maps.
