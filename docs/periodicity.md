# Periodic geometry and adaptive interfaces

A mesh must retain both copies of a periodic boundary to compute lengths,
Jacobians and output coordinates. A continuous solution can share one
degree of freedom (DOF) across all equivalent image nodes. JeGeom keeps
these two representations separate.

## Pair a square in two directions

Set `JEGEOM_MSH_ROOT` as described in the [setup instructions](../README.md).
The 16 by 16 example uses a single physical tag for both ends of each axis.

```julia
using JeGeom

ctx = JeGeom.init!()
path = joinpath(ENV["JEGEOM_MSH_ROOT"], "Elasticity", "plane_wave2d",
                "square_periodic_16x16.msh")
md = read_gmsh(ctx, path)
m, t = domain(md), topology(md)
tags = labels(m).tag_to_name
px = auto_periodic_pair(m, t, findfirst(==("periodicx"), tags))
py = auto_periodic_pair(m, t, findfirst(==("periodicy"), tags))
per = Periodicity([px, py])
paired = attach_periodicity(md, per)
@assert paired.n_dof == 256

hm = build_high_order(paired, 4)
dof, nd = build_periodic_dof_map(hm, per)
@assert (npoin(hm), nd) == (4225, 4096)
```

The four corners of the square form a single orbit. At degree four the
grid has 65 points along each axis including both endpoints. Each axis has
64 independent positions, giving 4,096 scalar DOFs.

## Match physical groups

`auto_periodic_pair(mesh, topology, tag)` infers a translation for matching
opposite boundaries under a common tag. Check the inferred shift and
handle a return value of `nothing` before constructing the list of pairs.
For separate tags, supply the translation from the first to the second
with `PeriodicPair(tag_a, tag_b, shift)`. A two-component shift has zero
third component. The full constructor also accepts a row-major rotation
matrix as a tuple of nine values. The coordinate relation is
`x_b = R * x_a + shift`.

1. Match transformed vertices with a tolerance appropriate to the mesh.
   Signed zero must refer to the same coordinate on both sides.
2. Match edges by endpoint order. Reversing an edge takes one-based LGL
   index `i` to `ngl + 1 - i`. Use `periodic_edge_pairs` for Quad4 meshes.
3. For Hex8 meshes, `periodic_face_pairs` finds the square symmetry (D4)
   that maps the four corners. The same axis permutation and reversals
   must align every point on the two tensor grids.
4. Combine equivalences across all pairs. The union of the orbits handles
   corners and edges touching more than one periodic direction.

Only pair the declared periodic groups. Other boundary conditions can
still act on an intersecting edge. On curved surfaces project both image
geometries consistently. A coordinate transformation alone does not
specify how a physical vector field should rotate.

## Assemble and output a continuous field

`attach_periodicity` returns mesh data with a linear-node `dof_of_node`
map and `n_dof` count. Build the high-order map separately after adding
LGL nodes, as in the example. Keep the geometry's original coordinates
and connectivity throughout.

For a scalar field with one contribution per image node, first sum the
residuals and masses over each orbit. Divide by the combined mass and
expand the value for output. The following check uses unit residual
density on the high-order square above.

```julia
mass = ones(npoin(hm))
residual = copy(mass)
mass_dof = sum_to_dof(mass, dof)
rhs_dof = sum_to_dof(residual, dof) ./ mass_dof
@assert all(==(1.0), expand_to_nodes(rhs_dof, dof))
```

On distributed meshes Jexpresso's MPI assembly also combines contributions
from different ranks and scatters the result to local copies. Using an
inverse mass computed separately on each image would double-count a seam.

## Choose a forest scheme

Pass `per=per` and `scheme` to the forest constructor. The periodic
connection belongs to the coarse topology, so neighbour queries, ghost
layers and balancing follow the seam even if the coordinates differ.

| Scheme | Marking and balance | Solver requirement |
|---|---|---|
| `:symmetric` (JeGeom default) | Extend marks to periodic partners, including transitive partners. Keep both sides at matching levels. | Pair corresponding trace nodes. |
| `:ncf` (Jexpresso adaptive forests) | Permit different levels and enforce 2:1 face balance across the seam. | Apply hanging-face interpolation and assemble constrained residuals. |

Both `QuadForest` and `P4estForest` support these schemes. For symmetric
coarsening include complete sibling families and their partners.
`periodic_closure(F, cells)` returns the periodic closure of a mark set.
For nonconforming faces, a one-to-one map of all fine and coarse trace
nodes is insufficient.

### Read a nonconforming face

`face_kind(F, c, f)` identifies a periodic seam. On a distributed
`P4estForest`, call `face_table(F)` collectively before a local sweep.
Per-face queries can require communication on only some loop iterations.
See the [distributed query guidance](amr.md#connectivity-and-face-maps).

A fine face has one coarse neighbour and maps to half of each tangential
coordinate range. A coarse face can touch two fine edges in 2D or four fine faces
in 3D. Each neighbour's `lo` and `hi` delimit the shared patch.
Tangential scales have magnitude 0.5 in the fine-to-coarse direction
and 2 in the reverse direction. Their signs and axis permutation encode
orientation.

`face_interpolation_weights(basis, nb, f)` evaluates a neighbour's nodal
polynomial in the current reference frame. On a matching face it gives
a permutation. On a hanging interface, interpolate the coarse trace to
fine nodes and apply the transpose to return fine residuals to the coarse
side. The 3D operator uses tensor products with the face permutation.
The [AMR guide](amr.md) explains face indices and distributed queries.

## Partition and restart

`partition_forest(F, np; periodic_aware=true)` groups periodic partners on
serial or replicated forests. This trades some freedom in load balancing
for fewer cross-rank seams. Distributed `partition!(F)` can put periodic
partners on different ranks. Use the neighbour owner and global leaf
number when arranging communication.

On restart, pass the original mesh and periodic settings explicitly to
`load_forest(md, file; per=per, scheme=:ncf, comm=JeGeom.comm(ctx))` for
a distributed nonconforming run. Rebuild local numbering and trace maps
for the restored partition. Use the matching field checkpoint to recover
the solution.

See the tests for [edge pairing](../test/test_periodic.jl),
[3D orientations](../test/test_periodic3d.jl),
[nonconforming interpolation](../test/test_ncf.jl) and
[partitioning](../test/test_partition_forest.jl).
