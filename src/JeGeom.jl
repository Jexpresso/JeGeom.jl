"""
    JeGeom

Spectral-element mesh library: gmsh I/O, topology, SEM high-order meshes,
exact geometry and a forest-based adaptive refinement backend.
"""
module JeGeom

using MPI
using StaticArrays
using SparseArrays
using LinearAlgebra

include("mpi/context.jl")
include("mesh/ConnTable.jl")
include("mesh/Mesh.jl")
include("mesh/Topology.jl")
include("mesh/reffaces.jl")
include("mesh/Periodicity.jl")
include("io/gmsh.jl")
include("sem/basis.jl")
include("sem/highorder.jl")
include("sem/highorder3d.jl")
include("mesh/Periodicity3D.jl")
include("sem/exact_geometry.jl")
include("sem/metrics.jl")
include("amr/Backend.jl")
include("amr/Forest.jl")
include("amr/QuadForest.jl")
include("amr/P4estForest.jl")
include("amr/ncf.jl")
include("amr/rebuild.jl")
include("partition/partition.jl")
include("partition/dist_numbering.jl")
include("partition/partition_forest.jl")
include("partition/lnodes.jl")
include("io/vtk.jl")

end # module
