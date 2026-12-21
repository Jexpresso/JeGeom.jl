using Test
using MPI
using JeGeom

const MSH_ROOT = get(ENV, "JEGEOM_MSH_ROOT",
                     normpath(@__DIR__, "..", "..", "Jexpresso", "problems"))
const NA_MSH = joinpath(MSH_ROOT, "ShallowWater",
                        "NorthAtlanticReducedGravity20S75N",
                        "north_atlantic_20-100km_20S-75N.msh")
const THETA_MSH = joinpath(MSH_ROOT, "CompEuler", "theta", "hexa_TFI_10x10.msh")
const HEX3D_MSH  = joinpath(MSH_ROOT, "RadiativeTransfer", "3d_extra_coords",
                            "hexa_TFI_3d_rad.msh")
const QUAD_PERIODIC_MSH = joinpath(MSH_ROOT, "AdvDiff", "advection2d_fv",
                                   "quad_40x80_periodic.msh")
const SQUARE_PERIODIC_MSH = joinpath(MSH_ROOT, "Elasticity", "plane_wave2d",
                                     "square_periodic_16x16.msh")

const CTX = JeGeom.init!()

include("test_gmsh.jl")
include("test_topology.jl")
include("test_highorder.jl")
include("test_highorder3d.jl")
include("test_shell.jl")
include("test_refine.jl")
include("test_forest.jl")
include("test_partition.jl")
include("test_periodic.jl")
include("test_periodic3d.jl")
include("test_p4est.jl")
include("test_lnodes.jl")
include("test_ncf.jl")
include("test_partition_forest.jl")
if isdir(joinpath(@__DIR__, "data"))
    include("test_golden.jl")
else
    @info "Skipping reference fingerprints. Provide test/data/ to enable them."
end
