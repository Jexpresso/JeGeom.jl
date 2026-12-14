# Read the North Atlantic shell, build the SEM high-order mesh at nop = 4,
# snap it onto the sphere and the 75N wall, then do the same at uniform
# refinement level 1.
#
#   julia --project=. examples/na_shell.jl <path-to-north_atlantic.msh> [nop] [outdir]

using JeGeom

msh = ARGS[1]
nop_ = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4
outdir = length(ARGS) >= 3 ? ARGS[3] : "examples/output"
mkpath(outdir)

ctx = JeGeom.init!()
md = read_gmsh(ctx, msh)
m = domain(md)
println("linear: ", nnode(m), " nodes, ", ncell(m), " cells, ",
        nedges(topology(md)), " edges, ", nboundary_faces(topology(md)), " boundary edges")

R0 = shell_radius(m)
hm = build_high_order(md, nop_)
R, lon, lat = project_to_shell!(hm)
north = findfirst(==("north"), labels(m).tag_to_name)
north === nothing || snap_boundary_to_latitude!(hm, north, deg2rad(75.0))
Jmin, Jmax, _ = jacobian_range(hm)
println("nop=$nop_: ", npoin(hm), " nodes, J ∈ [", Jmin, ", ", Jmax, "]")
write_vtu(hm, joinpath(outdir, "na_nop$(nop_)"))

md1 = refine_uniform(md, 1)
hm1 = build_high_order(md1, nop_)
project_to_shell!(hm1; radius = R0)
north === nothing || snap_boundary_to_latitude!(hm1, north, deg2rad(75.0); radius = R0)
Jmin1, Jmax1, _ = jacobian_range(hm1)
println("lvl=1, nop=$nop_: ", npoin(hm1), " nodes, J ∈ [", Jmin1, ", ", Jmax1, "]")
write_vtu(hm1, joinpath(outdir, "na_lvl1_nop$(nop_)"))
println("wrote ", outdir)
