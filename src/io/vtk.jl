# VTU output: each spectral element is written as nop × nop LGL sub-cells.

using WriteVTK

export write_vtu

"""
    write_vtu(hm, path; fields = Dict{String,Any}())

Write the high-order mesh to `path.vtu`. `fields` maps a name to a vector with
one value per high-order node (point data).
"""
function write_vtu(hm::HighOrderMesh{2,Dp}, path::AbstractString;
                   fields::AbstractDict = Dict{String,Any}()) where {Dp}
    G = ngl(hm)
    np = npoin(hm)
    pts = zeros(Float64, 3, np)
    for ip = 1:np, d = 1:Dp
        pts[d, ip] = hm.coords[d, ip]
    end
    nc = length(hm.linear.cells)
    cells = Vector{MeshCell}(undef, nc * (G - 1)^2)
    k = 0
    for iel = 1:nc, j = 1:G-1, i = 1:G-1
        k += 1
        ids = (hm.conn[iel, i, j], hm.conn[iel, i+1, j],
               hm.conn[iel, i+1, j+1], hm.conn[iel, i, j+1])
        cells[k] = MeshCell(VTKCellTypes.VTK_QUAD, ids)
    end
    vtk = vtk_grid(path, pts, cells)
    for (name, values) in fields
        length(values) == np ||
            error("JeGeom: write_vtu: field '$name' has $(length(values)) values for $np nodes.")
        vtk[name] = values
    end
    return vtk_save(vtk)
end
