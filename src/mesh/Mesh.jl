# Mesh: cell types, reference connectivity and the geometric mesh.
# Coordinates are Dp × nnode (column-major); cells list corners in file order.

export AbstractCellType, Line2, Tri3, Quad4, Tet4, Hex8
export ncell_dims, ncorners, nface_sides
export FaceLabeling, entity_name
export Mesh, nnode, ncell, coords, cells, cell_type, labels
export node_coords, cell_nodes, cell_coords, cell_centroid, cell_measure
export is_embedded, is_planar, drop_z
export reference_edges, reference_faces
export gmsh_cell_type

abstract type AbstractCellType end

struct Line2 <: AbstractCellType end
struct Tri3  <: AbstractCellType end
struct Quad4 <: AbstractCellType end
struct Tet4  <: AbstractCellType end
struct Hex8  <: AbstractCellType end

ncell_dims(::Line2) = 1
ncell_dims(::Tri3)  = 2
ncell_dims(::Quad4) = 2
ncell_dims(::Tet4)  = 3
ncell_dims(::Hex8)  = 3

ncorners(::Line2) = 2
ncorners(::Tri3)  = 3
ncorners(::Quad4) = 4
ncorners(::Tet4)  = 4
ncorners(::Hex8)  = 8

nface_sides(::Line2) = 0
nface_sides(::Tri3)  = 3
nface_sides(::Quad4) = 4
nface_sides(::Tet4)  = 4
nface_sides(::Hex8)  = 6

# Reference edges, in the local corner numbering of the cell type.
reference_edges(::Tri3)  = ((1,2),(2,3),(3,1))
reference_edges(::Quad4) = ((1,2),(2,3),(3,4),(4,1))
reference_edges(::Tet4)  = ((1,2),(2,3),(3,1),(1,4),(2,4),(3,4))
reference_edges(::Hex8)  = ((1,2),(2,3),(3,4),(4,1),
                            (5,6),(6,7),(7,8),(8,5),
                            (1,5),(2,6),(3,7),(4,8))

# Reference faces (dim = Dc-1), outward-oriented, in the local corner numbering.
reference_faces(::Tri3)  = ((1,2,3),)
reference_faces(::Quad4) = ((1,2,3,4),)
reference_faces(::Tet4)  = ((1,3,2),(1,2,4),(2,3,4),(3,1,4))
reference_faces(::Hex8)  = ((1,4,3,2),(1,2,6,5),(2,3,7,6),
                            (3,4,8,7),(4,1,5,8),(5,6,7,8))

# gmsh element type id -> our cell type
function gmsh_cell_type(t::Integer)
    t == 1  && return Line2()
    t == 2  && return Tri3()
    t == 3  && return Quad4()
    t == 4  && return Tet4()
    t == 5  && return Hex8()
    error("JeGeom: gmsh element type $t is not supported (1/2/3/4/5 only).")
end

#---------------------------------------------------------------------------------
# FaceLabeling: tag_to_name[tag], per-dimension entity tags (0 = untagged) and
# tag_to_entities[tag] (the entities carrying it). Names come from the .msh.
#---------------------------------------------------------------------------------
struct FaceLabeling
    tag_to_name::Vector{String}
    d_to_dface_to_entity::Vector{Vector{Int32}}
    tag_to_entities::Vector{Vector{Int32}}
end

function FaceLabeling(nfaces_per_dim::AbstractVector{<:Integer}; tag_to_name::Vector{String} = String[])
    d = [zeros(Int32, n) for n in nfaces_per_dim]
    return FaceLabeling(tag_to_name, d, [Int32[] for _ in tag_to_name])
end

entity_name(labels::FaceLabeling, tag::Integer) =
    (1 <= tag <= length(labels.tag_to_name)) ? labels.tag_to_name[tag] : ""

#---------------------------------------------------------------------------------
# Mesh
#---------------------------------------------------------------------------------
struct Mesh{Dc,Dp,CT<:AbstractCellType,TF<:AbstractFloat}
    coords::Matrix{TF}       # Dp × nnode
    cells::ConnTable{Int32}  # cell -> ncorners corner nodes
    cell_type::CT
    labels::FaceLabeling
end

function Mesh(coords::AbstractMatrix{TF}, cells::ConnTable{Int32},
              cell_type::CT, labels::FaceLabeling) where {TF<:AbstractFloat,CT<:AbstractCellType}
    Dp = size(coords, 1)
    Dc = ncell_dims(cell_type)
    Dp >= Dc || error("JeGeom: point dimension $Dp < cell dimension $Dc.")
    return Mesh{Dc,Dp,CT,TF}(Matrix{TF}(coords), cells, cell_type, labels)
end

nnode(m::Mesh) = size(m.coords, 2)
ncell(m::Mesh) = length(m.cells)
coords(m::Mesh) = m.coords
cells(m::Mesh) = m.cells
cell_type(m::Mesh) = m.cell_type
ncell_dims(m::Mesh) = ncell_dims(m.cell_type)
labels(m::Mesh) = m.labels

node_coords(m::Mesh, i::Integer) = view(m.coords, :, i)
cell_nodes(m::Mesh, i::Integer) = m.cells[i]

function cell_coords(m::Mesh{Dc,Dp}, i::Integer) where {Dc,Dp}
    ids = m.cells[i]
    n = length(ids)
    out = Matrix{eltype(m.coords)}(undef, Dp, n)
    for (k, ip) in enumerate(ids)
        @views out[:, k] .= m.coords[:, ip]
    end
    return out
end

function cell_centroid(m::Mesh, i::Integer)
    cc = cell_coords(m, i)
    return vec(sum(cc, dims = 2)) ./ size(cc, 2)
end

# Area (2D) / volume (3D) in the embedding, via a triangle / tet fan.
function cell_measure(m::Mesh{Dc,Dp}, i::Integer) where {Dc,Dp}
    p = cell_coords(m, i)
    if Dc == 2
        Dp == 2 && return _polygon_area_2d(p)
        # split the quad/triangle into triangles around p1
        a = 0.0
        for k = 3:size(p, 2)
            a += 0.5 * sqrt(sum(abs2, _cross3(p[:,2] - p[:,1], p[:,k] - p[:,1])))
        end
        return a
    elseif Dc == 3
        return _hex_volume(p)
    end
    error("JeGeom: cell_measure is not implemented for Dc=$Dc.")
end

function _polygon_area_2d(p)
    a = 0.0
    n = size(p, 2)
    @inbounds for k = 1:n
        j = k == n ? 1 : k + 1
        a += p[1,k]*p[2,j] - p[1,j]*p[2,k]
    end
    return abs(a) / 2
end

_cross3(a, b) = (a[2]*b[3] - a[3]*b[2], a[3]*b[1] - a[1]*b[3], a[1]*b[2] - a[2]*b[1])

function _tet_volume(p, a, b, c, d)
    u = p[:,b] - p[:,a]; v = p[:,c] - p[:,a]; w = p[:,d] - p[:,a]
    cx, cy, cz = _cross3(v, w)
    return abs(u[1]*cx + u[2]*cy + u[3]*cz) / 6
end

# Six tets around the 1-7 diagonal of the hex (1..8 in gmsh order).
function _hex_volume(p)
    diag = ((1,2,3,7),(1,3,4,7),(1,4,8,7),(1,8,5,7),(1,5,6,7),(1,6,2,7))
    return sum(_tet_volume(p, t...) for t in diag)
end

is_embedded(m::Mesh{Dc,Dp}) where {Dc,Dp} = Dp > Dc

is_planar(m::Mesh{Dc,Dp}; tol = 1e-12) where {Dc,Dp} =
    Dp == Dc || (Dp == 3 && Dc == 2 && _is_flat(m, tol))

function _is_flat(m::Mesh, tol)
    zmax = 0.0
    for ip = 1:nnode(m)
        zmax = max(zmax, abs(m.coords[3, ip]))
    end
    scale = max(1.0, maximum(abs, m.coords))
    return zmax <= tol * scale
end

"""
    drop_z(mesh) -> Mesh{Dc,Dc}

Return a copy with the (constant or negligible) z coordinate removed, for a
mesh that is a flat patch in 3D. Errors if the nodes are not coplanar.
"""
function drop_z(m::Mesh{Dc,3,CT,TF}) where {Dc,CT,TF}
    is_planar(m) || error("JeGeom: drop_z: the mesh is not a flat patch in 3D.")
    return Mesh(copy(m.coords[1:2, :]), m.cells, m.cell_type, m.labels)
end
drop_z(m::Mesh) = m
