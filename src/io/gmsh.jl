# gmsh reader (MSH 2.2/4.1 ASCII). Nodes are numbered in file order; there is
# no hidden renumbering. Rank 0 parses and broadcasts the raw mesh.

export read_gmsh, parse_gmsh, MeshData, RawMesh
export domain, topology, cell_tags

struct RawMesh
    Dc::Int
    Dp::Int
    cell_type::AbstractCellType
    coords::Matrix{Float64}                 # Dp × nnode
    cells::Vector{Vector{Int32}}            # 1-based node ids, file order
    cell_tags::Vector{Int32}                # physical volume tag per cell (0 = none)
    point_tags::Dict{Int32,Int32}                    # node -> physical tag
    edge_tags::Dict{Tuple{Int32,Int32},Int32}        # sorted node pair -> tag
    face_tags::Dict{Tuple,Int32}                     # sorted face nodes -> tag (3D)
    tag_to_name::Vector{String}
end

struct MeshData{Dc,Dp,CT<:AbstractCellType,TF<:AbstractFloat}
    mesh::Mesh{Dc,Dp,CT,TF}
    topology::Topology{Dc}
    periodicity::Union{Nothing,Periodicity}
    dof_of_node::Vector{Int32}
    n_dof::Int
end

function MeshData(mesh::Mesh{Dc,Dp,CT,TF}, topology::Topology{Dc}) where {Dc,Dp,CT,TF}
    n = nnode(mesh)
    return MeshData{Dc,Dp,CT,TF}(mesh, topology, nothing, Int32.(1:n), n)
end

domain(md::MeshData)   = md.mesh
topology(md::MeshData) = md.topology

export attach_periodicity

"""Attach periodic pairs and build the DOF map (image nodes are kept)."""
function attach_periodicity(md::MeshData, per::Periodicity)
    dof, nd = build_periodic_dof_map(md.mesh, md.topology, per)
    return MeshData(md.mesh, md.topology, per, dof, nd)
end

# Element types used for cells, and types skipped safely (points / higher order).
const GMSH_NNODES = Dict(1 => 2, 2 => 3, 3 => 4, 4 => 4, 5 => 8,   # 2nd-order
                         8 => 3, 9 => 6, 10 => 9, 11 => 10, 12 => 27,
                         15 => 1)
const GMSH_DIM = Dict(1 => 1, 2 => 2, 3 => 2, 4 => 3, 5 => 3,
                      8 => 1, 9 => 2, 10 => 2, 11 => 3, 12 => 3, 15 => 0)

_nnodes_of(t) = get(GMSH_NNODES, t, 0)   # 0 = unknown type

#---------------------------------------------------------------------------------
# parse: dispatch on version
#---------------------------------------------------------------------------------
function parse_gmsh(bytes::Vector{UInt8}; tol::Float64 = 1e-12)
    txt = String(copy(bytes))
    startswith(txt, "\$MeshFormat") ||
        error("JeGeom: not a gmsh file (no \$MeshFormat header).")
    lines = split(txt, '\n'; keepempty = true)
    version = strip(lines[2])
    if startswith(version, "2.2")
        raw = _parse_msh22(lines)
    elseif startswith(version, "4.1")
        raw = _parse_msh41(lines)
    else
        error("JeGeom: MSH version $version is not supported (2.2 and 4.1 only).")
    end
    # point dimension: 3 if any z is non-zero, else 2
    if raw.Dp == 3
        zmax = 0.0
        scale = 1.0
        for ip = 1:size(raw.coords, 2)
            zmax = max(zmax, abs(raw.coords[3, ip]))
            scale = max(scale, abs(raw.coords[1, ip]), abs(raw.coords[2, ip]))
        end
        if zmax <= tol * scale
            coords = raw.coords[1:2, :]
            raw = RawMesh(raw.Dc, 2, raw.cell_type, coords, raw.cells,
                          raw.cell_tags, raw.point_tags, raw.edge_tags,
                          raw.face_tags, raw.tag_to_name)
        end
    end
    return raw
end

#---------------------------------------------------------------------------------
# MSH 2.2
#---------------------------------------------------------------------------------
function _physical_names_22(lines, i)
    names = String[]
    i > length(lines) && return names, i
    n = parse(Int, strip(lines[i])); i += 1
    tags = Int[]
    for _ = 1:n
        parts = split(strip(lines[i])); i += 1
        push!(tags, parse(Int, parts[2]))
        push!(names, replace(parts[3], "\"" => ""))
    end
    # names are indexed by tag
    out = fill("", maximum(tags; init = 0))
    for (t, nm) in zip(tags, names)
        t <= length(out) && (out[t] = nm)
    end
    return out, i
end

function _parse_msh22(lines)
    # locate sections
    sec = Dict{String,Int}()
    for (i, l) in enumerate(lines)
        s = strip(l)
        startswith(s, "\$") && !startswith(s, "\$End") && (sec[s] = i)
    end

    tag_to_name = String[]
    if haskey(sec, "\$PhysicalNames")
        tag_to_name, _ = _physical_names_22(lines, sec["\$PhysicalNames"] + 1)
    end

    # nodes
    i = sec["\$Nodes"] + 1
    nnode = parse(Int, strip(lines[i])); i += 1
    node_tag = Dict{Int,Int}()
    coords = Matrix{Float64}(undef, 3, nnode)
    for k = 1:nnode
        p = split(strip(lines[i])); i += 1
        tag = parse(Int, p[1])
        node_tag[tag] = k
        coords[1, k] = parse(Float64, p[2])
        coords[2, k] = parse(Float64, p[3])
        coords[3, k] = parse(Float64, p[4])
    end

    # elements
    i = sec["\$Elements"] + 1
    nelem = parse(Int, strip(lines[i])); i += 1
    elems = Vector{NTuple{4,Any}}()   # (type, dim, nodes, tag)
    Dc = 0
    unsupported_dim_max = -1
    for _ = 1:nelem
        p = split(strip(lines[i])); i += 1
        etype = parse(Int, p[2])
        ntags = parse(Int, p[3])
        nn = _nnodes_of(etype)
        if nn == 0
            unsupported_dim_max = max(unsupported_dim_max, get(GMSH_DIM, etype, 3))
            continue
        end
        tag = ntags >= 1 ? parse(Int, p[4]) : 0
        nodes = Int32[node_tag[parse(Int, p[3+ntags+k])] for k = 1:nn]
        dim = GMSH_DIM[etype]
        Dc = max(Dc, dim)
        push!(elems, (etype, dim, nodes, tag))
    end
    Dc == 0 && error("JeGeom: the .msh has no supported surface/volume elements.")
    unsupported_dim_max >= Dc &&
        error("JeGeom: the .msh contains an element type this reader cannot represent " *
              "in the highest dimension ($(Dc)D). Export linear elements.")

    cells = Vector{Vector{Int32}}()
    cell_tags = Int32[]
    cell_type = nothing
    for (etype, dim, nodes, tag) in elems
        if dim == Dc
            ct = gmsh_cell_type(etype)
            cell_type === nothing && (cell_type = ct)
            cell_type === ct || error("JeGeom: mixed cell types in one mesh are not supported ($(typeof(cell_type)) vs $(typeof(ct))).")
            push!(cells, nodes)
            push!(cell_tags, Int32(tag))
        end
    end

    point_tags, edge_tags, face_tags = _entity_tags(elems, Dc)

    return RawMesh(Dc, 3, cell_type, coords, cells, cell_tags,
                   point_tags, edge_tags, face_tags, tag_to_name)
end

#---------------------------------------------------------------------------------
# MSH 4.1
#---------------------------------------------------------------------------------
function _parse_msh41(lines)
    sec = Dict{String,Int}()
    for (i, l) in enumerate(lines)
        s = strip(l)
        startswith(s, "\$") && !startswith(s, "\$End") && (sec[s] = i)
    end

    tag_to_name = String[]
    if haskey(sec, "\$PhysicalNames")
        tag_to_name, _ = _physical_names_22(lines, sec["\$PhysicalNames"] + 1)
    end

    # entities: dim -> (entity tag -> physical tag)
    ent_phys = [Dict{Int,Int}() for _ = 1:4]
    if haskey(sec, "\$Entities")
        i = sec["\$Entities"] + 1
        counts = parse.(Int, split(strip(lines[i]))); i += 1
        for d = 0:3
            for _ = 1:counts[d+1]
                p = split(strip(lines[i])); i += 1
                etag = parse(Int, p[1])
                # points: tag x y z nphys phys...
                # curves/surfaces/volumes: tag minX minY minZ maxX maxY maxZ nphys phys...
                nphys = d == 0 ? parse(Int, p[5]) : parse(Int, p[8])
                phys  = nphys >= 1 ? parse(Int, p[d == 0 ? 6 : 9]) : 0
                ent_phys[d+1][etag] = phys
            end
        end
    end

    # nodes
    i = sec["\$Nodes"] + 1
    nblocks, nnode = parse.(Int, split(strip(lines[i]))[1:2]); i += 1
    node_tag = Dict{Int,Int}()
    coords = Matrix{Float64}(undef, 3, nnode)
    k = 0
    for _ = 1:nblocks
        p = split(strip(lines[i])); i += 1
        edim, etag, parametric, nb = parse.(Int, p[1:4])
        # MSH 4.1 writes the three Cartesian coordinates first and then the
        # parametric one(s) (u on a curve, u v on a surface). We only need the
        # Cartesian ones, so parametric blocks are read like any other.
        tags = Vector{Int}(undef, nb)
        for j = 1:nb
            tags[j] = parse(Int, strip(lines[i])); i += 1
        end
        for j = 1:nb
            q = split(strip(lines[i])); i += 1
            k += 1
            length(q) >= 3 || error("JeGeom: MSH 4.1 node line with fewer than 3 coordinates.")
            node_tag[tags[j]] = k
            coords[1, k] = parse(Float64, q[1])
            coords[2, k] = parse(Float64, q[2])
            coords[3, k] = parse(Float64, q[3])
        end
    end
    k == nnode || error("JeGeom: MSH 4.1 node count mismatch ($k != $nnode).")

    # elements
    i = sec["\$Elements"] + 1
    eblocks, nelem = parse.(Int, split(strip(lines[i]))[1:2]); i += 1
    elems = Vector{NTuple{4,Any}}()
    Dc = 0
    unsupported_dim_max = -1
    for _ = 1:eblocks
        p = split(strip(lines[i])); i += 1
        edim, etag, etype, nb = parse.(Int, p[1:4])
        nn = _nnodes_of(etype)
        if nn == 0
            unsupported_dim_max = max(unsupported_dim_max, get(GMSH_DIM, etype, edim))
            for _ = 1:nb
                i += 1
            end
            continue
        end
        GMSH_DIM[etype] == edim ||
            error("JeGeom: element type $etype in a $edim-dim entity is inconsistent.")
        phys = get(ent_phys[edim+1], etag, 0)
        Dc = max(Dc, edim)
        for j = 1:nb
            q = split(strip(lines[i])); i += 1
            nodes = Int32[node_tag[parse(Int, q[1+k])] for k = 1:nn]
            push!(elems, (etype, edim, nodes, phys))
        end
    end

    cells = Vector{Vector{Int32}}()
    cell_tags = Int32[]
    cell_type = nothing
    for (etype, dim, nodes, tag) in elems
        if dim == Dc
            ct = gmsh_cell_type(etype)
            cell_type === nothing && (cell_type = ct)
            cell_type === ct || error("JeGeom: mixed cell types in one mesh are not supported.")
            push!(cells, nodes)
            push!(cell_tags, Int32(tag))
        end
    end

    point_tags, edge_tags, face_tags = _entity_tags(elems, Dc)

    unsupported_dim_max >= Dc &&
        error("JeGeom: the .msh contains an element type this reader cannot represent " *
              "in the highest dimension ($(Dc)D). Export linear elements.")

    return RawMesh(Dc, 3, cell_type, coords, cells, cell_tags,
                   point_tags, edge_tags, face_tags, tag_to_name)
end

# Physical tags of every entity dimension referenced by the elements. In 2D,
# dim-2 elements are the cells themselves (tagged as cells, not faces); the
# same is true of dim-3 elements in 3D.
function _entity_tags(elems, Dc)
    point_tags = Dict{Int32,Int32}()
    edge_tags  = Dict{Tuple{Int32,Int32},Int32}()
    face_tags  = Dict{Tuple,Int32}()
    for (etype, dim, nodes, tag) in elems
        tag > 0 || continue
        dim == Dc && continue
        if dim == 0
            point_tags[nodes[1]] = Int32(tag)
        elseif dim == 1
            edge_tags[_key2(nodes[1], nodes[2])] = Int32(tag)
        elseif dim == 2 && Dc == 3
            key = length(nodes) == 4 ? _key4(nodes...) : _key3(nodes...)
            face_tags[key] = Int32(tag)
        end
    end
    return point_tags, edge_tags, face_tags
end

#---------------------------------------------------------------------------------
# public entry point
#---------------------------------------------------------------------------------
"""
    read_gmsh(ctx, path; tag_to_name = raw.tag_to_name) -> MeshData

Read a gmsh file (MSH 2.2 / 4.1) on rank 0, broadcast the parsed mesh, and
build its topology (unique edges/faces, boundary, physical labels).
"""
function read_gmsh(ctx::Context, path::AbstractString)
    bytes = read_bcast(ctx, path)
    raw = root_bcast(ctx, () -> parse_gmsh(bytes))
    return mesh_data(raw)
end

function mesh_data(raw::RawMesh)
    nnode = size(raw.coords, 2)
    Dc = raw.Dc
    nper = Dc == 2 ? [nnode, 0, length(raw.cells)] : [nnode, 0, 0, length(raw.cells)]
    placeholder = FaceLabeling(nper; tag_to_name = raw.tag_to_name)
    mesh0 = Mesh(raw.coords, ConnTable(raw.cells; T = Int32), raw.cell_type, placeholder)
    topo = build_topology(mesh0, raw.cell_type, raw.point_tags, raw.edge_tags,
                          raw.face_tags, raw.cell_tags;
                          tag_to_name = raw.tag_to_name)
    mesh = Mesh(raw.coords, ConnTable(raw.cells; T = Int32), raw.cell_type, topo.labels)
    return MeshData(mesh, topo)
end
