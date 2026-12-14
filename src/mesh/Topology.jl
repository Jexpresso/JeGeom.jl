# Topology: unique edges/faces, incidence, boundary and physical tags.
# Entities are keyed by their sorted node tuple; in 2D the (Dc-1)-faces are the edges.

export Topology, build_topology
export nedges, nfaces, nunique_faces, nboundary_faces
export edge_nodes, face_nodes, cell_edges, cell_faces, face_cells
export boundary_faces, face_tag, cell_tag

struct Topology{Dc}
    edges::ConnTable{Int32}            # unique edges, canonical (min,max)
    faces::ConnTable{Int32}            # unique (Dc-1)-faces, canonical sorted nodes
    cell_edges::ConnTable{Int32}       # cell -> unique edge ids (local order)
    cell_edge_orient::ConnTable{Int32} # +1 local == canonical, -1 reversed
    cell_faces::ConnTable{Int32}       # cell -> unique face ids (local order)
    face_cells::ConnTable{Int32}       # face -> incident cells (ascending)
    face_cell_local::ConnTable{Int32}  # face -> local face index per incident cell
    boundary::Vector{Int32}            # face ids with exactly one incident cell
    labels::FaceLabeling
end

nedges(t::Topology) = length(t.edges)
nfaces(t::Topology) = length(t.faces)
nunique_faces(t::Topology) = length(t.faces)
nboundary_faces(t::Topology) = length(t.boundary)

edge_nodes(t::Topology, i::Integer) = t.edges[i]
face_nodes(t::Topology, i::Integer) = t.faces[i]
cell_edges(t::Topology, i::Integer) = t.cell_edges[i]
cell_faces(t::Topology, i::Integer) = t.cell_faces[i]
face_cells(t::Topology, i::Integer) = t.face_cells[i]
boundary_faces(t::Topology) = t.boundary

face_tag(t::Topology{Dc}, i::Integer) where {Dc} = t.labels.d_to_dface_to_entity[Dc][i]
cell_tag(t::Topology{Dc}, i::Integer) where {Dc} = t.labels.d_to_dface_to_entity[Dc+1][i]

#---------------------------------------------------------------------------------
# key helpers: sorted node tuples
#---------------------------------------------------------------------------------
@inline _key2(a::Integer, b::Integer) = a < b ? (Int32(a), Int32(b)) : (Int32(b), Int32(a))
@inline function _key4(a, b, c, d)
    x = sort!(Int32[Int32(a), Int32(b), Int32(c), Int32(d)])
    return (x[1], x[2], x[3], x[4])
end
@inline function _key3(a, b, c)
    x = sort!(Int32[Int32(a), Int32(b), Int32(c)])
    return (x[1], x[2], x[3])
end

function _edge_cells(m::Mesh{Dc}, nedge_cells::Int) where {Dc}
    cells = [Int32[] for _ in 1:nedge_cells]
    localf = [Int8[] for _ in 1:nedge_cells]
    return cells, localf
end

function build_topology(m::Mesh{Dc}, CT,
                        point_tags::Dict{Int32,Int32},
                        edge_tags::Dict{Tuple{Int32,Int32},Int32},
                        face_tags::Dict{Tuple,Int32},
                        cell_tags::Vector{Int32};
                        tag_to_name::Vector{String} = String[]) where {Dc}
    nc = ncell(m)
    refe = reference_edges(CT)

    # ---- unique edges ----
    edge_of = Dict{Tuple{Int32,Int32},Int32}()
    edge_rows = Vector{Vector{Int32}}()
    cell_edge_ids = [Vector{Int32}(undef, length(refe)) for _ in 1:nc]
    cell_edge_orient = [Vector{Int8}(undef, length(refe)) for _ in 1:nc]
    for iel = 1:nc
        ids = m.cells[iel]
        for (le, (a, b)) in enumerate(refe)
            ia, ib = ids[a], ids[b]
            key = _key2(ia, ib)
            e = get(edge_of, key, Int32(0))
            if e == 0
                push!(edge_rows, Int32[key[1], key[2]])
                e = Int32(length(edge_rows))
                edge_of[key] = e
            end
            cell_edge_ids[iel][le] = e
            cell_edge_orient[iel][le] = (ia == key[1] && ib == key[2]) ? Int8(1) : Int8(-1)
        end
    end

    # ---- unique faces ----
    local_face_table = reference_faces(CT)
    nlf = length(local_face_table)
    if Dc == 2
        # faces are edges; local face index = local edge index
        face_rows = edge_rows
        face_of = edge_of
        cell_face_ids = cell_edge_ids
        face_cell_local_rows = cell_edge_orient
    else
        face_of = Dict{Tuple,Int32}()
        face_rows = Vector{Vector{Int32}}()
        cell_face_ids = [Vector{Int32}(undef, nlf) for _ in 1:nc]
        for iel = 1:nc
            ids = m.cells[iel]
            for (lf, fn) in enumerate(local_face_table)
                nodes = [Int32(ids[k]) for k in fn]
                key = length(nodes) == 4 ? _key4(nodes...) : _key3(nodes...)
                f = get(face_of, key, Int32(0))
                if f == 0
                    push!(face_rows, Int32[sort(nodes)...])
                    f = Int32(length(face_rows))
                    face_of[key] = f
                end
                cell_face_ids[iel][lf] = f
            end
        end
    end
    nface = length(face_rows)

    # ---- incidence: face -> cells ----
    # In 2D the faces are the edges, so a cell has `length(refe)` of them,
    # not the single (Dc-1)-face that `reference_faces` lists.
    nlf_face = Dc == 2 ? length(refe) : nlf
    face_cells_rows = [Int32[] for _ in 1:nface]
    face_local_rows = [Int32[] for _ in 1:nface]
    for iel = 1:nc
        for lf = 1:nlf_face
            f = cell_face_ids[iel][lf]
            push!(face_cells_rows[f], Int32(iel))
            push!(face_local_rows[f], Int32(lf))
        end
    end

    # ---- boundary (incidence) ----
    boundary = Int32[]
    for f = 1:nface
        length(face_cells_rows[f]) == 1 && push!(boundary, Int32(f))
    end
    sort!(boundary)

    # ---- labeling: every physical group in the file, per dimension ----
    if Dc == 2
        nper = [nnode(m), length(edge_rows), nc]
    else
        nper = [nnode(m), length(edge_rows), nface, nc]
    end
    labels = FaceLabeling(nper; tag_to_name = tag_to_name)

    function _put!(dim, entity, tag)
        tag > 0 || return
        labels.d_to_dface_to_entity[dim+1][entity] = tag
        while length(labels.tag_to_entities) < tag
            push!(labels.tag_to_entities, Int32[])
        end
        push!(labels.tag_to_entities[tag], Int32(entity))
    end

    for ip in keys(point_tags)
        _put!(0, ip, point_tags[ip])
    end
    for e = 1:length(edge_rows)
        row = edge_rows[e]
        t = get(edge_tags, _key2(row[1], row[2]), Int32(0))
        t > 0 && _put!(1, e, t)
    end
    if Dc == 3
        for f = 1:nface
            t = get(face_tags, ndims_key(face_rows[f]), Int32(0))
            t > 0 && _put!(2, f, t)
        end
    end
    for iel = 1:nc
        _put!(Dc, iel, cell_tags[iel])
    end

    return Topology{Dc}(
        ConnTable(edge_rows),
        ConnTable(face_rows),
        ConnTable(cell_edge_ids; T = Int32),
        ConnTable(cell_edge_orient; T = Int32),
        ConnTable(cell_face_ids; T = Int32),
        ConnTable(face_cells_rows; T = Int32),
        ConnTable(face_local_rows; T = Int32),
        boundary,
        labels,
    )
end

# canonical key for a stored face row, without allocating the sorted tuple again
ndims_key(row) = length(row) == 4 ? _key4(row...) : _key3(row...)
