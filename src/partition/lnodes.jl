# Parallel Lobatto-point numbering through p4est lnodes, for the p4est backend.
# Local node ids 1:owned_count are owned here (global id = global_offset + i - 1);
# the remaining local ids are independent nodes owned elsewhere and carry
# explicit global ids. Hanging nodes point to the independent neighbour node.

export LNodesNumbering, lnodes_numbering, global_node_ids

struct LNodesNumbering{D}
    degree::Int
    vnodes::Int
    cells::Vector{Cell{D}}          # p4est local element order
    element_nodes::Matrix{Int32}    # vnodes × nelem, 1-based local node ids
    num_local_nodes::Int
    owned_count::Int
    global_offset::Int64
    nonlocal_nodes::Vector{Int64}
    face_code::Vector{Int16}
end

function global_node_ids(ln::LNodesNumbering)
    out = Vector{Int64}(undef, ln.num_local_nodes)
    for i = 1:ln.owned_count
        out[i] = ln.global_offset + (i - 1)
    end
    for j = 1:length(ln.nonlocal_nodes)
        out[ln.owned_count + j] = ln.nonlocal_nodes[j]
    end
    return out
end

function _p4_local_cells(F::P4estForest{2})
    pw = PointerWrapper(Ptr{P4est.p4est_t}(F.p4))
    arrp, nt, es = _p4est_tree_array(pw)
    cells = Cell{2}[]
    for i = 0:nt-1
        trp = Ptr{P4est.p4est_tree_t}(arrp) + i * es
        sa = unsafe_load(trp.quadrants)
        qs = unsafe_wrap(Array, Ptr{P4est.p4est_quadrant_t}(sa.array), sa.elem_count)
        for q in qs
            push!(cells, Cell{2}((q.x, q.y), Int32(i + 1), Int8(q.level)))
        end
    end
    return cells
end

function _p4_local_cells(F::P4estForest{3})
    pw = PointerWrapper(Ptr{P4est.p8est_t}(F.p4))
    arrp, nt, es = _p4est_tree_array(pw)
    cells = Cell{3}[]
    for i = 0:nt-1
        trp = Ptr{P4est.p8est_tree_t}(arrp) + i * es
        sa = unsafe_load(trp.quadrants)
        qs = unsafe_wrap(Array, Ptr{P4est.p8est_quadrant_t}(sa.array), sa.elem_count)
        for q in qs
            push!(cells, Cell{3}((q.x, q.y, q.z), Int32(i + 1), Int8(q.level)))
        end
    end
    return cells
end

function _read_lnodes(lnp, cells::Vector{Cell{D}}, ::Type{FC}) where {D,FC}
    pw = PointerWrapper(lnp)
    vnodes = Int(pw.vnodes[])
    ne = Int(pw.num_local_elements[])
    length(cells) == ne || error("JeGeom: lnodes: element count mismatch ($ne vs $(length(cells))).")
    en = pw.element_nodes
    element_nodes = Matrix{Int32}(undef, vnodes, ne)
    for e = 0:ne-1, k = 0:vnodes-1
        element_nodes[k+1, e+1] = Int32(unsafe_load(en, e * vnodes + k + 1) + 1)
    end
    nnl = Int(pw.num_local_nodes[])
    oc = Int(pw.owned_count[])
    go = Int64(pw.global_offset[])
    nonl = Vector{Int64}(undef, nnl - oc)
    pnl = pw.nonlocal_nodes
    for j = 1:(nnl - oc)
        nonl[j] = Int64(unsafe_load(pnl, j))
    end
    fc = pw.face_code
    face_code = Vector{Int16}(undef, ne)
    for e = 1:ne
        face_code[e] = Int16(unsafe_load(fc, e))
    end
    return LNodesNumbering{D}(Int(pw.degree[]), vnodes, cells, element_nodes,
                              nnl, oc, go, nonl, face_code)
end

function lnodes_numbering(F::P4estForest{2}, degree::Integer)
    degree >= 1 || error("JeGeom: lnodes degree must be >= 1.")
    p4 = Ptr{P4est.p4est_t}(F.p4)
    ghost = P4est.p4est_ghost_new(p4, P4est.P4EST_CONNECT_FACE)
    lnp = P4est.p4est_lnodes_new(p4, ghost, Cint(degree))
    try
        return _read_lnodes(lnp, _p4_local_cells(F), Int8)
    finally
        P4est.p4est_lnodes_destroy(lnp)
        P4est.p4est_ghost_destroy(ghost)
    end
end

function lnodes_numbering(F::P4estForest{3}, degree::Integer)
    degree >= 1 || error("JeGeom: lnodes degree must be >= 1.")
    p8 = Ptr{P4est.p8est_t}(F.p4)
    ghost = P4est.p8est_ghost_new(p8, P4est.P8EST_CONNECT_FACE)
    lnp = P4est.p8est_lnodes_new(p8, ghost, Cint(degree))
    try
        return _read_lnodes(lnp, _p4_local_cells(F), Int16)
    finally
        P4est.p8est_lnodes_destroy(lnp)
        P4est.p8est_ghost_destroy(ghost)
    end
end
