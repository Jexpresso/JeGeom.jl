# p4est backend behind AbstractForest{D}. Leaves mirror the local p4est
# forest; geometry, numbering and periodic requirements stay in JeGeom.
# 2D first: tree connectivity comes from the coarse mesh, periodic seams are
# glued explicitly after p4est_connectivity_complete.

using P4est: P4est, PointerWrapper, p4est_connectivity_new,
             p4est_connectivity_complete, p4est_connectivity_is_valid,
             p4est_connectivity_destroy, p4est_new_ext, p4est_destroy,
             p4est_refine, p4est_coarsen, p4est_balance
import P4est

export P4estForest, destroy!, save_forest, load_forest, face_table
export local_cells, partition!, global_first_quadrant

struct _RootOrder
    tree_to_cell::Vector{Int32}
    cell_to_tree::Vector{Int32}
    _RootOrder(ids::Vector{Int32}) = new(ids, invperm(ids))
end

"""
    P4estForest(md, ctx; per=md.periodicity, level=0, scheme=:symmetric, tree_order=:morton)

Order root trees by their physical centroids, or use `tree_order=:input` for
file order. `Cell.tree` always indexes the original coarse mesh. Local storage
and global quadrant offsets follow the chosen tree order.
"""
mutable struct P4estForest{D,Dp,CT,TF} <: AbstractForest{D}
    p4::Ptr{Cvoid}
    conn::Ptr{Cvoid}
    md::MeshData{D,Dp,CT,TF}
    per::Union{Nothing,Periodicity}
    comm::MPI.Comm
    scheme::Symbol   # :symmetric (periodic faces stay conforming) or :ncf
    roots::_RootOrder
end

function _root_order(m::Mesh{D,Dp}, order::Symbol) where {D,Dp}
    n = ncell(m)
    order === :input && return _RootOrder(Int32.(1:n))
    order === :morton || throw(ArgumentError("unknown tree_order $order (:morton or :input)"))
    # Same bounding cube and 21-bit quantization as Jexpresso's level-zero partition.
    centers = zeros(Float64, 3, n)
    for i in 1:n
        ids = m.cells[i]
        for ip in ids, d in 1:Dp
            centers[d,i] += m.coords[d,ip]
        end
        @views centers[:,i] ./= length(ids)
    end
    lo = ntuple(d -> minimum(view(centers, d, :)), 3)
    extent = maximum(d -> maximum(view(centers, d, :)) - lo[d], 1:3)
    limit = (1 << 21) - 1
    scale = extent > 0 ? limit / extent : 0.0
    keys = Vector{UInt64}(undef, n)
    for i in 1:n
        xyz = ntuple(d -> UInt64(clamp(floor(Int, (centers[d,i]-lo[d])*scale), 0, limit)), 3)
        keys[i] = _morton3(xyz...)
    end
    # Equal keys retain the original coarse cell order.
    return _RootOrder(Int32.(sortperm(keys; alg = Base.Sort.MergeSort)))
end

# p4est saves connectivity attributes even when no quadrant data is saved.
const _ROOT_ATTR_V1 = Int32(0x4a470001)

function _store_roots!(conn, roots, set_attr!)
    ids = roots.tree_to_cell
    issorted(ids) && return
    set_attr!(conn, 2 * sizeof(Int32))
    ptr = reinterpret(Ptr{Int32}, unsafe_load(conn).tree_to_attr)
    attrs = unsafe_wrap(Array, ptr, (2, length(ids)))
    attrs[1,:] .= _ROOT_ATTR_V1
    attrs[2,:] .= ids
end

function _load_roots(conn, md, per, slots)
    cc = unsafe_load(conn)
    n = ncell(md.mesh)
    cc.num_trees == n || error("JeGeom: checkpoint root count differs from coarse mesh")
    if cc.tree_attr_bytes == 0
        roots = _root_order(md.mesh, :input)  # legacy forests
    else
        cc.tree_attr_bytes == 2 * sizeof(Int32) || error("JeGeom: unknown root attribute size")
        ptr = reinterpret(Ptr{Int32}, cc.tree_to_attr)
        attrs = unsafe_wrap(Array, ptr, (2, n))
        all(==(_ROOT_ATTR_V1), view(attrs, 1, :)) || error("JeGeom: unknown root attribute version")
        roots = _RootOrder(attrs[2,:])
    end
    qid, _, _ = _quotient_vertices(md, per)
    vertices = unsafe_wrap(Array, cc.tree_to_vertex, (length(slots), n))
    for (tree, id) in enumerate(roots.tree_to_cell), k in eachindex(slots)
        vertices[k,tree] == qid[md.mesh.cells[id][slots[k]]] - 1 ||
            error("JeGeom: checkpoint tree $tree does not match coarse cell $id")
    end
    return roots
end

#---------------------------------------------------------------------------------
# connectivity from the coarse mesh
#---------------------------------------------------------------------------------
# Identify periodic images of mesh vertices (quotient vertex ids). p4est's
# connectivity_complete then derives all tree neighbours, including periodic
# seams, from the shared quotient vertices.
function _quotient_vertices(md::MeshData{2,Dp,Quad4,TF},
                            per::Union{Nothing,Periodicity}) where {Dp,TF}
    m = md.mesh
    t = md.topology
    uf = _UnionFind(nnode(m))
    if per !== nothing
        for (ea, eb, same) in periodic_edge_pairs(m, t, per)
            a1, a2 = t.edges[ea][1], t.edges[ea][2]
            b1, b2 = t.edges[eb][1], t.edges[eb][2]
            if same
                _union!(uf, a1, b1)
                _union!(uf, a2, b2)
            else
                _union!(uf, a1, b2)
                _union!(uf, a2, b1)
            end
        end
    end
    return _compress_vertices(uf, nnode(m))
end

function _quotient_vertices(md::MeshData{3,Dp,Hex8,TF},
                            per::Union{Nothing,Periodicity}) where {Dp,TF}
    m = md.mesh
    t = md.topology
    uf = _UnionFind(nnode(m))
    if per !== nothing
        for pp in periodic_face_pairs(m, t, per)
            ca = t.face_cells[pp.face_a][1]
            cb = t.face_cells[pp.face_b][1]
            la = reference_faces(Hex8())[t.face_cell_local[pp.face_a][1]]
            lb = reference_faces(Hex8())[t.face_cell_local[pp.face_b][1]]
            perm = d4_corner_perm(pp.d4)
            for j = 1:4
                _union!(uf, m.cells[ca][la[j]], m.cells[cb][lb[perm[j]]])
            end
        end
    end
    return _compress_vertices(uf, nnode(m))
end

function _compress_vertices(uf::_UnionFind, nv::Integer)
    rootid = Dict{Int32,Int32}()
    qid = Vector{Int32}(undef, nv)
    rep = Int32[]
    for i = 1:nv
        r = _find!(uf, i)
        id = get(rootid, r, Int32(0))
        if id == 0
            push!(rep, Int32(i))
            id = Int32(length(rep))
            rootid[r] = id
        end
        qid[i] = id
    end
    return qid, length(rep), rep
end

function _p4_face_glue_2d(md::MeshData{2,Dp,Quad4,TF},
                           per::Union{Nothing,Periodicity}) where {Dp,TF}
    m = md.mesh
    nt = ncell(m)
    cf = coarse_faces(md, per)
    glue = Vector{Tuple{Int32,Int8,Int8}}(undef, 4 * nt)
    for iel = 1:nt, f = 0:3
        n = cf.conn.neighbor[iel, f+1]
        if n == 0
            glue[4*(iel-1)+f+1] = (Int32(iel - 1), Int8(f), Int8(0))
        else
            g = cf.conn.neighbor_face[iel, f+1] - 1
            o = cf.conn.flip[iel, f+1, 2] < 0 ? Int8(1) : Int8(0)
            glue[4*(iel-1)+f+1] = (Int32(n - 1), Int8(g), o)
        end
    end
    return glue
end

function _p8_orientation(f::Int, f2::Int, la, lb, perm)
    for oo = 0:3
        ok = true
        for j = 1:4
            cp = _OUR_SLOT_TO_P8[la[j]]
            cq = _OUR_SLOT_TO_P8[lb[perm[j]]]
            if P4est.p8est_connectivity_face_neighbor_corner(cp, f, f2, oo) != cq
                ok = false
                break
            end
        end
        ok && return Int8(oo)
    end
    error("JeGeom: 3D face gluing is not a cube rotation.")
end

function _p4_face_glue_3d(md::MeshData{3,Dp,Hex8,TF},
                          per::Union{Nothing,Periodicity}) where {Dp,TF}
    m = md.mesh
    t = md.topology
    nt = ncell(m)
    glue = Vector{Tuple{Int32,Int8,Int8}}(undef, 6 * nt)
    for iel = 1:nt, lf = 1:6
        f = _LF_TO_P8F[lf]
        fa = t.cell_faces[iel][lf]
        cells = t.face_cells[fa]
        if length(cells) == 2
            other = cells[1] == iel ? cells[2] : cells[1]
            k = cells[1] == other ? 1 : 2
            lf2 = t.face_cell_local[fa][k]
            f2 = _LF_TO_P8F[lf2]
            s1 = reference_faces(Hex8())[lf]
            s2 = reference_faces(Hex8())[lf2]
            na = ntuple(j -> m.cells[iel][s1[j]], 4)
            nb = ntuple(j -> m.cells[other][s2[j]], 4)
            perm = ntuple(j -> findfirst(kk -> nb[kk] == na[j], 1:4), 4)
            o = _p8_orientation(f, f2, s1, s2, perm)
            glue[6*(iel-1)+f+1] = (Int32(other - 1), Int8(f2), o)
        else
            glue[6*(iel-1)+f+1] = (Int32(iel - 1), Int8(f), Int8(0))
        end
    end
    if per !== nothing
        for pp in periodic_face_pairs(m, t, per)
            ca = Int(t.face_cells[pp.face_a][1])
            cb = Int(t.face_cells[pp.face_b][1])
            lfa = Int(t.face_cell_local[pp.face_a][1])
            lfb = Int(t.face_cell_local[pp.face_b][1])
            fA = _LF_TO_P8F[lfa]
            fB = _LF_TO_P8F[lfb]
            la = reference_faces(Hex8())[lfa]
            lb = reference_faces(Hex8())[lfb]
            perm = d4_corner_perm(pp.d4)
            o = _p8_orientation(fA, fB, la, lb, perm)
            glue[6*(ca-1)+fA+1] = (Int32(cb - 1), Int8(fB), o)
            glue[6*(cb-1)+fB+1] = (Int32(ca - 1), Int8(fA), o)
        end
    end
    return glue
end

const _P4_TO_OUR_SLOT = (1, 2, 4, 3)

function _p4est_connectivity_2d(md::MeshData{2,Dp,Quad4,TF},
                                per::Union{Nothing,Periodicity}, roots::_RootOrder) where {Dp,TF}
    m = md.mesh
    nt = ncell(m)
    qid, nq, rep = _quotient_vertices(md, per)
    conn = p4est_connectivity_new(nq, nt, 0, 0)
    pw = PointerWrapper(conn)
    V = unsafe_wrap(Array, pw.vertices, (3, nq))
    fill!(V, 0.0)
    for qi = 1:nq
        ip = rep[qi]
        V[1, qi] = m.coords[1, ip]
        V[2, qi] = m.coords[2, ip]
        Dp >= 3 && (V[3, qi] = m.coords[3, ip])
    end
    # p4est 2D corner order is x + 2y, our Quad4 order is cyclic
    TTV = unsafe_wrap(Array, pw.tree_to_vertex, (4, nt))
    for (tree, id) in enumerate(roots.tree_to_cell), k = 1:4
        TTV[k, tree] = qid[m.cells[id][_P4_TO_OUR_SLOT[k]]] - 1
    end
    # Boundary faces initially reference themselves.
    TTT = unsafe_wrap(Array, pw.tree_to_tree, (4, nt))
    TTF = unsafe_wrap(Array, pw.tree_to_face, (4, nt))
    for iel = 1:nt, f = 1:4
        TTT[f, iel] = iel - 1
        TTF[f, iel] = f - 1
    end
    p4est_connectivity_complete(conn)

    # Face glues are taken from the mesh itself (exact for interior and
    # periodic seams); complete() provides the corner/edge incidence.
    glue = _p4_face_glue_2d(md, per)
    pw = PointerWrapper(conn)
    TTT = unsafe_wrap(Array, pw.tree_to_tree, (4, nt))
    TTF = unsafe_wrap(Array, pw.tree_to_face, (4, nt))
    for (tree, id) in enumerate(roots.tree_to_cell), f = 1:4
        n, nf, o = glue[4*(id-1)+f]
        TTT[f, tree] = roots.cell_to_tree[n + 1] - 1
        TTF[f, tree] = Int(nf) + 4 * Int(o)
    end
    _store_roots!(conn, roots, P4est.p4est_connectivity_set_attr)
    return conn
end

function P4estForest(md::MeshData{2,Dp,Quad4,TF}, ctx::Context;
                     per::Union{Nothing,Periodicity} = md.periodicity,
                     level::Integer = 0, scheme::Symbol = :symmetric,
                     tree_order::Symbol = :morton) where {Dp,TF}
    P4est.init(C_NULL, P4est.SC_LP_ERROR)
    scheme in (:symmetric, :ncf) ||
        error("JeGeom: unknown periodic scheme $scheme (:symmetric or :ncf).")
    roots = _root_order(md.mesh, tree_order)
    conn = _p4est_connectivity_2d(md, per, roots)
    p4est_connectivity_is_valid(conn) == 1 ||
        error("JeGeom: p4est connectivity is not valid.")
    p4 = p4est_new_ext(comm(ctx), conn, 0, level, true, 0, C_NULL, C_NULL)
    F = P4estForest{2,Dp,Quad4,TF}(Ptr{Cvoid}(p4), Ptr{Cvoid}(conn), md, per,
                                   comm(ctx), scheme, roots)
    finalizer(_finalize_p4est!, F)
    return F
end

function _finalize_p4est!(F::P4estForest{2})
    F.p4 == C_NULL && return nothing
    p4est_destroy(Ptr{P4est.p4est_t}(F.p4))
    p4est_connectivity_destroy(Ptr{P4est.p4est_connectivity_t}(F.conn))
    F.p4 = C_NULL
    F.conn = C_NULL
    return nothing
end

destroy!(F::P4estForest) = _finalize_p4est!(F)

function _p8est_connectivity_3d(md::MeshData{3,Dp,Hex8,TF},
                                per::Union{Nothing,Periodicity}, roots::_RootOrder) where {Dp,TF}
    m = md.mesh
    nt = ncell(m)
    qid, nq, rep = _quotient_vertices(md, per)
    conn = P4est.p8est_connectivity_new(nq, nt, 0, 0, 0, 0)
    pw = PointerWrapper(conn)
    V = unsafe_wrap(Array, pw.vertices, (3, nq))
    for qi = 1:nq, d = 1:3
        V[d, qi] = m.coords[d, rep[qi]]
    end
    TTV = unsafe_wrap(Array, pw.tree_to_vertex, (8, nt))
    for (tree, id) in enumerate(roots.tree_to_cell), k = 1:8
        TTV[k, tree] = qid[m.cells[id][_P8_TO_OUR_SLOT[k]]] - 1
    end
    # Boundary faces initially reference themselves.
    TTT = unsafe_wrap(Array, pw.tree_to_tree, (6, nt))
    TTF = unsafe_wrap(Array, pw.tree_to_face, (6, nt))
    for iel = 1:nt, f = 1:6
        TTT[f, iel] = iel - 1
        TTF[f, iel] = f - 1
    end
    P4est.p8est_connectivity_complete(conn)

    # Exact face glues from the mesh (periodic seams included).
    glue = _p4_face_glue_3d(md, per)
    pw = PointerWrapper(conn)
    TTT = unsafe_wrap(Array, pw.tree_to_tree, (6, nt))
    TTF = unsafe_wrap(Array, pw.tree_to_face, (6, nt))
    for (tree, id) in enumerate(roots.tree_to_cell), f = 1:6
        n, nf, o = glue[6*(id-1)+f]
        TTT[f, tree] = roots.cell_to_tree[n + 1] - 1
        TTF[f, tree] = Int(nf) + 6 * Int(o)
    end
    _store_roots!(conn, roots, P4est.p8est_connectivity_set_attr)
    return conn
end

#---------------------------------------------------------------------------------
# leaves
#---------------------------------------------------------------------------------
function _p4est_tree_array(pw)
    t = pw.trees
    return pointer(t.array), Int(t.elem_count[]), Int(t.elem_size[])
end

forest_leaves(F::P4estForest) = sort!(_p4_local_cells(F); by = cell_key)

nleaves(F::P4estForest) = Int(PointerWrapper(Ptr{P4est.p4est_t}(F.p4)).local_num_quadrants[])

# Local p4est storage order (tree order, then quadrant order). This is the
# order of the global quadrant indices from global_first_quadrant.
function _p4_local_cells(F::P4estForest{2})
    pw = PointerWrapper(Ptr{P4est.p4est_t}(F.p4))
    arrp, nt, es = _p4est_tree_array(pw)
    cells = Cell{2}[]
    for i = 0:nt-1
        trp = Ptr{P4est.p4est_tree_t}(arrp) + i * es
        sa = unsafe_load(trp.quadrants)
        qs = unsafe_wrap(Array, Ptr{P4est.p4est_quadrant_t}(sa.array), sa.elem_count)
        for q in qs
            push!(cells, Cell{2}((q.x, q.y), F.roots.tree_to_cell[i + 1], Int8(q.level)))
        end
    end
    return cells
end

local_cells(F::P4estForest{2}) = _p4_local_cells(F)

function global_first_quadrant(F::P4estForest{2})
    pw = PointerWrapper(Ptr{P4est.p4est_t}(F.p4))
    np = Int(pw.mpisize[])
    return copy(unsafe_wrap(Array, pw.global_first_quadrant, np + 1))
end

function partition!(F::P4estForest{2}; allow_coarsening::Bool = false)
    P4est.p4est_partition(Ptr{P4est.p4est_t}(F.p4), Cint(allow_coarsening), C_NULL)
    return F
end

#---------------------------------------------------------------------------------
# adaptation
#---------------------------------------------------------------------------------
const _P4_MARKS_2D = Ref{Set{Tuple{Int,Int,Int32,Int32}}}()
const _P4_COARSEN_2D = Ref{Set{Tuple{Int,Int,Int32,Int32}}}()

function _p4_refine_cb_2d(p, tree, q)
    key = (Int(tree), Int(unsafe_load(q.level)),
           unsafe_load(q.x), unsafe_load(q.y))
    return Cint(key in _P4_MARKS_2D[] ? 1 : 0)
end

function _p4_coarsen_cb_2d(p, tree, qs)
    q0 = unsafe_load(qs)
    x = unsafe_load(q0.x)
    y = unsafe_load(q0.y)
    h = Int32(1) << (max_forest_level - Int(unsafe_load(q0.level)))
    parent = (x & ~h, y & ~h)
    key = (Int(tree), Int(unsafe_load(q0.level)) - 1, parent[1], parent[2])
    return Cint(key in _P4_COARSEN_2D[] ? 1 : 0)
end

# p4est tree indices are 0-based, our cells 1-based.
_p4_key(F, c::Cell{2}) = (Int(F.roots.cell_to_tree[c.tree]) - 1, Int(c.level), c.x[1], c.x[2])

"""
    refine!(F::P4estForest, cells; periodic = true) -> Vector{CellRelation}

Refine the marked leaves. With `periodic`, the periodic partner closure is
applied first (using the coarse periodic glues), so periodic faces stay
conforming.
"""
function refine!(F::P4estForest{2}, cells::AbstractVector{Cell{2}};
                 periodic::Bool = true)
    current = Set(_p4_key(F, c) for c in forest_leaves(F))
    targets = Set(_p4_key(F, c) for c in cells)
    for k in targets
        k in current || error("JeGeom: refine!: not a leaf: $k")
    end
    if periodic && F.per !== nothing && F.scheme === :symmetric
        expanded = _periodic_leaf_closure(F, Set(cells))
        targets = Set(_p4_key(F, c) for c in expanded if _p4_key(F, c) in current)
    end
    _P4_MARKS_2D[] = targets
    try
        p4est_refine(Ptr{P4est.p4est_t}(F.p4), 0,
                     @cfunction(_p4_refine_cb_2d, Cint,
                                (Ptr{P4est.p4est_t}, P4est.p4est_topidx_t,
                                 Ptr{P4est.p4est_quadrant_t})), C_NULL)
    finally
        _P4_MARKS_2D[] = Set{Tuple{Int,Int,Int32,Int32}}()
    end
    rel = CellRelation[]
    for c in sort!(collect(cells); by = cell_key)
        for ch in cell_children(c)
            push!(rel, CellRelation(:refined, ch, [c]))
        end
    end
    return rel
end

function coarsen!(F::P4estForest{2}, cells::AbstractVector{Cell{2}};
                  periodic::Bool = true)
    current = Set(_p4_key(F, c) for c in forest_leaves(F))
    parents = Set{Tuple{Int,Int,Int32,Int32}}()
    for c in cells
        (_p4_key(F, c) in current) || error("JeGeom: coarsen!: not a leaf: $c")
        p = cell_parent(c)
        push!(parents, _p4_key(F, p))
    end
    if periodic && F.per !== nothing && F.scheme === :symmetric
        expanded = _coarsen_leaf_closure_p4(F, Set(cells))
        parents = Set(_p4_key(F, cell_parent(c)) for c in expanded
                      if c.level > 0 && _p4_key(F, c) in current)
    end
    _P4_COARSEN_2D[] = parents
    try
        p4est_coarsen(Ptr{P4est.p4est_t}(F.p4), 0,
                      @cfunction(_p4_coarsen_cb_2d, Cint,
                                 (Ptr{P4est.p4est_t}, P4est.p4est_topidx_t,
                                  Ptr{Ptr{P4est.p4est_quadrant_t}})), C_NULL)
    finally
        _P4_COARSEN_2D[] = Set{Tuple{Int,Int,Int32,Int32}}()
    end
    return CellRelation[]
end

function balance!(F::P4estForest{2}; max_rounds::Integer = 30, connect::Symbol = :face)
    rounds = 0
    conn = connect === :full ? P4est.P4EST_CONNECT_FULL : P4est.P4EST_CONNECT_FACE
    while true
        p4est_balance(Ptr{P4est.p4est_t}(F.p4), conn, C_NULL)
        marks = F.scheme === :symmetric ? _periodic_level_marks(F) : Cell{2}[]
        isempty(marks) && return rounds
        rounds >= max_rounds &&
            error("JeGeom: balance!: no convergence after $max_rounds rounds.")
        refine!(F, marks; periodic = false)
        rounds += 1
    end
end

#---------------------------------------------------------------------------------
# geometry / output
#---------------------------------------------------------------------------------
function forest_mesh(F::P4estForest{2})
    Fv = forest_from_cells(F.md, F.per, forest_leaves(F); scheme = F.scheme)
    return forest_mesh(Fv)
end

#---------------------------------------------------------------------------------
# 3D (p8est)
#---------------------------------------------------------------------------------
# Local Hex8 face (reference_faces order) -> p8est face; our 1-based corner slot
# -> p8est corner index (0-based, p8est order is x + 2y + 4z).
const _LF_TO_P8F = (4, 2, 1, 3, 0, 5)
const _P8F_TO_LF = (5, 3, 2, 4, 1, 6)
const _OUR_SLOT_TO_P8 = (0, 1, 3, 2, 4, 5, 7, 6)
const _P8_TO_OUR_SLOT = (1, 2, 4, 3, 5, 6, 8, 7)

function P4estForest(md::MeshData{3,Dp,Hex8,TF}, ctx::Context;
                     per::Union{Nothing,Periodicity} = md.periodicity,
                     level::Integer = 0, scheme::Symbol = :symmetric,
                     tree_order::Symbol = :morton) where {Dp,TF}
    P4est.init(C_NULL, P4est.SC_LP_ERROR)
    scheme in (:symmetric, :ncf) ||
        error("JeGeom: unknown periodic scheme $scheme (:symmetric or :ncf).")
    roots = _root_order(md.mesh, tree_order)
    conn = _p8est_connectivity_3d(md, per, roots)
    P4est.p8est_connectivity_is_valid(conn) == 1 ||
        error("JeGeom: p8est connectivity is not valid.")
    p8 = P4est.p8est_new_ext(comm(ctx), conn, 0, level, true, 0, C_NULL, C_NULL)
    F = P4estForest{3,Dp,Hex8,TF}(Ptr{Cvoid}(p8), Ptr{Cvoid}(conn), md, per,
                                  comm(ctx), scheme, roots)
    finalizer(_finalize_p4est!, F)
    return F
end

function _finalize_p4est!(F::P4estForest{3})
    F.p4 == C_NULL && return nothing
    P4est.p8est_destroy(Ptr{P4est.p8est_t}(F.p4))
    P4est.p8est_connectivity_destroy(Ptr{P4est.p8est_connectivity_t}(F.conn))
    F.p4 = C_NULL
    F.conn = C_NULL
    return nothing
end

nleaves(F::P4estForest{3}) =
    Int(PointerWrapper(Ptr{P4est.p8est_t}(F.p4)).local_num_quadrants[])

function _p4_local_cells(F::P4estForest{3})
    pw = PointerWrapper(Ptr{P4est.p8est_t}(F.p4))
    arrp, nt, es = _p4est_tree_array(pw)
    cells = Cell{3}[]
    for i = 0:nt-1
        trp = Ptr{P4est.p8est_tree_t}(arrp) + i * es
        sa = unsafe_load(trp.quadrants)
        qs = unsafe_wrap(Array, Ptr{P4est.p8est_quadrant_t}(sa.array), sa.elem_count)
        for q in qs
            push!(cells, Cell{3}((q.x, q.y, q.z), F.roots.tree_to_cell[i + 1], Int8(q.level)))
        end
    end
    return cells
end

local_cells(F::P4estForest{3}) = _p4_local_cells(F)

function global_first_quadrant(F::P4estForest{3})
    pw = PointerWrapper(Ptr{P4est.p8est_t}(F.p4))
    np = Int(pw.mpisize[])
    return copy(unsafe_wrap(Array, pw.global_first_quadrant, np + 1))
end

function partition!(F::P4estForest{3}; allow_coarsening::Bool = false)
    P4est.p8est_partition(Ptr{P4est.p8est_t}(F.p4), Cint(allow_coarsening), C_NULL)
    return F
end

const _P4_MARKS_3D = Ref{Set{Tuple{Int,Int,Int32,Int32,Int32}}}()
const _P4_COARSEN_3D = Ref{Set{Tuple{Int,Int,Int32,Int32,Int32}}}()

function _p4_refine_cb_3d(p, tree, q)
    key = (Int(tree), Int(unsafe_load(q.level)),
           unsafe_load(q.x), unsafe_load(q.y), unsafe_load(q.z))
    return Cint(key in _P4_MARKS_3D[] ? 1 : 0)
end

function _p4_coarsen_cb_3d(p, tree, qs)
    q0 = unsafe_load(qs)
    lv = Int(unsafe_load(q0.level))
    h = Int32(1) << (max_forest_level - lv)
    x = unsafe_load(q0.x); y = unsafe_load(q0.y); z = unsafe_load(q0.z)
    key = (Int(tree), lv - 1, x & ~h, y & ~h, z & ~h)
    return Cint(key in _P4_COARSEN_3D[] ? 1 : 0)
end

_p4_key(F, c::Cell{3}) = (Int(F.roots.cell_to_tree[c.tree]) - 1, Int(c.level), c.x[1], c.x[2], c.x[3])

function refine!(F::P4estForest{3}, cells::AbstractVector{Cell{3}};
                 periodic::Bool = true)
    current = Set(_p4_key(F, c) for c in forest_leaves(F))
    targets = Set(_p4_key(F, c) for c in cells)
    for k in targets
        k in current || error("JeGeom: refine!: not a leaf: $k")
    end
    if periodic && F.per !== nothing && F.scheme === :symmetric
        expanded = _periodic_leaf_closure(F, Set(cells))
        targets = Set(_p4_key(F, c) for c in expanded if _p4_key(F, c) in current)
    end
    _P4_MARKS_3D[] = targets
    try
        P4est.p8est_refine(Ptr{P4est.p8est_t}(F.p4), 0,
                           @cfunction(_p4_refine_cb_3d, Cint,
                                      (Ptr{P4est.p8est_t}, P4est.p4est_topidx_t,
                                       Ptr{P4est.p8est_quadrant_t})), C_NULL)
    finally
        _P4_MARKS_3D[] = Set{Tuple{Int,Int,Int32,Int32,Int32}}()
    end
    rel = CellRelation[]
    for c in sort!(collect(cells); by = cell_key)
        for ch in cell_children(c)
            push!(rel, CellRelation(:refined, ch, [c]))
        end
    end
    return rel
end

function coarsen!(F::P4estForest{3}, cells::AbstractVector{Cell{3}};
                  periodic::Bool = true)
    current = Set(_p4_key(F, c) for c in forest_leaves(F))
    parents = Set{Tuple{Int,Int,Int32,Int32,Int32}}()
    for c in cells
        (_p4_key(F, c) in current) || error("JeGeom: coarsen!: not a leaf: $c")
        push!(parents, _p4_key(F, cell_parent(c)))
    end
    if periodic && F.per !== nothing && F.scheme === :symmetric
        expanded = _coarsen_leaf_closure_p4(F, Set(cells))
        parents = Set(_p4_key(F, cell_parent(c)) for c in expanded
                      if c.level > 0 && _p4_key(F, c) in current)
    end
    _P4_COARSEN_3D[] = parents
    try
        P4est.p8est_coarsen(Ptr{P4est.p8est_t}(F.p4), 0,
                            @cfunction(_p4_coarsen_cb_3d, Cint,
                                       (Ptr{P4est.p8est_t}, P4est.p4est_topidx_t,
                                        Ptr{Ptr{P4est.p8est_quadrant_t}})), C_NULL)
    finally
        _P4_COARSEN_3D[] = Set{Tuple{Int,Int,Int32,Int32,Int32}}()
    end
    return CellRelation[]
end

function balance!(F::P4estForest{3}; max_rounds::Integer = 30, connect::Symbol = :face)
    rounds = 0
    conn = connect === :full ? P4est.P8EST_CONNECT_FULL : P4est.P8EST_CONNECT_FACE
    while true
        P4est.p8est_balance(Ptr{P4est.p8est_t}(F.p4), conn, C_NULL)
        marks = F.scheme === :symmetric ? _periodic_level_marks(F) : Cell{3}[]
        isempty(marks) && return rounds
        rounds >= max_rounds &&
            error("JeGeom: balance!: no convergence after $max_rounds rounds.")
        refine!(F, marks; periodic = false)
        rounds += 1
    end
end

function _hex_leaf_coords(F::P4estForest{3,Dp,Hex8,TF}, c::Cell{3}) where {Dp,TF}
    m = F.md.mesh
    ids = m.cells[c.tree]
    p = ntuple(k -> ntuple(d -> Float64(m.coords[d, ids[k]]), Dp), 8)
    h = Float64(cell_length(c.level))
    u0 = Float64(c.x[1]) / _LMAX; v0 = Float64(c.x[2]) / _LMAX; w0 = Float64(c.x[3]) / _LMAX
    u1 = (Float64(c.x[1]) + h) / _LMAX
    v1 = (Float64(c.x[2]) + h) / _LMAX
    w1 = (Float64(c.x[3]) + h) / _LMAX
    out = Matrix{TF}(undef, Dp, 8)
    for slot = 1:8
        ijk = _hex_corner_ijk(slot, 2)
        u = ijk[1] == 1 ? u0 : u1
        v = ijk[2] == 1 ? v0 : v1
        w = ijk[3] == 1 ? w0 : w1
        for d = 1:Dp
            out[d, slot] = TF((1-u)*(1-v)*(1-w)*p[1][d] + u*(1-v)*(1-w)*p[2][d] +
                              u*v*(1-w)*p[3][d] + (1-u)*v*(1-w)*p[4][d] +
                              (1-u)*(1-v)*w*p[5][d] + u*(1-v)*w*p[6][d] +
                              u*v*w*p[7][d] + (1-u)*v*w*p[8][d])
        end
    end
    return out
end

function forest_mesh(F::P4estForest{3,Dp,Hex8,TF}) where {Dp,TF}
    md = F.md
    m = md.mesh
    t = md.topology
    ncoarse = ncell(m)
    cell_tags = [m.labels.d_to_dface_to_entity[4][iel] for iel = 1:ncoarse]
    verts = Vector{NTuple{Dp,Float64}}()
    dict = Dict{NTuple{Dp,Float64},Int32}()
    cells = Vector{Vector{Int32}}()
    tags = Int32[]
    face_tags = Dict{Tuple,Int32}()
    for c in forest_leaves(F)
        cc = _hex_leaf_coords(F, c)
        ids = ntuple(k -> _push_vertex!(verts, dict,
                                        ntuple(d -> cc[d, k], Dp)), 8)
        push!(cells, Int32[ids...])
        push!(tags, cell_tags[c.tree])
        for f = 0:5
            d = f >> 1
            s = f & 1
            h = Int32(cell_length(c.level))
            fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
            (fixed == 0 || fixed == Int32(_LMAX)) || continue
            lf = _P8F_TO_LF[f+1]
            tg = face_tag(t, t.cell_faces[c.tree][lf])
            tg > 0 || continue
            slots = reference_faces(Hex8())[lf]
            key = Tuple(sort(Int32[ids[s] for s in slots]))
            face_tags[key] = tg
        end
    end
    coords = Matrix{TF}(undef, Dp, length(verts))
    for (i, p) in enumerate(verts), d = 1:Dp
        coords[d, i] = TF(p[d])
    end
    raw = RawMesh(3, Dp, Hex8(), coords, cells, tags, Dict{Int32,Int32}(),
                  Dict{Tuple{Int32,Int32},Int32}(), face_tags,
                  m.labels.tag_to_name)
    return mesh_data(raw)
end

#---------------------------------------------------------------------------------
# face neighbours from the p4est mesh data (2D and 3D)
#---------------------------------------------------------------------------------
_tangent_axes(d, D) = D == 2 ? (1 - d,) : d == 0 ? (1, 2) : d == 1 ? (0, 2) : (0, 1)
_p8_corner_map(::Val{2}, c, f, nf, o) =
    Int(P4est.LibP4est.p4est_connectivity_face_neighbor_corner(Cint(c), Cint(f), Cint(nf), Cint(o)))
_p8_corner_map(::Val{3}, c, f, nf, o) =
    Int(P4est.LibP4est.p8est_connectivity_face_neighbor_corner(Cint(c), Cint(f), Cint(nf), Cint(o)))

# Affine map between the tangent coordinates of tree faces f and nf under the
# connectivity orientation o: v = M u + b. Fitted from the p4est corner map.
function _tree_face_affine(::Val{2}, f::Int, nf::Int, o::Int)
    d = f >> 1; s = f & 1
    dn = nf >> 1
    ta = 1 - d; tb = 1 - dn
    vs = zeros(2)
    for b = 0:1
        c = (s << d) | (b << ta)
        c2 = _p8_corner_map(Val(2), c, f, nf, o)
        vs[b+1] = ((c2 >> tb) & 1) == 1 ? 1.0 : -1.0
    end
    return reshape([(vs[2] - vs[1]) / 2], 1, 1), [(vs[1] + vs[2]) / 2]
end

function _tree_face_affine(::Val{3}, f::Int, nf::Int, o::Int)
    d = f >> 1; s = f & 1
    dn = nf >> 1
    ta = _tangent_axes(d, 3)
    tb = _tangent_axes(dn, 3)
    vmap = Dict{NTuple{2,Int},NTuple{2,Float64}}()
    for bu = 0:1, bv = 0:1
        c = (s << d) | (bu << ta[1]) | (bv << ta[2])
        c2 = _p8_corner_map(Val(3), c, f, nf, o)
        v1 = ((c2 >> tb[1]) & 1) == 1 ? 1.0 : -1.0
        v2 = ((c2 >> tb[2]) & 1) == 1 ? 1.0 : -1.0
        vmap[(bu, bv)] = (v1, v2)
    end
    v00 = vmap[(0, 0)]; v10 = vmap[(1, 0)]; v01 = vmap[(0, 1)]; v11 = vmap[(1, 1)]
    M = [(v10[1] - v00[1]) / 2  (v01[1] - v00[1]) / 2;
         (v10[2] - v00[2]) / 2  (v01[2] - v00[2]) / 2]
    bv = [v00[1] + M[1, 1] + M[1, 2], v00[2] + M[2, 1] + M[2, 2]]
    vp = M * [1.0, 1.0] + bv
    (abs(vp[1] - v11[1]) < 1e-12 && abs(vp[2] - v11[2]) < 1e-12) ||
        error("JeGeom: tree face corner map is not affine.")
    return M, bv
end

# FaceNeighbor from the reference coordinates of leaf c on face cf to leaf nb
# on face nf, given the tree-face tangent map (M, bv).
function _leaf_face_neighbor(c::Cell{D}, cf::Int, nb::Cell{D}, nf::Int,
                             M, bv, owner::Int32 = Int32(0), gid::Int64 = Int64(0)) where {D}
    d = cf >> 1; s = cf & 1
    dn = nf >> 1
    ta = _tangent_axes(d, D)
    tb = _tangent_axes(dn, D)
    L = Float64(_LMAX)
    hA = Float64(cell_length(c.level))
    hB = Float64(cell_length(nb.level))
    aA = [2.0 * Float64(c.x[ta[i]+1]) / L - 1.0 for i in 1:D-1]
    aB = [2.0 * Float64(nb.x[tb[i]+1]) / L - 1.0 for i in 1:D-1]
    hAn = 2.0 * hA / L
    hBn = 2.0 * hB / L
    C = (hA / hB) .* M
    c0 = (2.0 / hBn) .* (M * (aA .+ hAn / 2) .+ bv .- aB) .- 1.0
    perm = ntuple(_ -> Int8(0), D)
    scale = ntuple(_ -> 0.0, D)
    shift = ntuple(_ -> 0.0, D)
    perm = Base.setindex(perm, Int8(dn + 1), d + 1)
    scale = Base.setindex(scale, -1.0, d + 1)
    for i = 1:D-1
        rbest = 0
        best = 0.0
        for rr = 1:D-1
            if abs(C[rr, i]) > abs(best)
                best = C[rr, i]
                rbest = rr
            end
        end
        abs(best) > 1e-12 || error("JeGeom: degenerate face transform.")
        perm = Base.setindex(perm, Int8(tb[rbest] + 1), ta[i] + 1)
        scale = Base.setindex(scale, best, ta[i] + 1)
        shift = Base.setindex(shift, c0[rbest], ta[i] + 1)
    end
    σ = s == 1 ? 1.0 : -1.0
    lo = Base.setindex(ntuple(_ -> 0.0, D), σ, d + 1)
    hi = lo
    if D == 2
        Minv = 1.0 / M[1, 1]
        ξs = [(Minv * (v - bv[1]) - (aA[1] + hAn / 2)) / (hAn / 2)
              for v in (aB[1], aB[1] + hBn)]
        lo = Base.setindex(lo, clamp(min(ξs[1], ξs[2]), -1.0, 1.0), ta[1] + 1)
        hi = Base.setindex(hi, clamp(max(ξs[1], ξs[2]), -1.0, 1.0), ta[1] + 1)
    else
        det = M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]
        abs(det) > 1e-12 || error("JeGeom: singular face transform.")
        ξs1 = Float64[]
        ξs2 = Float64[]
        for v1 in (aB[1], aB[1] + hBn), v2 in (aB[2], aB[2] + hBn)
            w1 = v1 - bv[1]; w2 = v2 - bv[2]
            u1 = (M[2, 2] * w1 - M[1, 2] * w2) / det
            u2 = (-M[2, 1] * w1 + M[1, 1] * w2) / det
            push!(ξs1, (u1 - (aA[1] + hAn / 2)) / (hAn / 2))
            push!(ξs2, (u2 - (aA[2] + hAn / 2)) / (hAn / 2))
        end
        lo = Base.setindex(lo, clamp(minimum(ξs1), -1.0, 1.0), ta[1] + 1)
        hi = Base.setindex(hi, clamp(maximum(ξs1), -1.0, 1.0), ta[1] + 1)
        lo = Base.setindex(lo, clamp(minimum(ξs2), -1.0, 1.0), ta[2] + 1)
        hi = Base.setindex(hi, clamp(maximum(ξs2), -1.0, 1.0), ta[2] + 1)
    end
    return FaceNeighbor{D}(nb.tree, Int8(nf), nb.level, perm, lo, hi, scale, shift,
                           owner, gid)
end

function _p4_tree_map_2d(F::P4estForest{2}, c::Cell{2}, f::Int, nf_mesh::Int)
    d = f >> 1
    s = f & 1
    h = Int32(cell_length(c.level))
    fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
    if fixed != 0 && fixed != Int32(_LMAX)
        return Matrix{Float64}(I, 1, 1), zeros(1)   # internal to the tree
    end
    cw = PointerWrapper(Ptr{P4est.p4est_connectivity_t}(F.conn))
    nt = Int(cw.num_trees[])
    TTF = unsafe_wrap(Array, cw.tree_to_face, (4, nt))
    treeA = F.roots.cell_to_tree[c.tree]
    code = Int(TTF[f+1, treeA])
    nf_tree = code % 4
    o = code ÷ 4
    nf_mesh == nf_tree || error("JeGeom: neighbor face mismatch ($nf_mesh vs $nf_tree).")
    return _tree_face_affine(Val(2), f, nf_tree, o)
end

function _p8_tree_map_3d(F::P4estForest{3}, c::Cell{3}, f::Int, nf_mesh::Int)
    d = f >> 1
    s = f & 1
    h = Int32(cell_length(c.level))
    fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
    if fixed != 0 && fixed != Int32(_LMAX)
        return Matrix{Float64}(I, 2, 2), zeros(2)   # internal to the tree
    end
    cw = PointerWrapper(Ptr{P4est.p8est_connectivity_t}(F.conn))
    nt = Int(cw.num_trees[])
    TTF = unsafe_wrap(Array, cw.tree_to_face, (6, nt))
    treeA = F.roots.cell_to_tree[c.tree]
    code = Int(TTF[f+1, treeA])
    nf_tree = code % 6
    o = code ÷ 6
    nf_mesh == nf_tree || error("JeGeom: neighbor face mismatch ($nf_mesh vs $nf_tree).")
    return _tree_face_affine(Val(3), f, nf_tree, o)
end

# All (cell, face, FaceNeighbor, neighbor cell) entries of the local forest.
function _face_table(F::P4estForest{2})
    p4 = Ptr{P4est.p4est_t}(F.p4)
    ghost = P4est.p4est_ghost_new(p4, P4est.P4EST_CONNECT_FACE)
    mesh = P4est.p4est_mesh_new(p4, ghost, P4est.P4EST_CONNECT_FACE)
    try
        return _face_table_2d(F, mesh, ghost)
    finally
        P4est.p4est_mesh_destroy(mesh)
        P4est.p4est_ghost_destroy(ghost)
    end
end

function _face_table(F::P4estForest{3})
    p8 = Ptr{P4est.p8est_t}(F.p4)
    ghost = P4est.p8est_ghost_new(p8, P4est.P8EST_CONNECT_FACE)
    mesh = P4est.p8est_mesh_new(p8, ghost, P4est.P8EST_CONNECT_FACE)
    try
        return _face_table_3d(F, mesh, ghost)
    finally
        P4est.p8est_mesh_destroy(mesh)
        P4est.p8est_ghost_destroy(ghost)
    end
end

# Ghost quadrant cell: tree index lives in piggy3.which_tree.
# Ghost quadrant cell and its index in the owner's local quadrant list.
function _ghost_cell_2d(F, ghost, g::Int)
    gw = PointerWrapper(ghost)
    gsa = gw.ghosts
    q = Ptr{P4est.p4est_quadrant_t}(pointer(gsa.array) + g * Int(gsa.elem_size[]))
    tree = unsafe_load(q.p.piggy3.which_tree)
    loc = unsafe_load(q.p.piggy3.local_num)
    return Cell{2}((unsafe_load(q.x), unsafe_load(q.y)), F.roots.tree_to_cell[tree + 1],
                   Int8(unsafe_load(q.level))), Int(loc)
end

function _ghost_cell_3d(F, ghost, g::Int)
    gw = PointerWrapper(ghost)
    gsa = gw.ghosts
    q = Ptr{P4est.p8est_quadrant_t}(pointer(gsa.array) + g * Int(gsa.elem_size[]))
    tree = unsafe_load(q.p.piggy3.which_tree)
    loc = unsafe_load(q.p.piggy3.local_num)
    return Cell{3}((unsafe_load(q.x), unsafe_load(q.y), unsafe_load(q.z)),
                   F.roots.tree_to_cell[tree + 1], Int8(unsafe_load(q.level))), Int(loc)
end

function _face_table_2d(F::P4estForest{2}, mesh::Ptr{P4est.p4est_mesh_t}, ghost)
    cells = _p4_local_cells(F)
    mq = unsafe_load(mesh)
    lnq = Int(mq.local_num_quadrants)
    myrank = Int32(PointerWrapper(Ptr{P4est.p4est_t}(F.p4)).mpirank[])
    gfp = global_first_quadrant(F)
    out = Tuple{Cell{2},Int,FaceNeighbor{2},Cell{2}}[]
    for qid = 0:lnq-1
        c = cells[qid+1]
        for f = 0:3
            code = 4 * qid + f
            qtq = Int(unsafe_load(mq.quad_to_quad, code + 1))
            qtf = Int(unsafe_load(mq.quad_to_face, code + 1))
            if qtf >= 0
                nf = qtf % 4
                (qtq == qid && qtf == f) && continue   # boundary
                nids = (qtq,)
            else
                nf = mod(qtf, 4)
                qh = unsafe_load(mq.quad_to_half)
                p = Ptr{P4est.p4est_locidx_t}(qh.array + qtq * Int(qh.elem_size))
                nids = (Int(unsafe_load(p, 1)), Int(unsafe_load(p, 2)))
            end
            M, bv = _p4_tree_map_2d(F, c, f, nf)
            for nid in nids
                if nid < lnq
                    nbcell = cells[nid+1]
                    owner = myrank
                    gid = Int64(gfp[Int(myrank) + 1] + nid + 1)
                else
                    g = nid - lnq
                    nbcell, gloc = _ghost_cell_2d(F, ghost, g)
                    owner = Int32(unsafe_load(mq.ghost_to_proc, g + 1))
                    gid = Int64(gfp[Int(owner) + 1] + gloc + 1)
                end
                nb = _leaf_face_neighbor(c, f, nbcell, nf, M, bv, owner, gid)
                push!(out, (c, f, nb, nbcell))
            end
        end
    end
    return out
end

function _face_table_3d(F::P4estForest{3}, mesh::Ptr{P4est.p8est_mesh_t}, ghost)
    cells = _p4_local_cells(F)
    mq = unsafe_load(mesh)
    lnq = Int(mq.local_num_quadrants)
    myrank = Int32(PointerWrapper(Ptr{P4est.p8est_t}(F.p4)).mpirank[])
    gfp = global_first_quadrant(F)
    out = Tuple{Cell{3},Int,FaceNeighbor{3},Cell{3}}[]
    for qid = 0:lnq-1
        c = cells[qid+1]
        for f = 0:5
            code = 6 * qid + f
            qtq = Int(unsafe_load(mq.quad_to_quad, code + 1))
            qtf = Int(unsafe_load(mq.quad_to_face, code + 1))
            if qtf >= 0
                nf = qtf % 6
                (qtq == qid && qtf == f) && continue   # boundary
                nids = (qtq,)
            else
                nf = mod(qtf, 6)
                qh = unsafe_load(mq.quad_to_half)
                p = Ptr{P4est.p4est_locidx_t}(qh.array + qtq * Int(qh.elem_size))
                nids = ntuple(h -> Int(unsafe_load(p, h)), 4)
            end
            M, bv = _p8_tree_map_3d(F, c, f, nf)
            for nid in nids
                if nid < lnq
                    nbcell = cells[nid+1]
                    owner = myrank
                    gid = Int64(gfp[Int(myrank) + 1] + nid + 1)
                else
                    g = nid - lnq
                    nbcell, gloc = _ghost_cell_3d(F, ghost, g)
                    owner = Int32(unsafe_load(mq.ghost_to_proc, g + 1))
                    gid = Int64(gfp[Int(owner) + 1] + gloc + 1)
                end
                nb = _leaf_face_neighbor(c, f, nbcell, nf, M, bv, owner, gid)
                push!(out, (c, f, nb, nbcell))
            end
        end
    end
    return out
end

"""
    face_kind(F, cell, face) -> :periodic | :interior | :boundary

Glue type of a leaf face (works for both periodic schemes).
"""
function face_kind(F::P4estForest{D}, c::Cell{D}, f::Integer) where {D}
    fi = Int(f)
    if (c.tree, fi) in _periodic_tree_faces(F) && _leaf_on_tree_face(c, fi)
        return :periodic
    end
    return isempty(face_neighbors(F, c, f)) ? :boundary : :interior
end

function face_neighbors(F::P4estForest{D}, c::Cell{D}, f::Integer) where {D}
    return FaceNeighbor{D}[nb for (cc, ff, nb, _) in _face_table(F)
                           if cc == c && ff == Int(f)]
end

#---------------------------------------------------------------------------------
# periodic marking closure and balance (scheme A) for the p4est backend
#---------------------------------------------------------------------------------
# Tree faces (tree 1-based, face 0-based) glued by periodicity.
function _periodic_tree_faces(F::P4estForest{2})
    F.per === nothing && return Set{Tuple{Int,Int}}()
    cf = coarse_faces(F.md, F.per)
    out = Set{Tuple{Int,Int}}()
    nt = ncell(F.md.mesh)
    for iel = 1:nt, f = 0:3
        e = cf.face_edge[iel, f+1]
        cf.edge_periodic[e] && push!(out, (iel, f))
    end
    return out
end

function _periodic_tree_faces(F::P4estForest{3})
    F.per === nothing && return Set{Tuple{Int,Int}}()
    m = F.md.mesh
    t = F.md.topology
    out = Set{Tuple{Int,Int}}()
    for pp in periodic_face_pairs(m, t, F.per)
        for f in (pp.face_a, pp.face_b)
            c = Int(t.face_cells[f][1])
            lf = Int(t.face_cell_local[f][1])
            push!(out, (c, Int(_LF_TO_P8F[lf])))
        end
    end
    return out
end

function _leaf_on_tree_face(c::Cell{D}, f::Int) where {D}
    d = f >> 1
    s = f & 1
    h = Int32(cell_length(c.level))
    fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
    return fixed == 0 || fixed == Int32(_LMAX)
end

# Neighbour cells of periodic faces, as a lookup table.
function _periodic_neighbor_map(F::P4estForest{D}) where {D}
    pf = _periodic_tree_faces(F)
    map = Dict{Tuple{Cell{D},Int},Vector{Cell{D}}}()
    isempty(pf) && return map
    for (c, f, _, nbcell) in _face_table(F)
        ((c.tree, f) in pf) || continue
        push!(get!(map, (c, f), Cell{D}[]), nbcell)
    end
    return map
end

function _local_periodic_leaf_closure(F::P4estForest{D}, cells) where {D}
    nbmap = _periodic_neighbor_map(F)
    active = Set{Cell{D}}(cells)
    stack = collect(active)
    while !isempty(stack)
        c = pop!(stack)
        for f = 0:2D-1
            nbs = get(nbmap, (c, f), nothing)
            nbs === nothing && continue
            for n in nbs
                if !(n in active)
                    push!(active, n)
                    push!(stack, n)
                end
            end
        end
    end
    return active
end

#| encode cells as Int64 records (tree, level, x, y, z) for all-reduce exchange
function _encode_cells(cells)
    out = Int64[]
    for c in cells
        push!(out, Int64(c.tree), Int64(c.level), Int64(c.x[1]), Int64(c.x[2]),
              Int64(length(c.x) == 3 ? c.x[3] : 0))
    end
    return out
end

function _allgather_records(comm::MPI.Comm, v::Vector{Int64})
    parts = MPI.gather(v, comm; root = 0)
    allv = MPI.Comm_rank(comm) == 0 ? reduce(vcat, parts; init = Int64[]) : Int64[]
    return MPI.bcast(allv, 0, comm)
end

function _exchange_cells(comm::MPI.Comm, cells, ::Val{D}) where {D}
    allv = _allgather_records(comm, _encode_cells(cells))
    out = Set{Cell{D}}()
    for i = 1:5:length(allv)
        tree = Int32(allv[i]); lev = Int8(allv[i+1])
        if D == 2
            push!(out, Cell{2}((Int32(allv[i+2]), Int32(allv[i+3])), tree, lev))
        else
            push!(out, Cell{3}((Int32(allv[i+2]), Int32(allv[i+3]), Int32(allv[i+4])),
                               tree, lev))
        end
    end
    return out
end

# Periodic marking closure over all ranks: expand locally, exchange, repeat.
periodic_closure(F::P4estForest{D}, cells) where {D} = _periodic_leaf_closure(F, cells)

function _periodic_leaf_closure(F::P4estForest{D}, cells) where {D}
    active = _local_periodic_leaf_closure(F, cells)
    MPI.Comm_size(F.comm) == 1 && return active
    for _ = 1:20
        global_active = _exchange_cells(F.comm, active, Val(D))
        expanded = _local_periodic_leaf_closure(F, global_active)
        Set(expanded) == global_active && return expanded
        active = expanded
    end
    error("JeGeom: periodic marking closure did not converge.")
end

# Coarsening closure: whole families, and periodic partners with their families.
function _local_coarsen_leaf_closure_p4(F::P4estForest{D}, cells) where {D}
    leaves = Set(forest_leaves(F))
    nbmap = _periodic_neighbor_map(F)
    active = Set{Cell{D}}()
    stack = Cell{D}[]
    function add!(c)
        c in active && return
        push!(active, c)
        push!(stack, c)
    end
    for c in cells
        add!(c)
    end
    while !isempty(stack)
        c = pop!(stack)
        if c.level > 0
            for s in cell_children(cell_parent(c))
                s in leaves && add!(s)
            end
        end
        for f = 0:2D-1
            nbs = get(nbmap, (c, f), nothing)
            nbs === nothing && continue
            for n in nbs
                add!(n)
            end
        end
    end
    return active
end

function _coarsen_leaf_closure_p4(F::P4estForest{D}, cells) where {D}
    active = _local_coarsen_leaf_closure_p4(F, cells)
    MPI.Comm_size(F.comm) == 1 && return active
    for _ = 1:20
        global_active = _exchange_cells(F.comm, active, Val(D))
        expanded = _local_coarsen_leaf_closure_p4(F, global_active)
        Set(expanded) == global_active && return expanded
        active = expanded
    end
    error("JeGeom: coarsening closure did not converge.")
end

# Coarser side of every periodic face with unequal levels (local leaves only).
function _periodic_level_marks(F::P4estForest{D}) where {D}
    F.per === nothing && return Cell{D}[]
    nbmap = _periodic_neighbor_map(F)
    isempty(nbmap) && return Cell{D}[]
    local_leaves = Set(forest_leaves(F))
    marks = Set{Cell{D}}()
    for ((c, _), nbs) in nbmap, n in nbs
        if n.level < c.level
            n in local_leaves && push!(marks, n)
        elseif c.level < n.level
            push!(marks, c)
        end
    end
    return collect(marks)
end


# Forest checkpoint save/load. A distributed save is collective on F.comm and
# stores no partition, so the file loads on any rank count.
function save_forest(F::P4estForest{2}, filename::AbstractString)
    P4est.init(C_NULL, P4est.SC_LP_ERROR)
    P4est.p4est_save_ext(filename, Ptr{P4est.p4est_t}(F.p4), Cint(0), Cint(0))
    return nothing
end

function save_forest(F::P4estForest{3}, filename::AbstractString)
    P4est.init(C_NULL, P4est.SC_LP_ERROR)
    P4est.p8est_save_ext(filename, Ptr{P4est.p8est_t}(F.p4), Cint(0), Cint(0))
    return nothing
end

function load_forest(md::MeshData{2,Dp,Quad4,TF}, filename::AbstractString;
                     per::Union{Nothing,Periodicity} = md.periodicity,
                     scheme::Symbol = :symmetric,
                     comm::MPI.Comm = MPI.COMM_SELF) where {Dp,TF}
    P4est.init(C_NULL, P4est.SC_LP_ERROR)
    scheme in (:symmetric, :ncf) ||
        error("JeGeom: unknown periodic scheme $scheme (:symmetric or :ncf).")
    conn_ref = Ref{Ptr{P4est.p4est_connectivity_t}}(C_NULL)
    p4 = if MPI.Comm_size(comm) == 1
        P4est.p4est_load(filename, comm, Csize_t(0), Cint(0), C_NULL, conn_ref)
    else
        P4est.p4est_load_ext(filename, comm, Csize_t(0), Cint(0),
                             Cint(1), Cint(1), C_NULL, conn_ref)
    end
    p4 == C_NULL && error("JeGeom: load_forest: failed to load $filename")
    roots = try
        _load_roots(conn_ref[], md, per, _P4_TO_OUR_SLOT)
    catch
        p4est_destroy(p4)
        p4est_connectivity_destroy(conn_ref[])
        rethrow()
    end
    F = P4estForest{2,Dp,Quad4,TF}(Ptr{Cvoid}(p4), Ptr{Cvoid}(conn_ref[]),
                                   md, per, comm, scheme, roots)
    finalizer(_finalize_p4est!, F)
    return F
end

function load_forest(md::MeshData{3,Dp,Hex8,TF}, filename::AbstractString;
                     per::Union{Nothing,Periodicity} = md.periodicity,
                     scheme::Symbol = :symmetric,
                     comm::MPI.Comm = MPI.COMM_SELF) where {Dp,TF}
    P4est.init(C_NULL, P4est.SC_LP_ERROR)
    scheme in (:symmetric, :ncf) ||
        error("JeGeom: unknown periodic scheme $scheme (:symmetric or :ncf).")
    conn_ref = Ref{Ptr{P4est.p8est_connectivity_t}}(C_NULL)
    p8 = if MPI.Comm_size(comm) == 1
        P4est.p8est_load(filename, comm, Csize_t(0), Cint(0), C_NULL, conn_ref)
    else
        P4est.p8est_load_ext(filename, comm, Csize_t(0), Cint(0),
                             Cint(1), Cint(1), C_NULL, conn_ref)
    end
    p8 == C_NULL && error("JeGeom: load_forest: failed to load $filename")
    roots = try
        _load_roots(conn_ref[], md, per, _P8_TO_OUR_SLOT)
    catch
        P4est.p8est_destroy(p8)
        P4est.p8est_connectivity_destroy(conn_ref[])
        rethrow()
    end
    F = P4estForest{3,Dp,Hex8,TF}(Ptr{Cvoid}(p8), Ptr{Cvoid}(conn_ref[]),
                                  md, per, comm, scheme, roots)
    finalizer(_finalize_p4est!, F)
    return F
end

# All (cell, face, FaceNeighbor, neighbor cell) entries of a forest.
face_table(F::P4estForest) = _face_table(F)
