# Adaptive 2D quad forest on a coarse Quad4 mesh.
# Leaves are (anchor, tree, level) in tree coordinates [0, 2^max_forest_level)^2.
# Face neighbours are found through a registry of leaf faces per face entity,
# so non-conforming and periodic faces need no geometric search.
# Periodic pairs are marked together (refine and coarsen) so periodic faces
# stay conforming. See docs/periodicity.md.

export QuadForest, forest_create, forest_from_cells, nleaves, forest_leaves
export has_leaf, refine!, coarsen!, balance!, face_neighbors, face_kind
export forest_mesh, cell_coords, periodic_closure

const _LMAX = 1 << max_forest_level

struct _LeafFace
    cell::Cell{2}
    face::Int8
    E0::Int32
    E1::Int32
    dir::Int8      # +1: E grows with the leaf's tangent coordinate, -1: opposite
end

mutable struct QuadForest{Dp,TF} <: AbstractForest{2}
    coarse::Mesh{2,Dp,Quad4,TF}
    radius::Union{Nothing,Float64}  # set when the coarse mesh is a spherical shell
    conn::Connectivity{2}
    leaves::Vector{Cell{2}}
    index::Dict{Tuple{Int,Int,Int32,Int32},Int32}
    face_edge::Matrix{Int32}    # coarse tree face -> coarse edge id
    face_sign::Matrix{Int8}     # +1: entity coordinate E equals the tree coordinate t
    face_tagv::Matrix{Int32}    # physical tag of the coarse tree face (0 = none)
    edge_rep::Vector{Int32}     # edge id -> representative of its periodic orbit
    edge_periodic::Vector{Bool} # edge is glued to another edge by periodicity
    tree_cell::Vector{Int32}    # tree -> coarse cell index (1:ncell)
    scheme::Symbol              # :symmetric (periodic faces stay conforming) or :ncf
end

function _shell_radius_or_nothing(m::Mesh{2,Dp}) where {Dp}
    Dp == 3 || return nothing
    try
        return shell_radius(m)
    catch
        return nothing
    end
end

#---------------------------------------------------------------------------------
# construction
#---------------------------------------------------------------------------------
function _edge_orbits(m::Mesh, t::Topology, per::Union{Nothing,Periodicity})
    ne = nedges(t)
    rep = Int32.(1:ne)
    dir = ones(Int8, ne)
    periodic = falses(ne)
    per === nothing && return rep, dir, periodic
    adj = [Tuple{Int32,Int8}[] for _ in 1:ne]
    for (a, b, same) in periodic_edge_pairs(m, t, per)
        rel = same ? Int8(1) : Int8(-1)
        push!(adj[a], (b, rel))
        push!(adj[b], (a, rel))
        periodic[a] = true
        periodic[b] = true
    end
    seen = falses(ne)
    for e0 = 1:ne
        (seen[e0] || isempty(adj[e0])) && continue
        comp = Int32[]
        stack = Int32[e0]
        seen[e0] = true
        while !isempty(stack)
            x = pop!(stack)
            push!(comp, x)
            for (y, _) in adj[x]
                if !seen[y]
                    seen[y] = true
                    push!(stack, y)
                end
            end
        end
        r = minimum(comp)
        dd = Dict{Int32,Int8}(r => Int8(1))
        stack = Int32[r]
        while !isempty(stack)
            x = pop!(stack)
            for (y, rel) in adj[x]
                if !haskey(dd, y)
                    dd[y] = dd[x] * rel
                    push!(stack, y)
                end
            end
        end
        for x in comp
            rep[x] = r
            dir[x] = dd[x]
        end
    end
    return rep, dir, periodic
end

# Tree face numbering: f = 2d + s, d = 0 (x), 1 (y), s = 0 (-) / 1 (+).
# Corners (1-based in the cell): f=0 left, 1 right, 2 bottom, 3 top.
const _TF_START = (1, 2, 1, 4)
const _TF_END   = (4, 3, 2, 3)
const _TF_LOCAL_EDGE = (4, 2, 1, 3)   # local edge index of each tree face
const _LE_TO_TF = (3, 2, 4, 1)        # local edge -> tree face (1-based lookup)

# Coarse tree-face connectivity shared by all forest backends.
function coarse_faces(md::MeshData{2,Dp,Quad4,TF},
                      per::Union{Nothing,Periodicity} = md.periodicity) where {Dp,TF}
    m = md.mesh
    t = md.topology
    nt = ncell(m)
    conn = Connectivity{2}(nt)
    face_edge = zeros(Int32, nt, 4)
    face_sign = zeros(Int8, nt, 4)
    face_tagv = zeros(Int32, nt, 4)
    edge_rep, edge_dir, edge_periodic = _edge_orbits(m, t, per)
    pairs = per === nothing ? Tuple{Int32,Int32,Bool}[] :
                              periodic_edge_pairs(m, t, per)

    # Fill tree faces: coarse edge, entity sign, tag, neighbour tree.
    for iel = 1:nt
        ids = m.cells[iel]
        for f = 1:4
            e = t.cell_edges[iel][_TF_LOCAL_EDGE[f]]
            face_edge[iel, f] = e
            start = ids[_TF_START[f]]
            sl = start == t.edges[e][1] ? Int8(1) : Int8(-1)
            face_sign[iel, f] = sl * edge_dir[e]
            face_tagv[iel, f] = face_tag(t, e)
            cells = t.face_cells[e]
            if length(cells) == 2
                other = cells[1] == iel ? cells[2] : cells[1]
                k = cells[1] == other ? 1 : 2
                conn.neighbor[iel, f] = other
                conn.neighbor_face[iel, f] = _LE_TO_TF[t.face_cell_local[e][k]]
            elseif edge_periodic[e]
                b, o, lf = _periodic_side(m, t, pairs, e)
                b > 0 || continue
                conn.neighbor[iel, f] = o
                conn.neighbor_face[iel, f] = _LE_TO_TF[lf]
            end
        end
    end

    # Face permutations: axis d of this tree maps to axis perm[d] of the
    # neighbour; flip[d] is the sign of the affine map on that axis.
    for iel = 1:nt
        for f = 1:4
            n = conn.neighbor[iel, f]
            n == 0 && continue
            g = Int(conn.neighbor_face[iel, f])
            d = (f - 1) >> 1
            dn = (g - 1) >> 1
            ta = 1 - d
            tn = 1 - dn
            conn.perm[iel, f, 1] = Int8(dn + 1)
            conn.perm[iel, f, 2] = Int8(tn + 1)
            conn.flip[iel, f, 1] = -1
            conn.flip[iel, f, 2] = face_sign[iel, f] == face_sign[n, g] ? 1 : -1
        end
    end
    return (conn = conn, face_edge = face_edge, face_sign = face_sign,
            face_tagv = face_tagv, edge_rep = edge_rep,
            edge_periodic = edge_periodic)
end

function QuadForest(md::MeshData{2,Dp,Quad4,TF},
                    per::Union{Nothing,Periodicity} = md.periodicity;
                    scheme::Symbol = :symmetric) where {Dp,TF}
    scheme in (:symmetric, :ncf) ||
        error("JeGeom: unknown periodic scheme $scheme (:symmetric or :ncf).")
    m = md.mesh
    nt = ncell(m)
    cf = coarse_faces(md, per)
    leaves = [Cell{2}((Int32(0), Int32(0)), Int32(i), Int8(0)) for i = 1:nt]
    sort!(leaves; by = cell_key)
    radius = _shell_radius_or_nothing(m)
    F = QuadForest{Dp,TF}(m, radius, cf.conn, leaves,
                          Dict{Tuple{Int,Int,Int32,Int32},Int32}(),
                          cf.face_edge, cf.face_sign, cf.face_tagv,
                          cf.edge_rep, cf.edge_periodic, Int32.(1:nt), scheme)
    _reindex!(F)
    return F
end

# Partner of a periodic coarse edge: (partner edge, partner tree, partner local edge).
function _periodic_side(m, t, pairs, e)
    b = Int32(0)
    same = true
    for (a, bb, s) in pairs
        if a == e
            b, same = bb, s
            break
        elseif bb == e
            b, same = a, s
            break
        end
    end
    b == 0 && return (Int32(0), Int32(0), 1)
    cells = t.face_cells[b]
    length(cells) == 1 || error("JeGeom: periodic edge $b is not on the boundary.")
    o = cells[1]
    for le = 1:4
        if t.cell_edges[o][le] == b
            return (b, o, le)
        end
    end
    error("JeGeom: periodic partner edge $b not found on tree $o.")
end

_reindex!(F::QuadForest) = (empty!(F.index);
    for (i, c) in enumerate(F.leaves)
        F.index[cell_key(c)] = Int32(i)
    end; nothing)

nleaves(F::QuadForest) = length(F.leaves)
forest_leaves(F::QuadForest) = F.leaves
has_leaf(F::QuadForest, c::Cell{2}) = haskey(F.index, cell_key(c))

"""
    forest_create(md, per, level = 0) -> QuadForest

Uniform forest: every coarse cell is a tree, refined to `level`.
"""
function forest_create(md::MeshData{2}, per::Union{Nothing,Periodicity} = md.periodicity,
                       level::Integer = 0; scheme::Symbol = :symmetric)
    F = QuadForest(md, per; scheme = scheme)
    level <= 0 && return F
    leaves = Cell{2}[]
    for t = 1:ncell(F.coarse)
        _collect_uniform(leaves, t, level, (Int32(0), Int32(0)), level)
    end
    sort!(leaves; by = cell_key)
    F.leaves = leaves
    _reindex!(F)
    return F
end

function _collect_uniform(out, tree::Integer, target::Integer,
                          x::NTuple{2,Int32}, lev::Integer)
    if lev == 0
        push!(out, Cell{2}(x, Int32(tree), Int8(target)))
        return
    end
    h = Int32(cell_length(lev))
    for j = 0:1, i = 0:1
        _collect_uniform(out, tree, target,
                         (Int32(x[1] + i * h), Int32(x[2] + j * h)), lev - 1)
    end
end

"""
    forest_from_cells(md, per, cells) -> QuadForest

Build a forest whose leaves are exactly `cells` (restart / pre-refined input).
"""
function forest_from_cells(md::MeshData{2}, per::Union{Nothing,Periodicity},
                           cells::AbstractVector{Cell{2}}; scheme::Symbol = :symmetric)
    F = QuadForest(md, per; scheme = scheme)
    leaves = sort!(collect(cells); by = cell_key)
    F.leaves = leaves
    _reindex!(F)
    return F
end

#---------------------------------------------------------------------------------
# leaf faces and registry
#---------------------------------------------------------------------------------
# Key of the face entity: a coarse edge (-edge id) or a tree-internal line
# (tree, axis, fixed coordinate). E0 is the face start in entity coordinates.
function _leaf_face_info(F::QuadForest, c::Cell{2}, f::Integer)
    d = f >> 1
    s = f & 1
    ta = 1 - d
    h = Int32(cell_length(c.level))
    fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
    if fixed == Int32(0) || fixed == Int32(_LMAX)
        e = F.face_edge[c.tree, Int(f) + 1]
        sg = F.face_sign[c.tree, Int(f) + 1]
        t0 = c.x[ta+1]
        E0 = sg > 0 ? t0 : Int32(_LMAX) - t0 - h
        return (-F.edge_rep[e], Int8(-1), Int32(0)), E0
    end
    return (c.tree, Int8(d), fixed), c.x[ta+1]
end

# Direction of E along the leaf's tangent coordinate: +1 on tree-internal
# faces, the tree-face sign on coarse edges.
function _leaf_face_dir(F::QuadForest, c::Cell{2}, f::Integer)
    d = Int(f) >> 1
    s = Int(f) & 1
    h = Int32(cell_length(c.level))
    fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
    (fixed == 0 || fixed == Int32(_LMAX)) || return Int8(1)
    return F.face_sign[c.tree, Int(f)+1]
end

function _registry(F::QuadForest)
    sides = Dict{Tuple{Int32,Int8,Int32},Vector{_LeafFace}}()
    for c in F.leaves
        h = Int32(cell_length(c.level))
        for f = 0:3
            key, E0 = _leaf_face_info(F, c, f)
            push!(get!(sides, key, _LeafFace[]),
                  _LeafFace(c, Int8(f), E0, E0 + h, _leaf_face_dir(F, c, f)))
        end
    end
    return sides
end

"""
    face_kind(F, cell, face) -> :periodic | :interior | :boundary

Whether a leaf face lies on a periodic seam, meets interior neighbours, or is
a domain boundary face.
"""
function face_kind(F::QuadForest, c::Cell{2}, f::Integer)
    key, _ = _leaf_face_info(F, c, f)
    if key[1] < 0 && F.edge_periodic[Int(-key[1])]
        return :periodic
    end
    reg = _registry(F)
    return isempty(_face_neighbors(reg, F, c, f)) ? :boundary : :interior
end

"""
    face_neighbors(F, cell, face) -> Vector{FaceNeighbor{2}}

Leaves across the face, with the affine map between reference coordinates and
the shared piece in this leaf's coordinates. Empty for a boundary face.
"""
function face_neighbors(F::QuadForest, c::Cell{2}, f::Integer)
    has_leaf(F, c) || error("JeGeom: face_neighbors: not a leaf: $c")
    reg = _registry(F)
    return _face_neighbors(reg, F, c, f)
end

function _face_neighbors(reg, F::QuadForest, c::Cell{2}, f::Integer)
    key, E0 = _leaf_face_info(F, c, f)
    h = Int32(cell_length(c.level))
    E1 = E0 + h
    d = Int(f) >> 1
    s = Int(f) & 1
    ta = 1 - d
    out = FaceNeighbor{2}[]
    dir_o = Float64(_leaf_face_dir(F, c, f))
    for e in reg[key]
        e.cell == c && Int(e.face) == Int(f) && continue
        lo = max(E0, e.E0)
        hi = min(E1, e.E1)
        lo < hi || continue
        dn = Int(e.face) >> 1
        tn = 1 - dn
        hn = e.E1 - e.E0
        ratio = Float64(h) / Float64(hn)
        dir_n = Float64(e.dir)
        shift_t = dir_n * (ratio - 1 + 2.0 * (Float64(E0) - Float64(e.E0)) / Float64(hn))
        if dir_o > 0
            ξlo = 2.0 * (Float64(lo) - Float64(E0)) / Float64(h) - 1.0
            ξhi = 2.0 * (Float64(hi) - Float64(E0)) / Float64(h) - 1.0
        else
            ξlo = 2.0 * (Float64(E0) + Float64(h) - Float64(hi)) / Float64(h) - 1.0
            ξhi = 2.0 * (Float64(E0) + Float64(h) - Float64(lo)) / Float64(h) - 1.0
        end
        fn = s == 1 ? 1.0 : -1.0
        lo4 = zeros(2); hi4 = zeros(2)
        lo4[d+1] = fn; hi4[d+1] = fn
        lo4[ta+1] = ξlo; hi4[ta+1] = ξhi
        scale = zeros(2); shiftv = zeros(2)
        perm = (Int8(1), Int8(2))
        perm = setindex(perm, Int8(dn + 1), d + 1)
        perm = setindex(perm, Int8(tn + 1), ta + 1)
        scale[d+1] = -1.0
        scale[ta+1] = dir_o * dir_n * ratio
        shiftv[ta+1] = shift_t
        push!(out, FaceNeighbor{2}(e.cell.tree, e.face, e.cell.level, perm,
                                   (lo4[1], lo4[2]), (hi4[1], hi4[2]),
                                   (scale[1], scale[2]), (shiftv[1], shiftv[2]),
                                   Int32(0), Int64(0)))
    end
    return out
end

#---------------------------------------------------------------------------------
# refinement / coarsening
#---------------------------------------------------------------------------------
"""
    periodic_closure(F, cells) -> Set{Cell}

Leaves in `cells` plus their periodic partners, transitively.
"""
function periodic_closure(F::QuadForest, cells)
    reg = _registry(F)
    active = Set{Cell{2}}(cells)
    stack = collect(active)
    while !isempty(stack)
        c = pop!(stack)
        for f = 0:3
            key, _ = _leaf_face_info(F, c, f)
            key[1] < 0 || continue
            F.edge_periodic[Int(-key[1])] || continue
            for e in reg[key]
                e.cell == c && continue
                if !(e.cell in active)
                    push!(active, e.cell)
                    push!(stack, e.cell)
                end
            end
        end
    end
    return active
end

"""
    refine!(F, cells; periodic = true) -> Vector{CellRelation}

Split each leaf into its 2^D children. With `periodic`, partners across periodic
faces are split too, keeping those faces conforming.
"""
function refine!(F::QuadForest, cells::AbstractVector{Cell{2}}; periodic::Bool = true)
    targets = Set{Cell{2}}()
    for c in cells
        has_leaf(F, c) || error("JeGeom: refine!: not a leaf: $c")
        c.level < max_forest_level || error("JeGeom: refine!: maximum level reached.")
        push!(targets, c)
    end
    periodic && F.scheme === :symmetric && (targets = periodic_closure(F, targets))
    newleaves = Cell{2}[]
    for c in F.leaves
        if c in targets
            append!(newleaves, cell_children(c))
        else
            push!(newleaves, c)
        end
    end
    sort!(newleaves; by = cell_key)
    F.leaves = newleaves
    _reindex!(F)
    rel = CellRelation[]
    for c in sort!(collect(targets); by = cell_key)
        for ch in cell_children(c)
            push!(rel, CellRelation(:refined, ch, [c]))
        end
    end
    return rel
end

# Coarsening must take whole families: a family with one child marked has all
# its leaf siblings marked, and periodic partners join with their families.
function _coarsen_closure(F::QuadForest, cells)
    reg = _registry(F)
    active = Set{Cell{2}}()
    stack = Cell{2}[]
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
                has_leaf(F, s) && add!(s)
            end
        end
        for f = 0:3
            key, _ = _leaf_face_info(F, c, f)
            (key[1] < 0 && F.edge_periodic[Int(-key[1])]) || continue
            for e in reg[key]
                e.cell == c && continue
                add!(e.cell)
            end
        end
    end
    return active
end

"""
    coarsen!(F, cells; periodic = true) -> Vector{CellRelation}

Coarsen complete families whose children are all marked leaves. Call
`balance!` afterwards: coarsening can leave a 2:1 violation.
"""
function coarsen!(F::QuadForest, cells::AbstractVector{Cell{2}}; periodic::Bool = true)
    marked = Set{Cell{2}}()
    for c in cells
        has_leaf(F, c) || error("JeGeom: coarsen!: not a leaf: $c")
        c.level > 0 || continue
        push!(marked, c)
    end
    periodic && F.scheme === :symmetric && (marked = _coarsen_closure(F, marked))
    fam = Dict{Cell{2},Int}()
    for c in marked
        p = cell_parent(c)
        fam[p] = get(fam, p, 0) + 1
    end
    coarsen_set = Set{Cell{2}}()
    for (p, n) in fam
        n == 1 << 2 && push!(coarsen_set, p)
    end
    isempty(coarsen_set) && return CellRelation[]
    newleaves = Cell{2}[]
    done = Set{Cell{2}}()
    for c in F.leaves
        p = cell_parent(c)
        if p in coarsen_set
            if !(p in done)
                push!(newleaves, p)
                push!(done, p)
            end
        else
            push!(newleaves, c)
        end
    end
    sort!(newleaves; by = cell_key)
    F.leaves = newleaves
    _reindex!(F)
    rel = CellRelation[]
    for p in sort!(collect(coarsen_set); by = cell_key)
        push!(rel, CellRelation(:coarsened, p, cell_children(p)))
    end
    return rel
end

"""
    balance!(F; max_rounds = 30) -> rounds

Enforce 2:1 across every face (periodic faces included) and equal levels
across periodic faces. Only refines, so it terminates.
"""
function balance!(F::QuadForest; max_rounds::Integer = 30)
    rounds = 0
    while rounds < max_rounds
        reg = _registry(F)
        marks = Set{Cell{2}}()
        for (key, entries) in reg
            for i = 1:length(entries), j = i+1:length(entries)
                a, b = entries[i], entries[j]
                if a.cell.level < b.cell.level - 1
                    push!(marks, a.cell)
                elseif b.cell.level < a.cell.level - 1
                    push!(marks, b.cell)
                elseif F.scheme === :symmetric && key[1] < 0 &&
                       F.edge_periodic[Int(-key[1])] && a.cell.level != b.cell.level
                    push!(marks, a.cell.level < b.cell.level ? a.cell : b.cell)
                end
            end
        end
        isempty(marks) && return rounds
        refine!(F, collect(marks); periodic = false)
        rounds += 1
    end
    error("JeGeom: balance!: no convergence after $max_rounds rounds.")
end

#---------------------------------------------------------------------------------
# geometry and output mesh
#---------------------------------------------------------------------------------
"""
    cell_coords(F, cell) -> Dp × 4

Physical coordinates of the leaf corners, in the Quad4 corner order.
"""
function cell_coords(F::QuadForest{Dp,TF}, c::Cell{2}) where {Dp,TF}
    m = F.coarse
    ids = m.cells[c.tree]
    p1 = ntuple(d -> Float64(m.coords[d, ids[1]]), Dp)
    p2 = ntuple(d -> Float64(m.coords[d, ids[2]]), Dp)
    p3 = ntuple(d -> Float64(m.coords[d, ids[3]]), Dp)
    p4 = ntuple(d -> Float64(m.coords[d, ids[4]]), Dp)
    h = Float64(cell_length(c.level))
    u0 = Float64(c.x[1]) / _LMAX; u1 = (Float64(c.x[1]) + h) / _LMAX
    v0 = Float64(c.x[2]) / _LMAX; v1 = (Float64(c.x[2]) + h) / _LMAX
    bl(u, v) = ntuple(d -> (1-u)*(1-v)*p1[d] + u*(1-v)*p2[d] +
                           u*v*p3[d] + (1-u)*v*p4[d], Dp)
    out = Matrix{TF}(undef, Dp, 4)
    for (k, (u, v)) in enumerate(((u0, v0), (u1, v0), (u1, v1), (u0, v1)))
        q = bl(u, v)
        if F.radius !== nothing
            r = sqrt(sum(abs2, q))
            s = F.radius / r
            q = ntuple(d -> q[d] * s, Dp)
        end
        for d = 1:Dp
            out[d, k] = TF(q[d])
        end
    end
    return out
end

"""
    forest_mesh(F) -> MeshData

Linear Quad4 mesh of the current leaves. Vertices are merged by coordinate;
periodic images stay distinct. Boundary faces inherit the coarse physical tags.
"""
function forest_mesh(F::QuadForest{Dp,TF}) where {Dp,TF}
    verts = Vector{NTuple{Dp,Float64}}()
    dict = Dict{NTuple{Dp,Float64},Int32}()
    cells = Vector{Vector{Int32}}()
    tags = Int32[]
    ncell_coarse = ncell(F.coarse)
    cell_tags = Vector{Int32}(undef, ncell_coarse)
    for iel = 1:ncell_coarse
        cell_tags[iel] = F.coarse.labels.d_to_dface_to_entity[3][iel]
    end
    edge_tags = Dict{Tuple{Int32,Int32},Int32}()
    for c in F.leaves
        cc = cell_coords(F, c)
        ids = ntuple(k -> _push_vertex!(verts, dict, ntuple(d -> cc[d, k], Dp)), 4)
        push!(cells, Int32[ids...])
        push!(tags, cell_tags[c.tree])
        for f = 0:3
            s = f & 1
            d = f >> 1
            h = Int32(cell_length(c.level))
            fixed = Int32(c.x[d+1] + (s == 1 ? h : Int32(0)))
            (fixed == 0 || fixed == Int32(_LMAX)) || continue
            tg = F.face_tagv[c.tree, f+1]
            tg > 0 || continue
            a, b = _face_corner_slots(f)
            edge_tags[_key2(ids[a], ids[b])] = tg
        end
    end
    coords = Matrix{TF}(undef, Dp, length(verts))
    for (i, p) in enumerate(verts), d = 1:Dp
        coords[d, i] = TF(p[d])
    end
    labels = F.coarse.labels
    raw = RawMesh(2, Dp, Quad4(), coords, cells, tags,
                  Dict{Int32,Int32}(), edge_tags, Dict{Tuple,Int32}(),
                  labels.tag_to_name)
    return mesh_data(raw)
end

# Corner slots (1..4) of a tree face, in the face direction.
_face_corner_slots(f::Integer) = f == 0 ? (1, 4) :
                                 f == 1 ? (2, 3) :
                                 f == 2 ? (1, 2) : (4, 3)
