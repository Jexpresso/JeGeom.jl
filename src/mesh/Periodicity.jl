# Periodicity: image nodes for geometry, one DOF per periodic orbit.
# v1 supports 2D orthogonal periodicity (vertices + edge LGL nodes).
# See docs/periodicity.md.

export PeriodicPair, Periodicity, auto_periodic_pair, periodic_edge_pairs, build_periodic_dof_map
export sum_to_dof, expand_to_nodes

struct PeriodicPair
    tag_a::Int
    tag_b::Int
    shift::NTuple{3,Float64}
    rotation::NTuple{9,Float64}   # row-major, x_b = R x_a + shift
end

function PeriodicPair(a::Integer, b::Integer, shift::NTuple{3,<:Real})
    return PeriodicPair(Int(a), Int(b),
                        (Float64(shift[1]), Float64(shift[2]), Float64(shift[3])),
                        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
end
PeriodicPair(a::Integer, b::Integer, shift::NTuple{2,<:Real}) =
    PeriodicPair(a, b, (Float64(shift[1]), Float64(shift[2]), 0.0))

struct Periodicity
    pairs::Vector{PeriodicPair}
end

@inline function _apply_pair(p::PeriodicPair, x::NTuple{3,Float64})
    R = p.rotation
    return (R[1]*x[1] + R[2]*x[2] + R[3]*x[3] + p.shift[1],
            R[4]*x[1] + R[5]*x[2] + R[6]*x[3] + p.shift[2],
            R[7]*x[1] + R[8]*x[2] + R[9]*x[3] + p.shift[3])
end

@inline function _pt3(m::Mesh, ip::Integer)
    Dp = size(m.coords, 1)
    z = Dp >= 3 ? Float64(m.coords[3, ip]) : 0.0
    y = Dp >= 2 ? Float64(m.coords[2, ip]) : 0.0
    return (Float64(m.coords[1, ip]), y, z)
end

@inline _canon(x::Float64) = x == 0.0 ? 0.0 : x
@inline function _pkey3(p::NTuple{3,Float64}, tol::Float64)
    return (round(Int64, _canon(p[1]) / tol),
            round(Int64, _canon(p[2]) / tol),
            round(Int64, _canon(p[3]) / tol))
end
@inline _close(a::NTuple{3,Float64}, b::NTuple{3,Float64}, tol::Float64) =
    abs(a[1]-b[1]) <= tol && abs(a[2]-b[2]) <= tol && abs(a[3]-b[3]) <= tol

mutable struct _UnionFind
    parent::Vector{Int32}
end
_UnionFind(n::Integer) = _UnionFind(Int32.(1:n))

function _find!(u::_UnionFind, i::Integer)
    r = Int32(i)
    while u.parent[r] != r
        u.parent[r] = u.parent[u.parent[r]]
        r = u.parent[r]
    end
    return r
end

function _union!(u::_UnionFind, a::Integer, b::Integer)
    ra, rb = _find!(u, a), _find!(u, b)
    ra == rb && return false
    u.parent[ra] = rb
    return true
end

function _compress(u::_UnionFind)
    n = length(u.parent)
    roots = Dict{Int32,Int32}()
    dof = Vector{Int32}(undef, n)
    next = Int32(0)
    for i = 1:n
        r = _find!(u, i)
        id = get(roots, r, Int32(0))
        if id == 0
            next += 1
            id = next
            roots[r] = id
        end
        dof[i] = id
    end
    return dof, Int(next)
end

# Centre of a boundary entity: edge midpoint in 2D, face centroid in 3D.
function _entity_center(mesh::Mesh{Dc}, topo::Topology{Dc}, f::Integer) where {Dc}
    if Dc == 2
        p1 = _pt3(mesh, topo.edges[f][1]); p2 = _pt3(mesh, topo.edges[f][2])
        return (0.5*(p1[1]+p2[1]), 0.5*(p1[2]+p2[2]), 0.5*(p1[3]+p2[3]))
    end
    ids = topo.faces[f]
    s = (0.0, 0.0, 0.0)
    for ip in ids
        p = _pt3(mesh, ip)
        s = (s[1]+p[1], s[2]+p[2], s[3]+p[3])
    end
    n = length(ids)
    return (s[1]/n, s[2]/n, s[3]/n)
end

"""
    auto_periodic_pair(mesh, topology, tag) -> PeriodicPair or nothing

Pair the two sides of one physical group on an axis-aligned boundary: the
normal axis is the one whose entity centres take exactly the two extreme values
of the mesh bounding box, and no other values. Orthogonal boundaries only.
"""
function auto_periodic_pair(mesh::Mesh{Dc}, topo::Topology{Dc},
                            tag::Integer) where {Dc}
    ents = Int32[f for f in topo.boundary if face_tag(topo, f) == tag]
    isempty(ents) && return nothing
    scale = max(maximum(abs, mesh.coords), 1.0)
    tol = 1e-8 * scale
    Dp = size(mesh.coords, 1)
    centers = [_entity_center(mesh, topo, f) for f in ents]
    nvals = ntuple(a -> length(unique(round(Int64, _canon(c[a]) / tol)
                                     for c in centers)), Dp)
    blo = [minimum(view(mesh.coords, d, :)) for d in 1:Dp]
    bhi = [maximum(view(mesh.coords, d, :)) for d in 1:Dp]
    cand = Int[]
    for a = 1:Dp
        nvals[a] == 2 || continue
        lo = minimum(c[a] for c in centers)
        hi = maximum(c[a] for c in centers)
        (abs(lo - blo[a]) <= tol && abs(hi - bhi[a]) <= tol) && push!(cand, a)
    end
    length(cand) == 1 || return nothing
    axis = cand[1]
    lo = minimum(c[axis] for c in centers)
    hi = maximum(c[axis] for c in centers)
    shift = ntuple(a -> a == axis ? hi - lo : 0.0, 3)
    return PeriodicPair(tag, tag, shift)
end

"""
    periodic_edge_pairs(mesh, topology, periodicity) -> [(edge_a, edge_b, same)]

Pair boundary edges across each periodic transform. `edge_a` is on the tag_a
side, `edge_b` on tag_b; `same` is true when the canonical edge directions
correspond (so LGL node l maps to l, otherwise to ngl+1-l).
"""
function periodic_edge_pairs(mesh::Mesh{Dc}, topo::Topology{Dc},
                             per::Periodicity) where {Dc}
    Dc == 2 || error("JeGeom: periodic_edge_pairs: 2D only for now (3D is the next step).")
    scale = max(maximum(abs, mesh.coords), 1.0)
    tol = 1e-8 * scale
    out = Tuple{Int32,Int32,Bool}[]
    seen = Set{Tuple{Int32,Int32}}()
    for pair in per.pairs
        edges_a = Int32[f for f in topo.boundary if face_tag(topo, f) == pair.tag_a]
        isempty(edges_a) && continue
        edges_b = pair.tag_b == pair.tag_a ? edges_a :
                  Int32[f for f in topo.boundary if face_tag(topo, f) == pair.tag_b]
        isempty(edges_b) && continue

        mid = Dict{NTuple{3,Int64},Int32}()
        for f in edges_b
            p1 = _pt3(mesh, topo.edges[f][1]); p2 = _pt3(mesh, topo.edges[f][2])
            mpt = (0.5*(p1[1]+p2[1]), 0.5*(p1[2]+p2[2]), 0.5*(p1[3]+p2[3]))
            mid[_pkey3(mpt, tol)] = f
        end

        for a in edges_a
            p1 = _pt3(mesh, topo.edges[a][1]); p2 = _pt3(mesh, topo.edges[a][2])
            mpt = (0.5*(p1[1]+p2[1]), 0.5*(p1[2]+p2[2]), 0.5*(p1[3]+p2[3]))
            b = get(mid, _pkey3(_apply_pair(pair, mpt), tol), Int32(0))
            (b == 0 || b == a) && continue
            key = (min(a, b), max(a, b))
            key in seen && continue
            q1 = _apply_pair(pair, _pt3(mesh, topo.edges[a][1]))
            q2 = _apply_pair(pair, _pt3(mesh, topo.edges[a][2]))
            b1 = _pt3(mesh, topo.edges[b][1]); b2 = _pt3(mesh, topo.edges[b][2])
            same = _close(q1, b1, tol) && _close(q2, b2, tol)
            rev  = _close(q1, b2, tol) && _close(q2, b1, tol)
            (same || rev) || continue
            push!(seen, key)
            push!(out, (a, b, same))
        end
    end
    return out
end

function _union_edge_vertices!(uf::_UnionFind, topo::Topology, ea, eb, same)
    na1, na2 = topo.edges[ea][1], topo.edges[ea][2]
    nb1, nb2 = topo.edges[eb][1], topo.edges[eb][2]
    if same
        _union!(uf, na1, nb1); _union!(uf, na2, nb2)
    else
        _union!(uf, na1, nb2); _union!(uf, na2, nb1)
    end
end

"""
    build_periodic_dof_map(mesh, topology, periodicity) -> (dof_of_node, n_dof)
    build_periodic_dof_map(hm, periodicity)                -> (dof_of_node, n_dof)

Union-find over periodic orbits. On the linear mesh only vertices are merged;
on a `HighOrderMesh` the edge interior LGL nodes are merged as well.
"""
function build_periodic_dof_map(mesh::Mesh, topo::Topology, per::Periodicity)
    uf = _UnionFind(nnode(mesh))
    for (ea, eb, same) in periodic_edge_pairs(mesh, topo, per)
        _union_edge_vertices!(uf, topo, ea, eb, same)
    end
    return _compress(uf)
end

function build_periodic_dof_map(hm, per::Periodicity)
    mesh = hm.linear
    topo = hm.topology
    G = ngl(hm)
    pairs = periodic_edge_pairs(mesh, topo, per)
    uf = _UnionFind(npoin(hm))
    for (ea, eb, same) in pairs
        _union_edge_vertices!(uf, topo, ea, eb, same)
        for l = 2:G-1
            lb = same ? l : (G + 1 - l)
            _union!(uf, hm.edge_nodes[ea, l], hm.edge_nodes[eb, lb])
        end
    end
    return _compress(uf)
end

# Sum node values into periodic DOFs (e.g. the mass matrix).
function sum_to_dof(v::AbstractVector, dof_of_node::AbstractVector{<:Integer},
                    n_dof::Integer = Int(maximum(dof_of_node)))
    out = zeros(eltype(v), n_dof)
    for ip in eachindex(v)
        out[dof_of_node[ip]] += v[ip]
    end
    return out
end

# Expand DOF values back to image nodes (e.g. VTK output).
function expand_to_nodes(v_dof::AbstractVector, dof_of_node::AbstractVector{<:Integer})
    return [v_dof[dof_of_node[ip]] for ip in eachindex(dof_of_node)]
end
