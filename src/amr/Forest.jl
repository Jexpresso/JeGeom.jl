# Uniform 2D refinement of a Quad4 coarse mesh. Adaptive refine/coarsen/balance
# will implement the same AbstractForest interface.

export refine_uniform, refine_uniform_quad

# Coordinate key for merging vertices shared by adjacent parents. The two
# parents compute a shared edge point from the same two endpoints, so they
# agree to round-off; rounding to 1e-6 of the coordinate (a micron on the
# Earth, 1e-6 on a unit mesh) merges them without merging distinct vertices.
@inline _vkey(p::NTuple{2,Float64}) = (round(p[1], digits = 6), round(p[2], digits = 6))
@inline _vkey(p::NTuple{3,Float64}) = (round(p[1], digits = 6), round(p[2], digits = 6),
                                       round(p[3], digits = 6))

function _push_vertex!(verts::Vector{NTuple{Dp,Float64}}, dict, pt::NTuple{Dp,Float64}) where {Dp}
    k = _vkey(pt)
    ip = get(dict, k, Int32(0))
    if ip == 0
        push!(verts, pt)
        ip = Int32(length(verts))
        dict[k] = ip
    end
    return ip
end

"""
    refine_uniform(md, level) -> MeshData

Uniformly refine every Quad4 cell into `2^level × 2^level` children (level 0
returns the input). New vertices are merged by their physical coordinates, so
adjacent parents share their edge nodes; boundary physical tags are inherited by
the child boundary edges. Works for flat (Dp = 2) and embedded (Dp = 3, shell)
meshes.
"""
function refine_uniform(md::MeshData{2,Dp,Quad4,TF}, level::Integer) where {Dp,TF}
    level <= 0 && return md
    m = md.mesh
    t = md.topology
    n = 1 << level
    nc = ncell(m)
    Dc = 2
    cell_tags_parent = t.labels.d_to_dface_to_entity[Dc+1]

    verts = Vector{NTuple{Dp,Float64}}()
    sizehint!(verts, nnode(m) + 4 * nc * (n * n))
    dict = Dict{NTuple{Dp,Float64},Int32}()
    # seed with the parent vertices (all of them; unused ones are harmless)
    for ip = 1:nnode(m)
        _push_vertex!(verts, dict, ntuple(d -> Float64(m.coords[d, ip]), Dp))
    end

    child_cells = Vector{Vector{Int32}}()
    child_tags = Int32[]
    for iel = 1:nc
        ids = m.cells[iel]
        p1 = ntuple(d -> Float64(m.coords[d, ids[1]]), Dp)
        p2 = ntuple(d -> Float64(m.coords[d, ids[2]]), Dp)
        p3 = ntuple(d -> Float64(m.coords[d, ids[3]]), Dp)
        p4 = ntuple(d -> Float64(m.coords[d, ids[4]]), Dp)
        # bilinear map of the parent reference square (u, v) in [0,1]^2
        bl = function (u, v)
            ntuple(d -> (1-u)*(1-v)*p1[d] + u*(1-v)*p2[d] + u*v*p3[d] + (1-u)*v*p4[d], Dp)
        end
        tag = cell_tags_parent[iel]
        for b = 0:n-1, a = 0:n-1
            u0 = a / n; u1 = (a + 1) / n
            v0 = b / n; v1 = (b + 1) / n
            q = (bl(u0,v0), bl(u1,v0), bl(u1,v1), bl(u0,v1))
            ids4 = Int32[]
            for pt in q
                push!(ids4, _push_vertex!(verts, dict, pt))
            end
            push!(child_cells, ids4)
            push!(child_tags, tag)
        end
    end

    coords = Matrix{TF}(undef, Dp, length(verts))
    for (i, p) in enumerate(verts), d = 1:Dp
        coords[d, i] = TF(p[d])
    end

    # Inherit boundary tags: a refined boundary edge inherits the tag of the
    # parent boundary segment that contains its midpoint.
    scale = maximum(abs, coords)
    tol = 1e-9 * max(scale, 1.0)
    parent_bedges = Tuple{NTuple{2,NTuple{Dp,Float64}},Int32}[]
    for f in t.boundary
        tag = face_tag(t, f)
        tag > 0 || continue
        a, b = t.edges[f][1], t.edges[f][2]
        pa = ntuple(d -> Float64(m.coords[d, a]), Dp)
        pb = ntuple(d -> Float64(m.coords[d, b]), Dp)
        push!(parent_bedges, ((pa, pb), tag))
    end

    # build topology without tags first, then assign boundary tags geometrically
    placeholder_nper = [size(coords, 2), 0, length(child_cells)]
    placeholder = FaceLabeling(placeholder_nper; tag_to_name = t.labels.tag_to_name)
    m0 = Mesh(coords, ConnTable(child_cells; T = Int32), Quad4(), placeholder)
    t0 = build_topology(m0, Quad4(), Dict{Int32,Int32}(),
                        Dict{Tuple{Int32,Int32},Int32}(), Dict{Tuple,Int32}(),
                        child_tags; tag_to_name = t.labels.tag_to_name)

    edge_tags = Dict{Tuple{Int32,Int32},Int32}()
    for f in t0.boundary
        a, b = t0.edges[f][1], t0.edges[f][2]
        pa = ntuple(d -> Float64(coords[d, a]), Dp)
        pb = ntuple(d -> Float64(coords[d, b]), Dp)
        pm = ntuple(d -> 0.5 * (pa[d] + pb[d]), Dp)
        tag = Int32(0)
        for ((qa, qb), ttag) in parent_bedges
            if _point_on_segment(pm, qa, qb, tol)
                tag = ttag
                break
            end
        end
        tag > 0 && (edge_tags[_key2(a, b)] = tag)
    end

    raw = RawMesh(2, Dp, Quad4(), coords, child_cells, child_tags,
                  Dict{Int32,Int32}(), edge_tags, Dict{Tuple,Int32}(),
                  t.labels.tag_to_name)
    return mesh_data(raw)
end

function _point_on_segment(p, a, b, tol)
    ab = ntuple(d -> b[d] - a[d], length(p))
    ap = ntuple(d -> p[d] - a[d], length(p))
    denom = sum(x -> x*x, ab)
    t = denom > 0 ? sum(ap[d] * ab[d] for d in eachindex(ab)) / denom : 0.0
    (t < -tol || t > 1 + tol) && return false
    proj = ntuple(d -> a[d] + t * ab[d], length(p))
    return sqrt(sum((p[d] - proj[d])^2 for d in eachindex(p))) <= tol
end

# convenience alias kept close to the Jexpresso vocabulary
refine_uniform_quad(md, level) = refine_uniform(md, level)
