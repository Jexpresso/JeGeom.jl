# 3D periodicity on Hex8 meshes: face pairing through a square symmetry (D4)
# and node/DOF maps. The face grid of a HighOrderMesh makes one loop cover
# corners, edge nodes and face interiors.

export PeriodicFacePair, periodic_face_pairs

struct PeriodicFacePair
    face_a::Int32
    face_b::Int32
    d4::NTuple{3,Bool}   # maps the face_a grid onto the face_b grid
end

# Ordered corner loop of a Hex8 face, taken from its first incident cell.
function _face_loop(m::Mesh{3,Dp,Hex8}, topo::Topology{3}, f::Integer) where {Dp}
    c = topo.face_cells[f][1]
    lf = topo.face_cell_local[f][1]
    slots = reference_faces(Hex8())[lf]
    return ntuple(k -> m.cells[c][slots[k]], 4)
end

"""
    periodic_face_pairs(mesh, topology, periodicity) -> Vector{PeriodicFacePair}

Match boundary faces across each periodic transform by their corner sets, and
record the square symmetry between the two cells' face loops.
"""
function periodic_face_pairs(m::Mesh{3,Dp,Hex8}, topo::Topology{3},
                             per::Periodicity) where {Dp}
    scale = max(maximum(abs, m.coords), 1.0)
    tol = 1e-8 * scale
    out = PeriodicFacePair[]
    seen = Set{Tuple{Int32,Int32}}()
    for pair in per.pairs
        faces_a = Int32[f for f in topo.boundary if face_tag(topo, f) == pair.tag_a]
        isempty(faces_a) && continue
        faces_b = pair.tag_b == pair.tag_a ? faces_a :
                  Int32[f for f in topo.boundary if face_tag(topo, f) == pair.tag_b]
        isempty(faces_b) && continue
        bkey = Dict{NTuple{4,NTuple{3,Int64}},Int32}()
        for f in faces_b
            ks = sort!([_pkey3(_pt3(m, ip), tol) for ip in topo.faces[f]])
            bkey[NTuple{4,NTuple{3,Int64}}(ks)] = f
        end
        for fa in faces_a
            la = _face_loop(m, topo, fa)
            ks = sort!([_pkey3(_apply_pair(pair, _pt3(m, ip)), tol) for ip in la])
            fb = get(bkey, NTuple{4,NTuple{3,Int64}}(ks), Int32(0))
            (fb == 0 || fb == fa) && continue
            key = (min(fa, fb), max(fa, fb))
            key in seen && continue
            lb = _face_loop(m, topo, fb)
            perm = ntuple(4) do j
                q = _apply_pair(pair, _pt3(m, la[j]))
                k = findfirst(kk -> _close(q, _pt3(m, lb[kk]), tol), 1:4)
                k === nothing && error("JeGeom: periodic_face_pairs: corner mismatch.")
                k
            end
            push!(seen, key)
            push!(out, PeriodicFacePair(fa, fb, d4_from_perm(perm)))
        end
    end
    return out
end

function build_periodic_dof_map(m::Mesh{3,Dp,Hex8}, topo::Topology{3},
                                per::Periodicity) where {Dp}
    uf = _UnionFind(nnode(m))
    for pp in periodic_face_pairs(m, topo, per)
        la = _face_loop(m, topo, pp.face_a)
        lb = _face_loop(m, topo, pp.face_b)
        perm = d4_corner_perm(pp.d4)
        for j = 1:4
            _union!(uf, la[j], lb[perm[j]])
        end
    end
    return _compress(uf)
end

function build_periodic_dof_map(hm::HighOrderMesh{3,Dp,Hex8,TF},
                                per::Periodicity) where {Dp,TF}
    G = ngl(hm)
    fn = hm.face_nodes
    uf = _UnionFind(npoin(hm))
    for pp in periodic_face_pairs(hm.linear, hm.topology, per)
        for b = 1:G, a = 1:G
            u, v = d4_apply(pp.d4, a - 1, b - 1, G)
            _union!(uf, fn[pp.face_a, a, b], fn[pp.face_b, u + 1, v + 1])
        end
    end
    return _compress(uf)
end
