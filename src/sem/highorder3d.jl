# SEM high-order mesh for Hex8 cells.
# Numbering: vertices, then edge interiors, then face interiors, then cell
# interiors. Shared faces use one grid per unique face, so both incident cells
# see the same node ids under the square symmetry that maps their loops.

# (i, j, k) position of a Hex8 corner slot, with G points per direction.
@inline function _hex_corner_ijk(slot::Integer, G::Integer)
    slot == 1 && return (1, 1, 1)
    slot == 2 && return (G, 1, 1)
    slot == 3 && return (G, G, 1)
    slot == 4 && return (1, G, 1)
    slot == 5 && return (1, 1, G)
    slot == 6 && return (G, 1, G)
    slot == 7 && return (G, G, G)
    return (1, G, G)
end

@inline function _hex_edge_index(le::Integer, p::Integer, G::Integer)
    a, b = reference_edges(Hex8())[le]
    pa = _hex_corner_ijk(a, G)
    pb = _hex_corner_ijk(b, G)
    return ntuple(d -> pa[d] == pb[d] ? pa[d] :
                       (p == 1 ? pa[d] : (p == G ? pb[d] : (pb[d] > pa[d] ? p : G + 1 - p))), 3)
end

function build_high_order(md::MeshData{3,Dp,Hex8,TF}, nop_::Integer) where {Dp,TF}
    m = md.mesh
    t = md.topology
    nop_ >= 1 || error("JeGeom: nop must be >= 1.")
    b = LGLBasis(nop_; TF = TF)
    G = b.ngl
    ninner = G - 2
    ne = nedges(t)
    nf = nunique_faces(t)
    nc = ncell(m)
    nv = nnode(m)
    npoin_ = nv + ne * ninner + nf * ninner^2 + nc * ninner^3

    coords = zeros(TF, Dp, npoin_)
    @views coords[:, 1:nv] .= m.coords
    ip = nv

    edict = Dict{Tuple{Int32,Int32},Int32}()
    for e = 1:ne
        edict[_key2(t.edges[e][1], t.edges[e][2])] = Int32(e)
    end

    # ---- edge nodes ----
    edge_node = Matrix{Int32}(undef, ne, G)
    for e = 1:ne
        a, bb = t.edges[e][1], t.edges[e][2]
        edge_node[e, 1] = a
        edge_node[e, G] = bb
        pa = @view m.coords[:, a]
        pb = @view m.coords[:, bb]
        for l = 2:G-1
            ξ = b.ξ[l]
            ip += 1
            edge_node[e, l] = ip
            @views coords[:, ip] .= 0.5 * (1 - ξ) .* pa .+ 0.5 * (1 + ξ) .* pb
        end
    end

    # ---- face grids (canonical loop = loop of the first incident cell) ----
    face_node = Array{Int32,3}(undef, nf, G, G)
    for f = 1:nf
        c1 = t.face_cells[f][1]
        lf1 = t.face_cell_local[f][1]
        slots = reference_faces(Hex8())[lf1]
        L = ntuple(k -> m.cells[c1][slots[k]], 4)
        face_node[f, 1, 1] = L[1]
        face_node[f, G, 1] = L[2]
        face_node[f, G, G] = L[3]
        face_node[f, 1, G] = L[4]

        # sides: (1-2) bottom, (2-3) right, (3-4) top, (4-1) left
        for (k, (ka, kb)) in enumerate(((1, 2), (2, 3), (3, 4), (4, 1)))
            e = Int(edict[_key2(L[ka], L[kb])])
            first = t.edges[e][1]
            for l = 2:G-1
                lv = L[ka] == first ? l : G + 1 - l
                ipn = edge_node[e, lv]
                if k == 1
                    face_node[f, l, 1] = ipn
                elseif k == 2
                    face_node[f, G, l] = ipn
                elseif k == 3
                    face_node[f, G + 1 - l, G] = ipn
                else
                    face_node[f, 1, G + 1 - l] = ipn
                end
            end
        end

        p1 = @view m.coords[:, L[1]]
        p2 = @view m.coords[:, L[2]]
        p3 = @view m.coords[:, L[3]]
        p4 = @view m.coords[:, L[4]]
        for bb = 2:G-1, a = 2:G-1
            u = (a - 1) / (G - 1)
            v = (bb - 1) / (G - 1)
            ip += 1
            face_node[f, a, bb] = ip
            @views coords[:, ip] .= (1-u)*(1-v) .* p1 .+ u*(1-v) .* p2 .+
                                    u*v .* p3 .+ (1-u)*v .* p4
        end
    end

    # ---- cells ----
    conn = Array{Int32,4}(undef, nc, G, G, G)
    for iel = 1:nc
        ids = m.cells[iel]
        for slot = 1:8
            ijk = _hex_corner_ijk(slot, G)
            conn[iel, ijk...] = ids[slot]
        end
        for le = 1:12
            e = t.cell_edges[iel][le]
            s = t.cell_edge_orient[iel][le]
            for p = 2:G-1
                l = s > 0 ? p : G + 1 - p
                ijk = _hex_edge_index(le, p, G)
                conn[iel, ijk...] = edge_node[e, l]
            end
        end
        for lf = 1:6
            f = t.cell_faces[iel][lf]
            slots = reference_faces(Hex8())[lf]
            Lc = ntuple(k -> ids[slots[k]], 4)
            Cc = (face_node[f, 1, 1], face_node[f, G, 1],
                  face_node[f, G, G], face_node[f, 1, G])
            t4 = d4_between(Lc, Cc, G)
            for bb = 2:G-1, a = 2:G-1
                u, v = d4_apply(t4, a - 1, bb - 1, G)
                ijk = cell_face_index(Hex8(), lf, a, bb, G)
                conn[iel, ijk...] = face_node[f, u + 1, v + 1]
            end
        end
        p = ntuple(slot -> @view(m.coords[:, ids[slot]]), 8)
        for k = 2:G-1, j = 2:G-1, i = 2:G-1
            u = (i - 1) / (G - 1)
            v = (j - 1) / (G - 1)
            w = (k - 1) / (G - 1)
            ip += 1
            conn[iel, i, j, k] = ip
            q = zeros(eltype(coords), Dp)
            for d = 1:Dp
                q[d] = (1-u)*(1-v)*(1-w)*p[1][d] + u*(1-v)*(1-w)*p[2][d] +
                       u*v*(1-w)*p[3][d] + (1-u)*v*(1-w)*p[4][d] +
                       (1-u)*(1-v)*w*p[5][d] + u*(1-v)*w*p[6][d] +
                       u*v*w*p[7][d] + (1-u)*v*w*p[8][d]
            end
            for d = 1:Dp
                coords[d, ip] = q[d]
            end
        end
    end
    ip == npoin_ || error("JeGeom: high-order node count mismatch ($ip != $npoin_).")

    return HighOrderMesh(m, t, b, edge_node, face_node, coords, conn)
end
