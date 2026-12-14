# SEM high-order mesh: LGL nodes on unique edges and element interiors.
# Numbering: linear vertices, then edge interiors, then cell interiors.
# conn[iel,i,j] has corners (1,1),(ngl,1),(ngl,ngl),(1,ngl) in file order.

export HighOrderMesh, build_high_order, npoin, nop, ngl
export ho_coords, ho_conn, ho_node, ho_cell_coords, ho_edge_nodes, ho_face_nodes

struct HighOrderMesh{Dc,Dp,CT<:AbstractCellType,TF<:AbstractFloat,Conn<:Array{Int32}}
    linear::Mesh{Dc,Dp,CT,TF}
    topology::Topology{Dc}
    basis::LGLBasis{TF}
    edge_nodes::Matrix{Int32}   # nedges × ngl, endpoints + interior nodes
    face_nodes::Array{Int32,3}  # nfaces × ngl × ngl (3D only, empty in 2D)
    coords::Matrix{TF}
    conn::Conn
end

npoin(hm::HighOrderMesh) = size(hm.coords, 2)
nop(hm::HighOrderMesh) = hm.basis.nop
ngl(hm::HighOrderMesh) = hm.basis.ngl
ho_edge_nodes(hm::HighOrderMesh) = hm.edge_nodes
ho_face_nodes(hm::HighOrderMesh) = hm.face_nodes
ho_coords(hm::HighOrderMesh) = hm.coords
ho_conn(hm::HighOrderMesh) = hm.conn

ho_node(hm::HighOrderMesh{2}, iel::Integer, i::Integer, j::Integer) = hm.conn[iel, i, j]
ho_node(hm::HighOrderMesh{3}, iel::Integer, i::Integer, j::Integer, k::Integer) = hm.conn[iel, i, j, k]

function ho_cell_coords(hm::HighOrderMesh{2,Dp}, iel::Integer) where {Dp}
    G = ngl(hm)
    out = Matrix{eltype(hm.coords)}(undef, Dp, G * G)
    k = 0
    for j = 1:G, i = 1:G
        k += 1
        ip = hm.conn[iel, i, j]
        @views out[:, k] .= hm.coords[:, ip]
    end
    return out
end

#---------------------------------------------------------------------------------
# 2D Quad4 high-order build
#---------------------------------------------------------------------------------
function build_high_order(md::MeshData{2,Dp,Quad4,TF}, nop_::Integer) where {Dp,TF}
    m = md.mesh
    t = md.topology
    nop_ >= 1 || error("JeGeom: nop must be >= 1.")
    b = LGLBasis(nop_; TF = TF)
    G = b.ngl
    nedge = nedges(t)
    nc = ncell(m)
    ninner = G - 2

    npoin_ = nnode(m) + nedge * ninner + nc * ninner * ninner
    coords = zeros(TF, Dp, npoin_)
    @views coords[:, 1:nnode(m)] .= m.coords

    # ---- edge nodes ----
    edge_node = Matrix{Int32}(undef, nedge, G)
    ip = nnode(m)
    for e = 1:nedge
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

    # ---- cells ----
    conn = Array{Int32,3}(undef, nc, G, G)
    for iel = 1:nc
        ids = m.cells[iel]
        conn[iel, 1, 1]       = ids[1]
        conn[iel, G, 1]       = ids[2]
        conn[iel, G, G]       = ids[3]
        conn[iel, 1, G]       = ids[4]

        # edges: local 1:(1,2) bottom, 2:(2,3) right, 3:(3,4) top, 4:(4,1) left
        for le = 1:4
            e = t.cell_edges[iel][le]
            s = t.cell_edge_orient[iel][le]
            for p = 2:G-1
                l = s > 0 ? p : (G + 1 - p)
                ipn = edge_node[e, l]
                if le == 1
                    conn[iel, p, 1] = ipn
                elseif le == 2
                    conn[iel, G, p] = ipn
                elseif le == 3
                    conn[iel, G + 1 - p, G] = ipn
                else
                    conn[iel, 1, G + 1 - p] = ipn
                end
            end
        end

        # interior: bilinear in the reference square
        p1 = @view m.coords[:, ids[1]]
        p2 = @view m.coords[:, ids[2]]
        p3 = @view m.coords[:, ids[3]]
        p4 = @view m.coords[:, ids[4]]
        for j = 2:G-1, i = 2:G-1
            ξ = b.ξ[i]; η = b.ξ[j]
            ip += 1
            conn[iel, i, j] = ip
            @views coords[:, ip] .= 0.25 .* (
                (1-ξ)*(1-η) .* p1 .+ (1+ξ)*(1-η) .* p2 .+
                (1+ξ)*(1+η) .* p3 .+ (1-ξ)*(1+η) .* p4)
        end
    end
    ip == npoin_ || error("JeGeom: high-order node count mismatch ($ip != $npoin_).")

    return HighOrderMesh(m, t, b, edge_node, Array{Int32}(undef, 0, 0, 0),
                         coords, conn)
end
