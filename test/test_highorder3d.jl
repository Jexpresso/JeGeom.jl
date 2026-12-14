# Hex8 SEM high-order mesh: counts, shared edges/faces, corner convention.

function _hex_face_node_ok(hm)
    m = hm.linear
    t = hm.topology
    G = JeGeom.ngl(hm)
    fn = hm.face_nodes
    for iel = 1:JeGeom.ncell(m), lf = 1:6
        f = t.cell_faces[iel][lf]
        slots = JeGeom.reference_faces(JeGeom.Hex8())[lf]
        Lc = ntuple(k -> m.cells[iel][slots[k]], 4)
        Cc = (fn[f, 1, 1], fn[f, G, 1], fn[f, G, G], fn[f, 1, G])
        t4 = JeGeom.d4_between(Lc, Cc, G)
        for bb = 1:G, a = 1:G
            u, v = JeGeom.d4_apply(t4, a - 1, bb - 1, G)
            ijk = JeGeom.cell_face_index(JeGeom.Hex8(), lf, a, bb, G)
            hm.conn[iel, ijk...] == fn[f, u+1, v+1] || return false
        end
    end
    return true
end

@testset "hex8 high order" begin
    md = JeGeom.read_gmsh(CTX, HEX3D_MSH)
    m = JeGeom.domain(md)
    t = JeGeom.topology(md)
    @test JeGeom.ncell(m) == 27
    @test JeGeom.nnode(m) == 64
    @test JeGeom.nedges(t) == 144
    @test JeGeom.nunique_faces(t) == 108

    for (nop, npoin_) in ((1, 64), (2, 343), (3, 1000))
        hm = JeGeom.build_high_order(md, nop)
        @test JeGeom.npoin(hm) == npoin_
        @test _hex_face_node_ok(hm)
        # corner convention
        G = JeGeom.ngl(hm)
        for iel = 1:JeGeom.ncell(m)
            for slot = 1:8
                ijk = JeGeom._hex_corner_ijk(slot, G)
                @test hm.conn[iel, ijk...] == m.cells[iel][slot]
            end
        end
        # no two nodes at the same point in this flat box
        c = hm.coords
        pts = Set((round(c[1, ip], digits = 10), round(c[2, ip], digits = 10),
                   round(c[3, ip], digits = 10)) for ip in 1:JeGeom.npoin(hm))
        @test length(pts) == npoin_
    end

    # each interior face is shared by exactly two cells; boundary by one
    hm = JeGeom.build_high_order(md, 2)
    for f = 1:JeGeom.nunique_faces(t)
        n = length(t.face_cells[f])
        @test n == (f in t.boundary ? 1 : 2)
    end
end
