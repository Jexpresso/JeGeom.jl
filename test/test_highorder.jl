@testset "high-order mesh" begin
    th = JeGeom.read_gmsh(CTX, THETA_MSH)
    hm = JeGeom.build_high_order(th, 4)
    @test JeGeom.nop(hm) == 4
    @test JeGeom.ngl(hm) == 5
    # V + (ngl-2) E + (ngl-2)^2 C
    @test JeGeom.npoin(hm) == 121 + 3*220 + 9*100
    # corners keep their linear ids
    @test hm.conn[1, 1, 1] == JeGeom.cells(JeGeom.domain(th))[1][1]
    @test hm.conn[1, 5, 1] == JeGeom.cells(JeGeom.domain(th))[1][2]

    # shared edges: both cells must see exactly the same 5 nodes (up to reversal)
    t = JeGeom.topology(th)
    function edge_nodes_of(hm, iel, le)
        G = JeGeom.ngl(hm)
        le == 1 && return [hm.conn[iel, i, 1] for i = 1:G]
        le == 2 && return [hm.conn[iel, G, i] for i = 1:G]
        le == 3 && return [hm.conn[iel, G + 1 - i, G] for i = 1:G]
        return [hm.conn[iel, 1, G + 1 - i] for i = 1:G]
    end
    nshared = 0
    for f = 1:JeGeom.nedges(t)
        cs = JeGeom.face_cells(t, f)
        length(cs) == 2 || continue
        c1, c2 = cs[1], cs[2]
        le1 = findfirst(==(f), [JeGeom.cell_edges(t, c1)[k] for k = 1:4])
        le2 = findfirst(==(f), [JeGeom.cell_edges(t, c2)[k] for k = 1:4])
        a = edge_nodes_of(hm, c1, le1)
        b = edge_nodes_of(hm, c2, le2)
        @test a == b || a == reverse(b)
        nshared += 1
    end
    @test nshared == 180

    # North Atlantic shell, nop = 4: reference node count
    na = JeGeom.read_gmsh(CTX, NA_MSH)
    hna = JeGeom.build_high_order(na, 4)
    @test JeGeom.npoin(hna) == 28571 + 3*55544 + 9*26968
end

