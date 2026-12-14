@testset "topology" begin
    # theta 10x10 quad grid: V=121, E=220, boundary edges=40
    th = JeGeom.read_gmsh(CTX, THETA_MSH)
    t = JeGeom.topology(th)
    @test JeGeom.nedges(t) == 220
    @test JeGeom.nunique_faces(t) == 220          # 2D: faces are edges
    @test JeGeom.nboundary_faces(t) == 40

    # every interior edge has two cells, every boundary edge one
    counts = [length(JeGeom.face_cells(t, f)) for f in 1:JeGeom.nedges(t)]
    @test count(==(2), counts) == 180
    @test count(==(1), counts) == 40

    # 3D hex block 3x3x3: E=144, faces=108, boundary faces=54
    hx = JeGeom.read_gmsh(CTX, HEX3D_MSH)
    th3 = JeGeom.topology(hx)
    @test JeGeom.nedges(th3) == 144
    @test JeGeom.nunique_faces(th3) == 108
    @test JeGeom.nboundary_faces(th3) == 54

    # NA shell: boundary edges = the 3216 physical line elements
    na = JeGeom.read_gmsh(CTX, NA_MSH)
    tn = JeGeom.topology(na)
    @test JeGeom.nedges(tn) == 55544
    @test JeGeom.nboundary_faces(tn) == 3216
end
