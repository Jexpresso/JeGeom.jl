@testset "gmsh reader" begin
    # North Atlantic shell: MSH 2.2, 2D quads embedded in 3D
    na = JeGeom.read_gmsh(CTX, NA_MSH)
    m = JeGeom.domain(na)
    @test m isa JeGeom.Mesh{2,3,JeGeom.Quad4,Float64}
    @test JeGeom.nnode(m) == 28571
    @test JeGeom.ncell(m) == 26968
    names = JeGeom.labels(m).tag_to_name
    @test "coast" in names
    @test "south" in names
    @test "north" in names

    # theta: MSH 4.1, 10x10 quads
    th = JeGeom.read_gmsh(CTX, THETA_MSH)
    mt = JeGeom.domain(th)
    @test mt isa JeGeom.Mesh{2,2,JeGeom.Quad4,Float64}
    @test JeGeom.nnode(mt) == 121
    @test JeGeom.ncell(mt) == 100

    # 3D hex block
    hx = JeGeom.read_gmsh(CTX, HEX3D_MSH)
    mh = JeGeom.domain(hx)
    @test mh isa JeGeom.Mesh{3,3,JeGeom.Hex8,Float64}
    @test JeGeom.nnode(mh) == 64
    @test JeGeom.ncell(mh) == 27

    # deterministic: reading twice gives identical coordinates and cells
    na2 = JeGeom.read_gmsh(CTX, NA_MSH)
    @test JeGeom.coords(JeGeom.domain(na2)) == JeGeom.coords(m)
    @test JeGeom.cells(JeGeom.domain(na2)).data == JeGeom.cells(m).data
end
