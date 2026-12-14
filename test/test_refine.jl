@testset "uniform refinement" begin
    # theta 10x10 -> 20x20
    th = JeGeom.read_gmsh(CTX, THETA_MSH)
    th1 = JeGeom.refine_uniform(th, 1)
    @test JeGeom.ncell(JeGeom.domain(th1)) == 400
    @test JeGeom.nnode(JeGeom.domain(th1)) == 441
    @test JeGeom.nedges(JeGeom.topology(th1)) == 840
    @test JeGeom.nboundary_faces(JeGeom.topology(th1)) == 80
    # refinement is idempotent at level 0
    th0 = JeGeom.refine_uniform(th, 0)
    @test JeGeom.ncell(JeGeom.domain(th0)) == 100

    # North Atlantic: level 1 has V0 + E0 + C0 vertices (midpoints + centres)
    na = JeGeom.read_gmsh(CTX, NA_MSH)
    m = JeGeom.domain(na)
    V0, E0, C0 = JeGeom.nnode(m), JeGeom.nedges(JeGeom.topology(na)), JeGeom.ncell(m)
    na1 = JeGeom.refine_uniform(na, 1)
    m1 = JeGeom.domain(na1)
    @test JeGeom.ncell(m1) == 4 * C0
    @test JeGeom.nnode(m1) == V0 + E0 + C0
    @test JeGeom.nedges(JeGeom.topology(na1)) == 2 * E0 + 4 * C0
    @test JeGeom.nboundary_faces(JeGeom.topology(na1)) == 2 * JeGeom.nboundary_faces(JeGeom.topology(na))
    # boundary tags survive: north still present with 2x the edges
    tag_n = findfirst(==("north"), JeGeom.labels(m1).tag_to_name)
    @test count(f -> JeGeom.face_tag(JeGeom.topology(na1), f) == tag_n,
                JeGeom.boundary_faces(JeGeom.topology(na1))) == 2 * 48

    # high-order on the refined shell: the node count Jexpresso's AMR grid reports
    hm1 = JeGeom.build_high_order(na1, 4)
    @test JeGeom.npoin(hm1) == V0 + E0 + C0 + 3 * (2 * E0 + 4 * C0) + 9 * 4 * C0
    # the refined vertices are on chords; project with the known radius
    R0 = JeGeom.shell_radius(m)
    R, _, _ = JeGeom.project_to_shell!(hm1; radius = R0)
    rmin = minimum(sqrt(sum(abs2, view(hm1.coords, :, ip))) for ip = 1:JeGeom.npoin(hm1))
    @test rmin ≈ R0 rtol = 1e-6
end
