@testset "spherical shell" begin
    na = JeGeom.read_gmsh(CTX, NA_MSH)
    m = JeGeom.domain(na)
    R0 = JeGeom.shell_radius(m)
    @test R0 ≈ 6.37122e6 rtol = 1e-7

    hm = JeGeom.build_high_order(na, 4)
    R, lon, lat = JeGeom.project_to_shell!(hm)
    @test R ≈ R0
    # every node is on the sphere to round-off
    rmax = 0.0
    for ip = 1:JeGeom.npoin(hm)
        r = sqrt(sum(abs2, view(hm.coords, :, ip)))
        rmax = max(rmax, abs(r - R))
    end
    @test rmax <= 1e-6 * R
    # chord points inside the sphere can sit slightly ABOVE the parallel of
    # their endpoints (same z, smaller cylindrical radius): a 200 km boundary
    # edge bows ~750 m in latitude before the exact-geometry snap. The snap
    # below puts the wall nodes exactly on 75N.
    @test minimum(lat) >= deg2rad(-20) - 1e-3
    @test maximum(lat) <= deg2rad(75) + 1e-3

    # the 75N wall: snap the "north" boundary edges and check their nodes
    tag = findfirst(==("north"), JeGeom.labels(m).tag_to_name)
    ns = JeGeom.snap_boundary_to_latitude!(hm, tag, deg2rad(75))
    @test ns > 0
    t = JeGeom.topology(na)
    G = JeGeom.ngl(hm)
    checked = 0
    for f in t.boundary
        JeGeom.face_tag(t, f) == tag || continue
        for iel in JeGeom.face_cells(t, f)
            le = findfirst(==(f), [JeGeom.cell_edges(t, iel)[k] for k = 1:4])
            ips = le == 1 ? [hm.conn[iel, i, 1] for i = 1:G] :
                  le == 2 ? [hm.conn[iel, G, i] for i = 1:G] :
                  le == 3 ? [hm.conn[iel, G + 1 - i, G] for i = 1:G] :
                            [hm.conn[iel, 1, G + 1 - i] for i = 1:G]
            for ip in ips
                lat_i = asin(clamp(hm.coords[3, ip] / R, -1.0, 1.0))
                @test abs(lat_i - deg2rad(75)) <= 1e-12
                checked += 1
            end
        end
    end
    @test checked > 0

    # grid validity
    Jmin, Jmax, _ = JeGeom.jacobian_range(hm)
    @test Jmin > 0
    @test Jmax > Jmin
end
