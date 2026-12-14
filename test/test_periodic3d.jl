# 3D periodicity: face D4 pairing and DOF maps on a small periodic hex box.

function _write_periodic_box(path; n = 2)
    N = n + 1
    nid(i, j, k) = 1 + i + N * j + N * N * k
    nodes = String[]
    for k = 0:n, j = 0:n, i = 0:n
        push!(nodes, "$(nid(i,j,k)) $i $j $k")
    end
    elems = String[]
    eid = 0
    # hexes (type 5), physical 3
    for k = 0:n-1, j = 0:n-1, i = 0:n-1
        c = [nid(i,j,k), nid(i+1,j,k), nid(i+1,j+1,k), nid(i,j+1,k),
             nid(i,j,k+1), nid(i+1,j,k+1), nid(i+1,j+1,k+1), nid(i,j+1,k+1)]
        push!(elems, "$(eid += 1) 5 2 3 1 $(join(c, " "))")
    end
    q(tag, x0, x1, x2, x3) = (eid += 1;
        push!(elems, "$eid 3 2 $tag 1 $x0 $x1 $x2 $x3"))
    # x = 0 and x = n faces: physical 1 (periodicx)
    for k = 0:n-1, j = 0:n-1
        q(1, nid(0,j,k), nid(0,j+1,k), nid(0,j+1,k+1), nid(0,j,k+1))
        q(1, nid(n,j,k), nid(n,j+1,k), nid(n,j+1,k+1), nid(n,j,k+1))
    end
    # other sides: physical 2 (walls)
    for k = 0:n-1, i = 0:n-1
        q(2, nid(i,0,k), nid(i+1,0,k), nid(i+1,0,k+1), nid(i,0,k+1))
        q(2, nid(i,n,k), nid(i+1,n,k), nid(i+1,n,k+1), nid(i,n,k+1))
    end
    for j = 0:n-1, i = 0:n-1
        q(2, nid(i,j,0), nid(i+1,j,0), nid(i+1,j+1,0), nid(i,j+1,0))
        q(2, nid(i,j,n), nid(i+1,j,n), nid(i+1,j+1,n), nid(i,j+1,n))
    end
    open(path, "w") do io
        println(io, "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat")
        println(io, "\$PhysicalNames\n3\n1 1 \"periodicx\"\n2 2 \"walls\"\n3 3 \"volume\"\n\$EndPhysicalNames")
        println(io, "\$Nodes\n$(length(nodes))")
        foreach(l -> println(io, l), nodes)
        println(io, "\$EndNodes\n\$Elements\n$(length(elems))")
        foreach(l -> println(io, l), elems)
        println(io, "\$EndElements")
    end
    return path
end

@testset "periodic hex box" begin
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2.msh"))
    md = JeGeom.read_gmsh(CTX, path)
    m = JeGeom.domain(md)
    t = JeGeom.topology(md)
    @test JeGeom.ncell(m) == 8
    @test JeGeom.nnode(m) == 27

    px = JeGeom.auto_periodic_pair(m, t, 1)
    @test px !== nothing
    @test px.shift == (2.0, 0.0, 0.0)
    @test JeGeom.auto_periodic_pair(m, t, 2) === nothing

    per = JeGeom.Periodicity([px])
    pairs = JeGeom.periodic_face_pairs(m, t, per)
    @test length(pairs) == 4
    @test all(pp -> pp.d4 isa NTuple{3,Bool}, pairs)

    dof, nd = JeGeom.build_periodic_dof_map(m, t, per)
    @test nd == 18                    # 3 x 3 nodes on each of the two sides merge

    c = JeGeom.coords(m)
    f = [cos(2π * c[1, ip] / 2) for ip in 1:JeGeom.nnode(m)]
    @test _orbit_spread(f, dof) < 1e-12

    hm = JeGeom.build_high_order(md, 2)   # G = 3
    @test JeGeom.npoin(hm) == 125
    hdof, hnd = JeGeom.build_periodic_dof_map(hm, per)
    @test hnd == 125 - 25    # 5 x 5 grid nodes on each x face
    hc = JeGeom.ho_coords(hm)
    fh = [cos(2π * hc[1, ip] / 2) for ip in 1:JeGeom.npoin(hm)]
    @test _orbit_spread(fh, hdof) < 1e-12
end
