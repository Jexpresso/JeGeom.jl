# Periodic non-conforming faces (scheme :ncf): marking is no longer coupled
# across periodic seams, balance keeps only 2:1, and face_neighbors /
# interpolation weights handle coarse-fine periodic interfaces.

@testset "ncf periodic forest 2d" begin
    mdp, per = _forest_fixture()
    if JeGeom.nranks(CTX) != 1
        @test true
        return
    end
    Fq = JeGeom.QuadForest(mdp, per; scheme = :ncf)
    Fp = JeGeom.P4estForest(mdp, CTX; per = per, scheme = :ncf)
    lv = JeGeom.forest_leaves(Fp)
    Fv = JeGeom.forest_from_cells(mdp, per, lv; scheme = :ncf)
    target = [c for c in lv if _nperiodic_faces(Fv, c) == 1][1]
    relq = JeGeom.refine!(Fq, [target]; periodic = true)
    relp = JeGeom.refine!(Fp, [target]; periodic = true)
    @test length(relq) == 4                 # no partner closure in :ncf
    @test length(relp) == 4
    @test JeGeom.nleaves(Fp) == 259
    @test JeGeom.nleaves(Fq) == 259
    JeGeom.balance!(Fq)
    JeGeom.balance!(Fp)
    @test JeGeom.nleaves(Fq) == JeGeom.nleaves(Fp)

    # face tables agree between the p4est and reference backends
    lv = JeGeom.forest_leaves(Fp)
    Fv = JeGeom.forest_from_cells(mdp, per, lv; scheme = :ncf)
    key(nb) = (nb.tree, nb.face, nb.level, nb.lo, nb.hi, nb.scale, nb.shift)
    bad = 0
    nper = 0
    ncoarse = 0
    nfine = 0
    for c in lv, f = 0:3
        P = JeGeom.face_neighbors(Fp, c, f)
        Q = JeGeom.face_neighbors(Fv, c, f)
        sort([key(nb) for nb in P]) == sort([key(nb) for nb in Q]) || (bad += 1)
        k = JeGeom.face_kind(Fp, c, f)
        @test k == JeGeom.face_kind(Fv, c, f)
        k == :periodic && (nper += 1)
        for nb in P
            d = f >> 1
            ta = 2 - d                      # 1-based tangent scale index
            if k == :periodic && nb.level < c.level
                ncoarse += 1
                @test abs(abs(nb.scale[ta]) - 0.5) < 1e-12
            elseif k == :periodic && nb.level > c.level
                nfine += 1
                @test abs(abs(nb.scale[ta]) - 2.0) < 1e-12
            end
        end
    end
    @test bad == 0
    @test nper > 0
    @test ncoarse > 0
    @test nfine > 0
end

const _NCF_HEX_PTS = ((-1.0,-1.0,-1.0),(1.0,-1.0,-1.0),(1.0,1.0,-1.0),(-1.0,1.0,-1.0),
                      (-1.0,-1.0,1.0),(1.0,-1.0,1.0),(1.0,1.0,1.0),(-1.0,1.0,1.0))

function _ncf_hex_phys(cc, xi)
    w = ones(8)
    for k = 1:8, d = 1:3
        w[k] *= 0.5 * (1.0 + xi[d] * _NCF_HEX_PTS[k][d])
    end
    return vec(cc * w)
end

@testset "ncf periodic forest 3d" begin
    if JeGeom.nranks(CTX) != 1
        @test true
        return
    end
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2_ncf.msh"))
    mdb = JeGeom.read_gmsh(CTX, path)
    mb = JeGeom.domain(mdb)
    tb = JeGeom.topology(mdb)
    per = JeGeom.Periodicity([JeGeom.auto_periodic_pair(mb, tb, 1)])
    mdp = JeGeom.attach_periodicity(mdb, per)
    F = JeGeom.P4estForest(mdp, CTX; per = per, scheme = :ncf)
    lv = JeGeom.forest_leaves(F)
    ccd = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(F, c) for c in lv)
    c0 = [c for c in lv if minimum(ccd[JeGeom.cell_key(c)][1, :]) < 1e-9][1]
    JeGeom.refine!(F, [c0]; periodic = true)
    @test JeGeom.nleaves(F) == 15            # partner across the seam not refined
    JeGeom.balance!(F)
    @test JeGeom.nleaves(F) == 15
    @test !isempty(JeGeom._periodic_level_marks(F))   # 2:1 only, levels differ

    lv = JeGeom.forest_leaves(F)
    ccd = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(F, c) for c in lv)
    fine = [c for c in lv if minimum(ccd[JeGeom.cell_key(c)][1, :]) < 1e-9 &&
                            c.level == 1]
    @test length(fine) == 4
    c = fine[1]
    @test JeGeom.face_kind(F, c, 0) == :periodic
    nbs = JeGeom.face_neighbors(F, c, 0)
    @test length(nbs) == 1
    @test nbs[1].level == 0
    nb = nbs[1]
    coarse_cell = [x for x in lv if x.tree == nb.tree && x.level == 0][1]
    # fine -> coarse across the periodic seam: x=0 maps to x=2
    for ξ in ((-1.0, 0.3, -0.2), (-1.0, -0.5, 0.4))
        q = nb(ξ)
        x1 = _ncf_hex_phys(ccd[JeGeom.cell_key(c)], ξ)
        x2 = _ncf_hex_phys(ccd[JeGeom.cell_key(coarse_cell)], q)
        @test maximum(abs.((x1 .+ [2.0, 0.0, 0.0]) .- x2)) < 1e-9
    end
    # coarse -> fine: the coarse leaf's periodic face sees four fine neighbours
    fper = findfirst(f -> JeGeom.face_kind(F, coarse_cell, f) == :periodic, 0:5) - 1
    @test fper >= 0
    nbs2 = JeGeom.face_neighbors(F, coarse_cell, fper)
    @test length(nbs2) == 4
    @test all(n -> n.level == 1, nbs2)
    ccc = ccd[JeGeom.cell_key(coarse_cell)]
    fine_cells = [x for x in lv if x.level == 1]
    nfound = 0
    for nb2 in nbs2
        ξ = zeros(3)
        d = fper >> 1
        ξ[d+1] = (fper & 1) == 1 ? 1.0 : -1.0
        ta_ = [i for i in 0:2 if i != d]
        for k = 1:2
            ξ[ta_[k]+1] = 0.5 * (nb2.lo[ta_[k]+1] + nb2.hi[ta_[k]+1])
        end
        q = nb2((ξ[1], ξ[2], ξ[3]))
        @test maximum(abs, q) <= 1.0 + 1e-12
        x1 = _ncf_hex_phys(ccc, ξ)
        hits = 0
        for fc in fine_cells
            fc.tree == nb2.tree || continue
            x2 = _ncf_hex_phys(ccd[JeGeom.cell_key(fc)], q)
            maximum(abs.((x2 .+ [2.0, 0.0, 0.0]) .- x1)) < 1e-9 && (hits += 1)
        end
        @test hits == 1
        nfound += hits
    end
    @test nfound == 4
    JeGeom.destroy!(F)
end

@testset "face interpolation weights" begin
    basis = LGLBasis(3)
    G = basis.ngl
    xi = Float64.(collect(basis.ξ))
    if JeGeom.nranks(CTX) != 1
        @test true
        return
    end
    # 2D: same-level periodic faces and hanging (periodic and interior) faces
    mdp, per = _forest_fixture()
    F = JeGeom.P4estForest(mdp, CTX; per = per, scheme = :ncf)
    lv = JeGeom.forest_leaves(F)
    Fv0 = JeGeom.forest_from_cells(mdp, per, lv; scheme = :ncf)
    tgt = [c for c in lv if _nperiodic_faces(Fv0, c) == 1][1]
    JeGeom.refine!(F, [tgt]; periodic = true)
    JeGeom.balance!(F)
    P1(r) = 1.0 + 0.7r - 0.3r^2 + 0.2r^3
    nt = 0
    for (c, f, nb, _) in JeGeom._face_table(F)
        W = JeGeom.face_interpolation_weights(basis, nb, f)
        @test size(W) == (G, G)
        v = [P1(xi[a]) for a = 1:G]
        d = f >> 1
        dn = Int(nb.perm[d+1]) - 1
        tb = 1 - dn
        exp = zeros(G)
        for a = 1:G
            ξ = zeros(2)
            ξ[d+1] = (f & 1) == 1 ? 1.0 : -1.0
            ξ[1-d+1] = xi[a]
            q = nb((ξ[1], ξ[2]))
            exp[a] = P1(q[tb+1])
        end
        @test maximum(abs.(W * v .- exp)) < 1e-10
        nt += 1
    end
    @test nt > 1000
    JeGeom.destroy!(F)

    # 3D: hanging faces (interior and periodic)
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2_ncf_w.msh"))
    mdb = JeGeom.read_gmsh(CTX, path)
    mb = JeGeom.domain(mdb)
    tb3 = JeGeom.topology(mdb)
    per3 = JeGeom.Periodicity([JeGeom.auto_periodic_pair(mb, tb3, 1)])
    mdp3 = JeGeom.attach_periodicity(mdb, per3)
    F3 = JeGeom.P4estForest(mdp3, CTX; per = per3, scheme = :ncf)
    lv3 = JeGeom.forest_leaves(F3)
    ccd3 = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(F3, c) for c in lv3)
    c03 = [c for c in lv3 if minimum(ccd3[JeGeom.cell_key(c)][1, :]) < 1e-9][1]
    JeGeom.refine!(F3, [c03]; periodic = true)
    JeGeom.balance!(F3)
    P2(r1, r2) = 1.0 + r1 - 2r2 + r1*r2 - r1^2*r2 + 0.5r1*r2^2
    nt3 = 0
    nhang = 0
    for (c, f, nb, _) in JeGeom._face_table(F3)
        W = JeGeom.face_interpolation_weights(basis, nb, f)
        @test size(W) == (G * G, G * G)
        d = f >> 1
        dn = Int(nb.perm[d+1]) - 1
        ta = d == 0 ? (1, 2) : d == 1 ? (0, 2) : (0, 1)
        tb = dn == 0 ? (1, 2) : dn == 1 ? (0, 2) : (0, 1)
        v = zeros(G * G)
        for c2 = 1:G, c1 = 1:G
            v[c1 + G * (c2 - 1)] = P2(xi[c1], xi[c2])
        end
        exp = zeros(G * G)
        for b = 1:G, a = 1:G
            ξ = zeros(3)
            ξ[d+1] = (f & 1) == 1 ? 1.0 : -1.0
            ξ[ta[1]+1] = xi[a]
            ξ[ta[2]+1] = xi[b]
            q = nb((ξ[1], ξ[2], ξ[3]))
            exp[a + G * (b - 1)] = P2(q[tb[1]+1], q[tb[2]+1])
        end
        @test maximum(abs.(W * v .- exp)) < 1e-10
        nt3 += 1
        nb.level != c.level && (nhang += 1)
    end
    @test nt3 >= 80
    @test nhang > 0
    JeGeom.destroy!(F3)
end
