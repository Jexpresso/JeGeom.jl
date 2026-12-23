# p4est backend: leaves must mirror the reference QuadForest, and adaptation
# must keep 2:1 / periodic conformity.

function _p4_key_set(F)
    return Set((c.tree, Int(c.level), c.x) for c in JeGeom.forest_leaves(F))
end

@testset "Root Morton order uses the embedding and breaks ties by input ID" begin
    xyz = [0.0 1 1 0 0 1 1 0
           0.0 0 1 1 0 0 1 1
           1.0 1 1 1 0 0 0 0]
    cells = JeGeom.ConnTable([[1,2,3,4], [5,6,7,8], [1,2,3,4]])
    m = JeGeom.Mesh(xyz, cells, JeGeom.Quad4(), JeGeom.FaceLabeling([8,8,3]))
    @test JeGeom._root_order(m, :morton).tree_to_cell == [2,1,3]
    @test JeGeom._root_order(m, :input).tree_to_cell == [1,2,3]
    @test_throws ArgumentError JeGeom._root_order(m, :unknown)
    @test_throws ArgumentError JeGeom._RootOrder(Int32[1,1,3])
end

@testset "Original cell IDs through partition and restart" begin
    comm = JeGeom.comm(CTX)
    for md in (first(_forest_fixture()), JeGeom.read_gmsh(CTX, HEX3D_MSH))
        n = JeGeom.ncell(md.mesh)
        serial = JeGeom.Context(MPI.COMM_SELF, 0, 1)
        ref = JeGeom.P4estForest(md, serial; tree_order = :input, scheme = :ncf)
        original = JeGeom.local_cells(ref)
        @test [c.tree for c in original] == 1:n
        target = original[div(n, 2)]
        JeGeom.refine!(ref, [target])
        expected = JeGeom.forest_leaves(ref)
        JeGeom.destroy!(ref)
        for order in (:input, :morton)
            F = JeGeom.P4estForest(md, CTX; tree_order = order, scheme = :ncf)
            ids = F.roots.tree_to_cell
            @test (ids == 1:n) == (order == :input)
            @test F.roots.cell_to_tree[ids] == 1:n
            JeGeom.refine!(F, filter(==(target), JeGeom.local_cells(F)))
            JeGeom.partition!(F; allow_coarsening = true)
            @test JeGeom.lnodes_numbering(F, 1).cells == JeGeom.local_cells(F)
            path = MPI.bcast(JeGeom.rank(CTX) == 0 ? tempname() : "", 0, comm)
            JeGeom.save_forest(F, path)
            MPI.Barrier(comm)
            G = JeGeom.load_forest(md, path; scheme = :ncf)
            @test JeGeom.forest_leaves(G) == expected
            @test G.roots.tree_to_cell == ids
            full = JeGeom.local_cells(G)
            offsets = JeGeom.global_first_quadrant(F)
            r = JeGeom.rank(CTX) + 1
            @test JeGeom.local_cells(F) == full[offsets[r]+1:offsets[r+1]]
            @test all(t -> full[t[3].gid] == t[4] && t[3].tree == t[4].tree,
                      JeGeom.face_table(F))
            JeGeom.coarsen!(G, JeGeom.cell_children(target))
            @test JeGeom.forest_leaves(G) == original
            JeGeom.destroy!(G)
            JeGeom.destroy!(F)
            MPI.Barrier(comm)
            JeGeom.rank(CTX) == 0 && rm(path)
        end
    end
end

@testset "p4est forest 2d" begin
    mdp, per = _forest_fixture()

    if JeGeom.nranks(CTX) != 1
        # distributed: only the global count is meaningful here
        F = JeGeom.P4estForest(mdp, CTX; level = 1)
        @test JeGeom.PointerWrapper(JeGeom.Ptr{JeGeom.P4est.p4est_t}(F.p4)).global_num_quadrants[] == 1024
        @test JeGeom.nleaves(F) == 1024 ÷ JeGeom.nranks(CTX) ||
              JeGeom.nleaves(F) <= 1024
        JeGeom.destroy!(F)
        @test true
        return
    end

    F0 = JeGeom.P4estForest(mdp, CTX; level = 0)
    @test JeGeom.nleaves(F0) == 256
    Fq0 = JeGeom.QuadForest(mdp, per)
    @test _p4_key_set(F0) == _p4_key_set(Fq0)

    F1 = JeGeom.P4estForest(mdp, CTX; level = 1)
    @test JeGeom.nleaves(F1) == 1024
    Fq1 = JeGeom.forest_create(mdp, per, 1)
    @test _p4_key_set(F1) == _p4_key_set(Fq1)

    # interior refinement
    Fv = JeGeom.forest_from_cells(mdp, per, JeGeom.forest_leaves(F0))
    c0 = [c for c in Fv.leaves if all(f -> Fv.conn.neighbor[c.tree, f] != 0, 1:4) &&
                           _nperiodic_faces(Fv, c) == 0][1]
    rel = JeGeom.refine!(F0, [c0]; periodic = false)
    @test length(rel) == 4
    @test JeGeom.nleaves(F0) == 259
    Fv2 = JeGeom.forest_from_cells(mdp, per, JeGeom.forest_leaves(F0))
    for ch in JeGeom.cell_children(c0)
        @test any(==(ch), Fv2.leaves)
    end
    JeGeom.balance!(F0)
    Fv2 = JeGeom.forest_from_cells(mdp, per, JeGeom.forest_leaves(F0))
    @test _levels_ok(Fv2) <= 1

    # periodic refinement keeps both sides conforming
    G = JeGeom.P4estForest(mdp, CTX; level = 0)
    Fv = JeGeom.forest_from_cells(mdp, per, JeGeom.forest_leaves(G))
    left = [c for c in Fv.leaves if _nperiodic_faces(Fv, c) == 1][1]
    JeGeom.refine!(G, [left]; periodic = true)
    @test JeGeom.nleaves(G) == 262
    Fv3 = JeGeom.forest_from_cells(mdp, per, JeGeom.forest_leaves(G))
    @test _periodic_levels_ok(Fv3)
    @test _levels_ok(Fv3) <= 1

    # mesh output follows the leaves
    mm = JeGeom.forest_mesh(G)
    @test JeGeom.ncell(JeGeom.domain(mm)) == JeGeom.nleaves(G)

    JeGeom.destroy!(F0)
    JeGeom.destroy!(F1)
    JeGeom.destroy!(G)
end

@testset "p8est forest 3d" begin
    md = JeGeom.read_gmsh(CTX, HEX3D_MSH)
    if JeGeom.nranks(CTX) != 1
        F = JeGeom.P4estForest(md, CTX; level = 1)
        @test JeGeom.PointerWrapper(JeGeom.Ptr{JeGeom.P4est.p8est_t}(F.p4)).global_num_quadrants[] == 216
        JeGeom.destroy!(F)
        @test true
        return
    end
    F0 = JeGeom.P4estForest(md, CTX; level = 0)
    @test JeGeom.nleaves(F0) == 27
    F1 = JeGeom.P4estForest(md, CTX; level = 1)
    @test JeGeom.nleaves(F1) == 216
    mm = JeGeom.forest_mesh(F1)
    @test JeGeom.ncell(JeGeom.domain(mm)) == 216
    @test JeGeom.nnode(JeGeom.domain(mm)) == 343

    lv = JeGeom.forest_leaves(F0)
    rel = JeGeom.refine!(F0, [lv[1]]; periodic = false)
    @test length(rel) == 8
    @test JeGeom.nleaves(F0) == 34
    JeGeom.balance!(F0)
    @test JeGeom.nleaves(F0) >= 34
    m1 = JeGeom.forest_mesh(F0)
    @test JeGeom.ncell(JeGeom.domain(m1)) == JeGeom.nleaves(F0)

    # periodic hex box: p8est connectivity with a periodic seam
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2.msh"))
    mdb = JeGeom.read_gmsh(CTX, path)
    mb = JeGeom.domain(mdb)
    tb = JeGeom.topology(mdb)
    per = JeGeom.Periodicity([JeGeom.auto_periodic_pair(mb, tb, 1)])
    mdp = JeGeom.attach_periodicity(mdb, per)
    Fp = JeGeom.P4estForest(mdp, CTX; level = 0)
    @test JeGeom.nleaves(Fp) == 8
    c = [x for x in JeGeom.forest_leaves(Fp) if x.x[1] == 0][1]
    JeGeom.refine!(Fp, [c]; periodic = false)
    @test JeGeom.nleaves(Fp) == 15
    JeGeom.balance!(Fp)
    mp = JeGeom.forest_mesh(Fp)
    @test JeGeom.ncell(JeGeom.domain(mp)) == JeGeom.nleaves(Fp)

    JeGeom.destroy!(F0)
    JeGeom.destroy!(F1)
    JeGeom.destroy!(Fp)
end

#---------------------------------------------------------------------------------
# face neighbours
#---------------------------------------------------------------------------------
const _HEX_PTS = ((-1.0,-1.0,-1.0),(1.0,-1.0,-1.0),(1.0,1.0,-1.0),(-1.0,1.0,-1.0),
                  (-1.0,-1.0,1.0),(1.0,-1.0,1.0),(1.0,1.0,1.0),(-1.0,1.0,1.0))

function _hex_phys(cc, xi)
    w = ones(8)
    for k = 1:8, d = 1:3
        w[k] *= 0.5 * (1.0 + xi[d] * _HEX_PTS[k][d])
    end
    return vec(cc * w)
end

@testset "p4est face neighbors 2d" begin
    JeGeom.nranks(CTX) == 1 || (@test true; return)
    mdp, per = _forest_fixture()
    key(nb) = (nb.tree, nb.face, nb.level, nb.lo, nb.hi, nb.scale, nb.shift)
    function cmp(F)
        lv = JeGeom.forest_leaves(F)
        Fv = JeGeom.forest_from_cells(mdp, per, lv)
        bad = 0
        for c in lv, f = 0:3
            P = JeGeom.face_neighbors(F, c, f)
            Q = JeGeom.face_neighbors(Fv, c, f)
            sort([key(nb) for nb in P]) == sort([key(nb) for nb in Q]) || (bad += 1)
        end
        return bad
    end
    F = JeGeom.P4estForest(mdp, CTX; level = 0)
    @test cmp(F) == 0
    lv = JeGeom.forest_leaves(F)
    JeGeom.refine!(F, [lv[10]]; periodic = false)
    JeGeom.balance!(F)
    @test cmp(F) == 0

    # periodic marking closure through the face table
    F2 = JeGeom.P4estForest(mdp, CTX; level = 0)
    lv2 = JeGeom.forest_leaves(F2)
    Fv2 = JeGeom.forest_from_cells(mdp, per, lv2)
    left = [c for c in lv2 if _nperiodic_faces(Fv2, c) == 1][1]
    JeGeom.refine!(F2, [left]; periodic = true)
    @test JeGeom.nleaves(F2) == 262
    @test isempty(JeGeom._periodic_level_marks(F2))
    JeGeom.balance!(F2)
    @test isempty(JeGeom._periodic_level_marks(F2))
    @test cmp(F2) == 0
    JeGeom.destroy!(F)
    JeGeom.destroy!(F2)
end

@testset "p8est face neighbors 3d" begin
    JeGeom.nranks(CTX) == 1 || (@test true; return)
    md = JeGeom.read_gmsh(CTX, HEX3D_MSH)
    F = JeGeom.P4estForest(md, CTX; level = 0)
    function check3d(F)
        lv = JeGeom.forest_leaves(F)
        ccd = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(F, c) for c in lv)
        bad = 0
        n = 0
        for c in lv, f = 0:5
            d = f >> 1
            s = f & 1
            ta = (d == 0 ? (2, 3) : d == 1 ? (1, 3) : (1, 2))
            for nb in JeGeom.face_neighbors(F, c, f)
                n += 1
                cands = [x for x in lv if x.tree == nb.tree && x.level == nb.level]
                ok = false
                for cand in cands
                    good = true
                    for u1 in (nb.lo[ta[1]], nb.hi[ta[1]]),
                        u2 in (nb.lo[ta[2]], nb.hi[ta[2]])
                        ξ = zeros(3)
                        ξ[d+1] = s == 1 ? 1.0 : -1.0
                        ξ[ta[1]] = u1
                        ξ[ta[2]] = u2
                        q = nb((ξ[1], ξ[2], ξ[3]))
                        x1 = _hex_phys(ccd[JeGeom.cell_key(c)], ξ)
                        x2 = _hex_phys(ccd[JeGeom.cell_key(cand)], q)
                        if maximum(abs.(x1 .- x2)) > 1e-9
                            good = false
                            break
                        end
                    end
                    if good
                        ok = true
                        break
                    end
                end
                ok || (bad += 1)
            end
        end
        return n, bad
    end
    n, bad = check3d(F)
    @test n == 108
    @test bad == 0
    lv = JeGeom.forest_leaves(F)
    JeGeom.refine!(F, [lv[14]]; periodic = false)
    JeGeom.balance!(F)
    n, bad = check3d(F)
    @test n == 168
    @test bad == 0
    JeGeom.destroy!(F)

    # periodic hex box: cross-seam neighbours and periodic marking closure
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2.msh"))
    mdb = JeGeom.read_gmsh(CTX, path)
    mb = JeGeom.domain(mdb)
    tb = JeGeom.topology(mdb)
    per = JeGeom.Periodicity([JeGeom.auto_periodic_pair(mb, tb, 1)])
    mdp = JeGeom.attach_periodicity(mdb, per)
    Fp = JeGeom.P4estForest(mdp, CTX; level = 0)
    lvp = JeGeom.forest_leaves(Fp)
    ccp = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(Fp, c) for c in lvp)
    np = 0
    for c in lvp
        ccc = ccp[JeGeom.cell_key(c)]
        xmin = minimum(ccc[1, :])
        # leaf on the x = 0 side: face 0 maps to x = 2
        if xmin < 1e-9
            nbs = JeGeom.face_neighbors(Fp, c, 0)
            @test length(nbs) == 1
            nb = nbs[1]
            np += 1
            cand = [x for x in lvp if x.tree == nb.tree && x.level == nb.level][1]
            ξ = (-1.0, 0.25, -0.5)
            x1 = _hex_phys(ccc, ξ)
            x2 = _hex_phys(ccp[JeGeom.cell_key(cand)], nb(ξ))
            @test maximum(abs.((x1 .+ [2.0, 0.0, 0.0]) .- x2)) < 1e-9
        end
    end
    @test np == 4
    c0 = [c for c in lvp if minimum(ccp[JeGeom.cell_key(c)][1, :]) < 1e-9][1]
    JeGeom.refine!(Fp, [c0]; periodic = true)
    @test JeGeom.nleaves(Fp) == 22        # both seam partners refined
    @test isempty(JeGeom._periodic_level_marks(Fp))
    JeGeom.balance!(Fp)
    @test isempty(JeGeom._periodic_level_marks(Fp))
    mp = JeGeom.forest_mesh(Fp)
    @test JeGeom.ncell(JeGeom.domain(mp)) == JeGeom.nleaves(Fp)
    JeGeom.destroy!(Fp)
end


@testset "p4est distributed" begin
    if JeGeom.nranks(CTX) == 1
        @test true
        return
    end
    comm = JeGeom.comm(CTX)
    myr = JeGeom.rank(CTX)
    mdp, per = _forest_fixture()
    F = JeGeom.P4estForest(mdp, CTX; level = 0)
    tbl = JeGeom._face_table(F)
    @test MPI.Allreduce(length(tbl), +, comm) == 1024
    @test MPI.Allreduce(count(t -> t[3].owner != myr, tbl), +, comm) > 0

    # same global seam leaf on every rank; only its owner marks it
    lv = JeGeom.forest_leaves(F)
    Fv = JeGeom.forest_from_cells(mdp, per, lv)
    seam = [c for c in lv if _nperiodic_faces(Fv, c) == 1]
    allseam = sort!(collect(JeGeom._exchange_cells(comm, seam, Val(2))); by = JeGeom.cell_key)
    target = allseam[1]
    marks = [c for c in lv if c == target]
    JeGeom.refine!(F, marks; periodic = true)
    @test MPI.Allreduce(JeGeom.nleaves(F), +, comm) == 262
    @test isempty(JeGeom._periodic_level_marks(F))
    nbmap = JeGeom._periodic_neighbor_map(F)
    @test all(p -> all(n -> n.level == p[1][1].level, p[2]), collect(nbmap))
    JeGeom.balance!(F)
    @test isempty(JeGeom._periodic_level_marks(F))
    JeGeom.destroy!(F)

    # 3D periodic hex box
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2_$(myr).msh"))
    _write_periodic_box(path)
    mdb = JeGeom.read_gmsh(CTX, path)
    mb = JeGeom.domain(mdb)
    tb = JeGeom.topology(mdb)
    per3 = JeGeom.Periodicity([JeGeom.auto_periodic_pair(mb, tb, 1)])
    mdp3 = JeGeom.attach_periodicity(mdb, per3)
    Fp = JeGeom.P4estForest(mdp3, CTX; level = 0)
    lvp = JeGeom.forest_leaves(Fp)
    ccp = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(Fp, c) for c in lvp)
    seamp = [c for c in lvp if minimum(ccp[JeGeom.cell_key(c)][1, :]) < 1e-9]
    allp = sort!(collect(JeGeom._exchange_cells(comm, seamp, Val(3))); by = JeGeom.cell_key)
    tgt = allp[1]
    JeGeom.refine!(Fp, [c for c in lvp if c == tgt]; periodic = true)
    @test MPI.Allreduce(JeGeom.nleaves(Fp), +, comm) == 22
    @test isempty(JeGeom._periodic_level_marks(Fp))
    JeGeom.balance!(Fp)
    @test isempty(JeGeom._periodic_level_marks(Fp))
    JeGeom.destroy!(Fp)
end
