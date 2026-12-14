# Adaptive quad forest: uniform/adaptive refinement, 2:1 balance, periodic
# faces, and the linear mesh output.

function _forest_fixture()
    md = JeGeom.read_gmsh(CTX, SQUARE_PERIODIC_MSH)
    m = JeGeom.domain(md)
    t = JeGeom.topology(md)
    labels = JeGeom.labels(m)
    tx = 0; ty = 0
    for (i, s) in enumerate(labels.tag_to_name)
        s == "periodicx" && (tx = i)
        s == "periodicy" && (ty = i)
    end
    per = JeGeom.Periodicity([JeGeom.auto_periodic_pair(m, t, tx),
                              JeGeom.auto_periodic_pair(m, t, ty)])
    return JeGeom.attach_periodicity(md, per), per
end

function _periodic_face(F, c)
    for f = 0:3
        key, _ = JeGeom._leaf_face_info(F, c, f)
        key[1] < 0 || continue
        F.edge_periodic[Int(-key[1])] && return f
    end
    return -1
end

function _nperiodic_faces(F, c)
    n = 0
    for f = 0:3
        key, _ = JeGeom._leaf_face_info(F, c, f)
        key[1] < 0 && F.edge_periodic[Int(-key[1])] && (n += 1)
    end
    return n
end

function _levels_ok(F)
    reg = JeGeom._registry(F)
    worst = 0
    for (_, entries) in reg
        for i = 1:length(entries), j = i+1:length(entries)
            worst = max(worst, abs(Int(entries[i].cell.level) -
                                   Int(entries[j].cell.level)))
        end
    end
    return worst
end

function _periodic_levels_ok(F)
    reg = JeGeom._registry(F)
    for (key, entries) in reg
        (key[1] < 0 && F.edge_periodic[Int(-key[1])]) || continue
        for i = 1:length(entries), j = i+1:length(entries)
            entries[i].cell.level == entries[j].cell.level || return false
        end
    end
    return true
end

# The affine map sends face endpoints onto the neighbour's face plane.
function _face_map_ok(F, c, f)
    for nb in JeGeom.face_neighbors(F, c, f)
        d = Int(f) >> 1
        dn = Int(nb.face) >> 1
        ta = 1 - d
        for ξt in (-1.0, 1.0)
            ξ = zeros(2)
            ξ[d+1] = (Int(f) & 1) == 1 ? 1.0 : -1.0
            ξ[ta+1] = ξt
            q = nb((ξ[1], ξ[2]))
            abs(abs(q[dn+1]) - 1.0) < 1e-12 || return false
            abs(q[1-dn+1]) <= 1.0 + 1e-12 || return false
        end
    end
    return true
end

@testset "quad forest uniform" begin
    mdp, per = _forest_fixture()
    F = JeGeom.QuadForest(mdp)
    @test JeGeom.nleaves(F) == 256
    @test all(f -> length(JeGeom.face_neighbors(F, F.leaves[1], f)) == 1, 0:3)
    @test all(f -> _face_map_ok(F, F.leaves[1], f), 0:3)

    F1 = JeGeom.forest_create(mdp, per, 1)
    @test JeGeom.nleaves(F1) == 1024
    mm = JeGeom.forest_mesh(F1)
    @test JeGeom.ncell(JeGeom.domain(mm)) == 1024
    @test JeGeom.nnode(JeGeom.domain(mm)) == 1089

    F2 = JeGeom.forest_create(mdp, per, 2)
    m2 = JeGeom.forest_mesh(F2)
    @test JeGeom.ncell(JeGeom.domain(m2)) == 4096
    @test JeGeom.nnode(JeGeom.domain(m2)) == 4225

    # tags: both sides of each seam, 16 trees x 4 segments per side
    t2 = JeGeom.topology(m2)
    counts = Dict{Int,Int}()
    for f in t2.boundary
        tg = JeGeom.face_tag(t2, f)
        counts[tg] = get(counts, tg, 0) + 1
    end
    @test counts[1] == 128
    @test counts[2] == 128
end

@testset "quad forest adapt" begin
    mdp, per = _forest_fixture()
    F = JeGeom.QuadForest(mdp)

    # an interior tree, so the first refinement is not periodic
    c0 = [c for c in F.leaves if all(f -> F.conn.neighbor[c.tree, f] != 0, 1:4) &&
                         _periodic_face(F, c) < 0][1]
    rel = JeGeom.refine!(F, [c0]; periodic = false)
    @test length(rel) == 4
    @test all(r -> r.kind == :refined && length(r.old) == 1, rel)
    @test JeGeom.nleaves(F) == 259
    @test JeGeom.balance!(F) == 0
    @test _levels_ok(F) <= 1

    # children see the coarse face across a non-conforming interface
    kids = [c for c in F.leaves if c.tree == c0.tree]
    @test length(kids) == 4
    scales = Float64[]
    for c in kids
        for f = 0:3
            for nb in JeGeom.face_neighbors(F, c, f)
                push!(scales, nb.scale[1], nb.scale[2])
                nb.level == 0 && for nb2 in JeGeom.face_neighbors(
                        F, JeGeom.forest_leaves(F)[findfirst(
                            x -> x.tree == nb.tree && x.level == 0, F.leaves)], Int(nb.face))
                    push!(scales, nb2.scale[1], nb2.scale[2])
                end
            end
            @test _face_map_ok(F, c, f)
        end
    end
    @test any(≈(2.0), scales)
    @test any(≈(0.5), scales)

    # balance turns a 2-level jump into a 1-level jump
    ch = [c for c in F.leaves if c.tree == c0.tree && c.x[1] == 0 && c.x[2] == 0][1]
    JeGeom.refine!(F, [ch]; periodic = false)
    @test _levels_ok(F) == 2
    @test JeGeom.balance!(F) >= 1
    @test _levels_ok(F) <= 1

    # coarsen the adapted tree after balancing
    n0 = JeGeom.nleaves(F)
    fam = [c for c in F.leaves if c.tree == c0.tree]
    rel2 = JeGeom.coarsen!(F, fam; periodic = false)
    @test !isempty(rel2)
    @test JeGeom.nleaves(F) < n0
    JeGeom.balance!(F)
    @test _levels_ok(F) <= 1
end

@testset "quad forest periodic" begin
    mdp, per = _forest_fixture()
    F = JeGeom.QuadForest(mdp)

    left = [c for c in F.leaves if _nperiodic_faces(F, c) == 1][1]
    fper = _periodic_face(F, left)
    @test fper >= 0
    @test length(JeGeom.face_neighbors(F, left, fper)) == 1

    rel = JeGeom.refine!(F, [left]; periodic = true)
    @test length(rel) == 8          # both sides of the seam
    @test JeGeom.nleaves(F) == 262
    @test JeGeom.balance!(F) == 0
    @test _levels_ok(F) <= 1
    @test _periodic_levels_ok(F)

    kids = [c for c in F.leaves if c.tree == left.tree && _nperiodic_faces(F, c) == 1]
    @test length(kids) == 2
    for c in kids
        fk = _periodic_face(F, c)
        nbs = JeGeom.face_neighbors(F, c, fk)
        @test length(nbs) == 1
        @test nbs[1].level == 1
        @test _face_map_ok(F, c, fk)
    end

    rel2 = JeGeom.coarsen!(F, kids; periodic = true)
    @test length(rel2) == 2
    @test JeGeom.nleaves(F) == 256
    @test JeGeom.balance!(F) == 0
end

@testset "quad forest shell" begin
    md = JeGeom.read_gmsh(CTX, NA_MSH)
    F = JeGeom.QuadForest(md)
    @test F.radius !== nothing
    c = F.leaves[1]
    cc = JeGeom.cell_coords(F, c)
    R = F.radius
    @test all(k -> abs(sqrt(sum(cc[d, k]^2 for d in 1:3)) - R) < 1e-8 * R, 1:4)
    JeGeom.refine!(F, [c]; periodic = false)
    for ch in [x for x in F.leaves if x.tree == c.tree]
        cc = JeGeom.cell_coords(F, ch)
        @test all(k -> abs(sqrt(sum(cc[d, k]^2 for d in 1:3)) - R) < 1e-8 * R, 1:4)
    end
end

@testset "quad forest high order" begin
    mdp, per = _forest_fixture()
    F = JeGeom.forest_create(mdp, per, 1)
    mm = JeGeom.forest_mesh(F)
    m2 = JeGeom.domain(mm)
    t2 = JeGeom.topology(mm)
    per2 = JeGeom.Periodicity([JeGeom.auto_periodic_pair(m2, t2, 1),
                               JeGeom.auto_periodic_pair(m2, t2, 2)])
    md2 = JeGeom.attach_periodicity(mm, per2)
    dof, nd = JeGeom.build_periodic_dof_map(md2.mesh, md2.topology, per2)
    @test nd == 1024
    hm = JeGeom.build_high_order(md2, 3)   # G = 4
    @test JeGeom.npoin(hm) == 1089 + 2112 * 2 + 1024 * 4
    hdof, hnd = JeGeom.build_periodic_dof_map(hm, per2)
    @test hnd == 96 * 96
end

@testset "quad forest partition" begin
    mdp, per = _forest_fixture()
    F = JeGeom.QuadForest(mdp)
    reg = JeGeom._registry(F)
    for np in (2, 4)
        P = JeGeom.partition_forest(F, np; periodic_aware = true)
        @test all(r -> count(==(Int32(r)), P.cell_to_rank) > 0, 0:np-1)
        for (key, entries) in reg
            (key[1] < 0 && F.edge_periodic[Int(-key[1])]) || continue
            rs = unique(P.cell_to_rank[F.index[JeGeom.cell_key(e.cell)]]
                        for e in entries)
            @test length(rs) == 1
        end
    end
    # plain Morton blocks split periodic partners
    P0 = JeGeom.partition_forest(F, 2; periodic_aware = false)
    bad = 0
    for (key, entries) in reg
        (key[1] < 0 && F.edge_periodic[Int(-key[1])]) || continue
        rs = unique(P0.cell_to_rank[F.index[JeGeom.cell_key(e.cell)]] for e in entries)
        length(rs) == 1 || (bad += 1)
    end
    @test bad > 0
    # an adapted forest stays balanced
    c0 = [c for c in F.leaves if all(f -> F.conn.neighbor[c.tree, f] != 0, 1:4) &&
                         _periodic_face(F, c) < 0][1]
    JeGeom.refine!(F, [c0]; periodic = false)
    JeGeom.balance!(F)
    P = JeGeom.partition_forest(F, 4; periodic_aware = true)
    cnt = [count(==(Int32(r)), P.cell_to_rank) for r = 0:3]
    @test sum(cnt) == JeGeom.nleaves(F)
    @test maximum(cnt) - minimum(cnt) <= 4
end

@testset "quad forest restart" begin
    mdp, per = _forest_fixture()
    F = JeGeom.forest_create(mdp, per, 2)
    cells = copy(F.leaves)
    G = JeGeom.forest_from_cells(mdp, per, cells)
    @test JeGeom.nleaves(G) == JeGeom.nleaves(F)
    @test JeGeom.forest_leaves(G) == JeGeom.forest_leaves(F)
    mm = JeGeom.forest_mesh(G)
    @test JeGeom.nnode(JeGeom.domain(mm)) == 4225
end
