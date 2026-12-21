# Load-balanced leaf partitioning on the p4est forest (2D/3D), periodic-aware
# grouping across periodic NCF seams, and periodic metadata across save/load.

function _check_partition(F, P, np; periodic_aware = true)
    lv = JeGeom.forest_leaves(F)
    idx = Dict(JeGeom.cell_key(c) => i for (i, c) in enumerate(lv))
    @test length(P.cell_to_rank) == length(lv)
    @test all(r -> count(==(Int32(r)), P.cell_to_rank) > 0, 0:np-1)
    periodic_aware || return
    for (c, f, _, nbcell) in JeGeom._face_table(F)
        JeGeom.face_kind(F, c, f) == :periodic || continue
        i = idx[JeGeom.cell_key(c)]
        j = idx[JeGeom.cell_key(nbcell)]
        @test P.cell_to_rank[i] == P.cell_to_rank[j]
    end
end

@testset "p4est forest partition 2d" begin
    if JeGeom.nranks(CTX) != 1
        @test true
        return
    end
    mdp, per = _forest_fixture()
    F = JeGeom.P4estForest(mdp, CTX; per = per, scheme = :ncf)
    lv = JeGeom.forest_leaves(F)
    target = [c for c in lv if any(f -> JeGeom.face_kind(F, c, f) == :periodic, 0:3)][1]
    JeGeom.refine!(F, [target]; periodic = true)
    JeGeom.balance!(F)
    @test JeGeom.nleaves(F) == 259

    uf = JeGeom.leaf_components(F)
    lv = JeGeom.forest_leaves(F)
    idx = Dict(JeGeom.cell_key(c) => i for (i, c) in enumerate(lv))
    for (c, f, _, nbcell) in JeGeom._face_table(F)
        JeGeom.face_kind(F, c, f) == :periodic || continue
        @test JeGeom._find!(uf, idx[JeGeom.cell_key(c)]) ==
              JeGeom._find!(uf, idx[JeGeom.cell_key(nbcell)])
    end

    for np = (2, 4)
        P = JeGeom.partition_forest(F, np; periodic_aware = true)
        _check_partition(F, P, np)
        cnt = [count(==(Int32(r)), P.cell_to_rank) for r = 0:np-1]
        @test maximum(cnt) - minimum(cnt) <= 2
    end

    w = [1.0 + 2.0 * (c.level == 1) for c in lv]
    Pw = JeGeom.partition_forest(F, 4; periodic_aware = true, weights = w)
    _check_partition(F, Pw, 4)
    loads = [sum(w[i] for i in eachindex(lv) if Pw.cell_to_rank[i] == r) for r = 0:3]
    @test maximum(loads) - minimum(loads) <= 4.0

    fn = tempname() * ".p4est"
    JeGeom.save_forest(F, fn)
    G = JeGeom.load_forest(mdp, fn; per = per, scheme = :ncf)
    @test G.per !== nothing
    @test G.scheme === :ncf
    @test Set(JeGeom.cell_key(c) for c in JeGeom.forest_leaves(G)) ==
          Set(JeGeom.cell_key(c) for c in lv)
    for c in lv, f = 0:3
        @test JeGeom.face_kind(F, c, f) == JeGeom.face_kind(G, c, f)
    end
    JeGeom.destroy!(F)
    JeGeom.destroy!(G)
end

@testset "p4est forest partition 3d" begin
    if JeGeom.nranks(CTX) != 1
        @test true
        return
    end
    dir = mktempdir()
    path = _write_periodic_box(joinpath(dir, "box2_part.msh"))
    mdb = JeGeom.read_gmsh(CTX, path)
    mb = JeGeom.domain(mdb)
    tb = JeGeom.topology(mdb)
    per = JeGeom.Periodicity([JeGeom.auto_periodic_pair(mb, tb, 1)])
    mdp = JeGeom.attach_periodicity(mdb, per)
    F = JeGeom.P4estForest(mdp, CTX; per = per, scheme = :ncf)
    lv = JeGeom.forest_leaves(F)
    cc = Dict(JeGeom.cell_key(c) => JeGeom._hex_leaf_coords(F, c) for c in lv)
    c0 = [c for c in lv if minimum(cc[JeGeom.cell_key(c)][1, :]) < 1e-9][1]
    JeGeom.refine!(F, [c0]; periodic = true)
    JeGeom.balance!(F)
    @test JeGeom.nleaves(F) == 15

    P = JeGeom.partition_forest(F, 2; periodic_aware = true)
    _check_partition(F, P, 2)
    lv = JeGeom.forest_leaves(F)
    w = [1.0 + 2.0 * (c.level == 1) for c in lv]
    Pw = JeGeom.partition_forest(F, 2; periodic_aware = true, weights = w)
    _check_partition(F, Pw, 2)
    loads = [sum(w[i] for i in eachindex(lv) if Pw.cell_to_rank[i] == r) for r = 0:1]
    @test abs(loads[1] - loads[2]) <= 2.0

    fn = tempname() * ".p4est"
    JeGeom.save_forest(F, fn)
    G = JeGeom.load_forest(mdp, fn; per = per, scheme = :ncf)
    @test G.per !== nothing && G.scheme === :ncf
    @test length(JeGeom.forest_leaves(G)) == length(lv)
    for c in lv, f = 0:5
        @test JeGeom.face_kind(F, c, f) == JeGeom.face_kind(G, c, f)
    end
    JeGeom.destroy!(F)
    JeGeom.destroy!(G)
end
