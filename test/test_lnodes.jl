# Parallel node numbering (p4est lnodes): equivalence with the serial
# high-order DOF maps, across ranks.

using MPI

function _gather_lnodes(ctx, ln)
    gid = JeGeom.global_node_ids(ln)
    v = Int64[]
    G = ln.vnodes
    for (e, c) in enumerate(ln.cells)
        for k = 1:G
            push!(v, Int64(c.tree))
            push!(v, Int64(c.level))
            push!(v, Int64(c.x[1]))
            push!(v, Int64(c.x[2]))
            D = length(c.x)
            D == 3 && push!(v, Int64(c.x[3]))
            push!(v, Int64(k))
            push!(v, gid[ln.element_nodes[k, e]])
        end
    end
    return MPI.gather(v, JeGeom.comm(ctx); root = 0)
end

@testset "lnodes numbering 2d" begin
    mdp, per = _forest_fixture()
    F = JeGeom.P4estForest(mdp, CTX; level = 0)
    ln = JeGeom.lnodes_numbering(F, 2)
    @test ln.degree == 2
    @test ln.vnodes == 9
    parts = _gather_lnodes(CTX, ln)
    owned = MPI.Allreduce(ln.owned_count, +, JeGeom.comm(CTX))
    # serial reference: high-order mesh + periodic DOF map (read is collective)
    md = JeGeom.read_gmsh(CTX, SQUARE_PERIODIC_MSH)
    hm = JeGeom.build_high_order(md, 2)
    dof, nd = JeGeom.build_periodic_dof_map(hm, per)
    if JeGeom.rank(CTX) == 0
        @test nd == 1024
        @test owned == 1024
        G = 3
        m12 = Dict{Int64,Int32}()
        m21 = Dict{Int32,Int64}()
        allg = Set{Int64}()
        bad = 0
        for v in parts
            for i = 1:6:length(v)
                tree = Int(v[i]); k = Int(v[i+4]); g = v[i+5]
                i_ = (k - 1) % G + 1
                j_ = (k - 1) ÷ G + 1
                sd = dof[hm.conn[tree, i_, j_]]
                push!(allg, g)
                (haskey(m12, g) && m12[g] != sd) && (bad += 1)
                (haskey(m21, sd) && m21[sd] != g) && (bad += 1)
                m12[g] = sd
                m21[sd] = g
            end
        end
        @test bad == 0
        @test length(m12) == 1024
        @test length(allg) == 1024
        @test minimum(allg) == 0
        @test maximum(allg) == 1023
    end
    JeGeom.destroy!(F)
end

@testset "lnodes numbering 3d" begin
    md = JeGeom.read_gmsh(CTX, HEX3D_MSH)
    F = JeGeom.P4estForest(md, CTX; level = 0)
    ln = JeGeom.lnodes_numbering(F, 2)
    @test ln.vnodes == 27
    parts = _gather_lnodes(CTX, ln)
    owned = MPI.Allreduce(ln.owned_count, +, JeGeom.comm(CTX))
    if JeGeom.rank(CTX) == 0
        hm = JeGeom.build_high_order(md, 2)
        @test JeGeom.npoin(hm) == 343
        @test owned == 343
        G = 3
        m12 = Dict{Int64,Int32}()
        m21 = Dict{Int32,Int64}()
        allg = Set{Int64}()
        bad = 0
        for v in parts
            for i = 1:7:length(v)
                tree = Int(v[i]); k = Int(v[i+5]); g = v[i+6]
                i_ = (k - 1) % G + 1
                j_ = ((k - 1) ÷ G) % G + 1
                k_ = (k - 1) ÷ (G * G) + 1
                sn = hm.conn[tree, i_, j_, k_]
                push!(allg, g)
                (haskey(m12, g) && m12[g] != sn) && (bad += 1)
                (haskey(m21, sn) && m21[sn] != g) && (bad += 1)
                m12[g] = sn
                m21[sn] = g
            end
        end
        @test bad == 0
        @test length(m12) == 343
        @test minimum(allg) == 0
        @test maximum(allg) == 342
    end
    JeGeom.destroy!(F)
end
