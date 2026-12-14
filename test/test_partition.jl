@testset "partition" begin
    th = JeGeom.read_gmsh(CTX, THETA_MSH)
    part = JeGeom.partition_cells(th, CTX)
    @test part.nparts == JeGeom.nranks(CTX)
    @test length(part.cell_to_rank) == JeGeom.ncell(JeGeom.domain(th))
    if JeGeom.nranks(CTX) == 1
        @test all(==(Int32(0)), part.cell_to_rank)
        loc = JeGeom.local_mesh(th, part, 0)
        @test JeGeom.ncell(JeGeom.domain(loc)) == JeGeom.ncell(JeGeom.domain(th))
        @test JeGeom.nnode(JeGeom.domain(loc)) == JeGeom.nnode(JeGeom.domain(th))
        @test JeGeom.nboundary_faces(JeGeom.topology(loc)) ==
              JeGeom.nboundary_faces(JeGeom.topology(th))
    else
        # every cell is owned exactly once across the ranks
        total = JeGeom.MPI.Allreduce(JeGeom.nlocal_cells(part, JeGeom.rank(CTX)),
                                     JeGeom.MPI.SUM, JeGeom.comm(CTX))
        @test total == JeGeom.ncell(JeGeom.domain(th))
        loc = JeGeom.local_mesh(th, part, JeGeom.rank(CTX))
        @test JeGeom.ncell(JeGeom.domain(loc)) > 0
    end
end
