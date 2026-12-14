# Regression against reference fingerprints (test/data). Numbering differs
# between readers, so compare invariants: counts, sorted cell corner
# coordinates, and physical-group counts per dimension.

const HAS_JLD2 = try
    @eval using JLD2
    true
catch
    false
end

if HAS_JLD2
    function _cell_signature(coords, cells)
        Dp = size(coords, 1)
        sigs = Vector{Vector{NTuple{Dp,Float64}}}()
        sizehint!(sigs, length(cells))
        for ids in cells
            corners = sort!([ntuple(d -> Float64(coords[d, ip]), Dp) for ip in ids])
            push!(sigs, corners)
        end
        sort!(sigs)
        return sigs
    end

    function _reference_cells(fp)
        ptrs = fp["cell_ptrs"]; data = fp["cell_nodes"]
        return [Int32.(data[ptrs[i]:ptrs[i+1]-1]) for i = 1:length(ptrs)-1]
    end

    function _tag_counts(d_to_dface_to_entity)
        return [count(>(0), v) for v in d_to_dface_to_entity]
    end

    function golden_check(md, golden_file)
        fp = JLD2.load(golden_file, "fingerprint")
        m = JeGeom.domain(md)
        t = JeGeom.topology(md)
        @test JeGeom.nnode(m) == fp["nnode"]
        @test JeGeom.ncell(m) == fp["ncell"]
        @test size(JeGeom.coords(m), 1) == fp["Dp"]
        @test JeGeom.ncell_dims(m) == fp["Dc"]

        ours = [collect(ids) for ids in JeGeom.cells(m)]
        golden = _reference_cells(fp)
        @test _cell_signature(JeGeom.coords(m), ours) ==
              _cell_signature(fp["coords"], golden)

        # Names: same set; the reference keeps .msh order, JeGeom indexes by tag.
        @test sort(t.labels.tag_to_name) == sort(fp["tag_to_name"])

        # Physical groups per name and dimension. The reference stores entity
        # ids and maps names to entities; JeGeom stores the physical tag. Only
        # groups declared in the .msh are compared.
        for (pdim, _ptag, name) in fp["physical_names"]  # (dim, tag, name)
            i = findfirst(==(name), fp["tag_to_name"])
            i === nothing && continue
            ents = fp["tag_to_entities"][i]
            cnt = sum(count(==(Int32(en)), fp["d_to_dface_to_entity"][pdim+1]) for en in ents)
            ours_tag = findfirst(==(name), t.labels.tag_to_name)
            ours = ours_tag === nothing ? 0 :
                   count(==(Int32(ours_tag)), t.labels.d_to_dface_to_entity[pdim+1])
            @test ours == cnt
        end
    end

    @testset "golden reference" begin
        golden_check(JeGeom.read_gmsh(CTX, NA_MSH), joinpath(@__DIR__, "data", "na.jld2"))
        golden_check(JeGeom.read_gmsh(CTX, THETA_MSH), joinpath(@__DIR__, "data", "theta.jld2"))
        golden_check(JeGeom.read_gmsh(CTX, HEX3D_MSH), joinpath(@__DIR__, "data", "hex3d.jld2"))
    end
end
