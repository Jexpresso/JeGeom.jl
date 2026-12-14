# Periodicity v1: auto pairing, edge LGL pairing, DOF map (2D).

function _tag_named(m, name::String)
    labels = JeGeom.labels(m)
    for t in eachindex(labels.tag_to_name)
        labels.tag_to_name[t] == name && return t
    end
    error("test: no physical group named $name")
end

# Max over DOF orbits of (max f - min f). Zero when the DOF map merges exactly
# the image nodes of a periodic function f.
function _orbit_spread(f::AbstractVector, dof::AbstractVector{<:Integer})
    lo = Dict{Int32,Float64}()
    hi = Dict{Int32,Float64}()
    for ip in eachindex(f)
        d = dof[ip]
        lo[d] = min(get(lo, d, f[ip]), f[ip])
        hi[d] = max(get(hi, d, f[ip]), f[ip])
    end
    return maximum(hi[d] - lo[d] for d in keys(hi))
end

_pt3(m, ip) = ntuple(k -> k <= size(JeGeom.coords(m), 1) ?
                          Float64(JeGeom.coords(m)[k, ip]) : 0.0, 3)
_ho_pt3(hm, ip) = ntuple(k -> k <= size(JeGeom.ho_coords(hm), 1) ?
                              Float64(JeGeom.ho_coords(hm)[k, ip]) : 0.0, 3)
_close3(a, b, tol) = all(abs(a[k] - b[k]) <= tol for k in 1:3)

# Acceptance check: the LGL nodes of edge a, transformed by the periodicity,
# coincide with the nodes of edge b, in the order given by the `same` flag.
function _pairs_geometry_ok(m, hm, per, pairs)
    G = JeGeom.ngl(hm)
    tol = 1e-10 * max(maximum(abs, JeGeom.coords(m)), 1.0)
    for (a, b, same) in pairs
        matched = false
        for p in per.pairs
            q1 = JeGeom._apply_pair(p, _ho_pt3(hm, hm.edge_nodes[a, 1]))
            q2 = JeGeom._apply_pair(p, _ho_pt3(hm, hm.edge_nodes[a, G]))
            b1 = _ho_pt3(hm, hm.edge_nodes[b, 1])
            b2 = _ho_pt3(hm, hm.edge_nodes[b, G])
            same_geom = _close3(q1, b1, tol) && _close3(q2, b2, tol)
            rev_geom  = _close3(q1, b2, tol) && _close3(q2, b1, tol)
            (same_geom || rev_geom) || continue
            matched = true
            same_geom == same || return false
            for l = 1:G
                lb = same ? l : (G + 1 - l)
                q = JeGeom._apply_pair(p, _ho_pt3(hm, hm.edge_nodes[a, l]))
                _close3(q, _ho_pt3(hm, hm.edge_nodes[b, lb]), tol) || return false
            end
            break
        end
        matched || return false
    end
    return true
end

@testset "periodic quad_40x80" begin
    md = JeGeom.read_gmsh(CTX, QUAD_PERIODIC_MSH)
    m = JeGeom.domain(md)
    t = JeGeom.topology(md)
    @test size(JeGeom.coords(m), 1) == 3

    tagx = _tag_named(m, "periodicx")
    tagz = _tag_named(m, "periodicz")
    px = JeGeom.auto_periodic_pair(m, t, tagx)
    pz = JeGeom.auto_periodic_pair(m, t, tagz)
    @test px !== nothing
    @test pz !== nothing
    @test px.shift == (0.0, 20.0, 0.0)
    @test pz.shift == (10.0, 0.0, 0.0)

    per = JeGeom.Periodicity([px, pz])
    pairs = JeGeom.periodic_edge_pairs(m, t, per)
    @test length(pairs) == 120

    dof, nd = JeGeom.build_periodic_dof_map(m, t, per)
    @test nd == 3200
    @test length(unique(dof)) == 3200

    # f is periodic on the 10 x 20 torus
    c = JeGeom.coords(m)
    f = [cos(2π * (c[1, ip] + 5) / 10) + sin(2π * c[2, ip] / 20)
         for ip in 1:JeGeom.nnode(m)]
    @test _orbit_spread(f, dof) < 1e-10

    # the four corners form one orbit
    corners = [ip for ip in 1:JeGeom.nnode(m)
               if abs(abs(c[1, ip]) - 5) < 1e-10 &&
                  (abs(c[2, ip]) < 1e-10 || abs(c[2, ip] - 20) < 1e-10)]
    @test length(corners) == 4
    @test length(unique(dof[corners])) == 1
    @test count(==(dof[corners[1]]), dof) == 4

    # mass scatter conserves the node count
    mass = JeGeom.sum_to_dof(ones(JeGeom.nnode(m)), dof)
    @test sum(mass) ≈ JeGeom.nnode(m)

    # high order
    hm = JeGeom.build_high_order(JeGeom.attach_periodicity(md, per), 4)
    @test JeGeom.npoin(hm) == 51681
    hdof, hnd = JeGeom.build_periodic_dof_map(hm, per)
    @test hnd == 51200
    @test _pairs_geometry_ok(m, hm, per, pairs)

    hc = JeGeom.ho_coords(hm)
    fh = [cos(2π * (hc[1, ip] + 5) / 10) + sin(2π * hc[2, ip] / 20)
          for ip in 1:JeGeom.npoin(hm)]
    @test _orbit_spread(fh, hdof) < 1e-10

    # every image node has exactly one DOF value
    v = [sin(0.1 * ip) for ip in 1:hnd]
    @test JeGeom.expand_to_nodes(v, hdof)[1] == v[hdof[1]]
end

@testset "periodic square_16x16" begin
    md = JeGeom.read_gmsh(CTX, SQUARE_PERIODIC_MSH)
    m = JeGeom.domain(md)
    t = JeGeom.topology(md)
    @test size(JeGeom.coords(m), 1) == 2

    tx = _tag_named(m, "periodicx")
    ty = _tag_named(m, "periodicy")
    px = JeGeom.auto_periodic_pair(m, t, tx)
    py = JeGeom.auto_periodic_pair(m, t, ty)
    @test px !== nothing && py !== nothing
    @test px.shift == (1.0, 0.0, 0.0)
    @test py.shift == (0.0, 1.0, 0.0)

    per = JeGeom.Periodicity([px, py])
    pairs = JeGeom.periodic_edge_pairs(m, t, per)
    @test length(pairs) == 32

    dof, nd = JeGeom.build_periodic_dof_map(m, t, per)
    @test nd == 256

    c = JeGeom.coords(m)
    f = [cos(2π * c[1, ip]) + sin(2π * c[2, ip]) for ip in 1:JeGeom.nnode(m)]
    @test _orbit_spread(f, dof) < 1e-10

    corners = [ip for ip in 1:JeGeom.nnode(m)
               if (c[1, ip] ≈ 0 || c[1, ip] ≈ 1) && (c[2, ip] ≈ 0 || c[2, ip] ≈ 1)]
    @test length(corners) == 4
    @test length(unique(dof[corners])) == 1

    hm = JeGeom.build_high_order(JeGeom.attach_periodicity(md, per), 4)
    @test JeGeom.npoin(hm) == 4225
    hdof, hnd = JeGeom.build_periodic_dof_map(hm, per)
    @test hnd == 4096
    @test _pairs_geometry_ok(m, hm, per, pairs)

    hc = JeGeom.ho_coords(hm)
    fh = [cos(2π * hc[1, ip]) + sin(2π * hc[2, ip]) for ip in 1:JeGeom.npoin(hm)]
    @test _orbit_spread(fh, hdof) < 1e-10
end
