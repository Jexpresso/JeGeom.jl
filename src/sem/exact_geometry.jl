# Exact geometry: radial projection onto a sphere and snapping boundary nodes
# to a latitude parallel. Element interiors are not blended yet.

export shell_radius, project_to_shell!, snap_boundary_to_latitude!, lonlat

function shell_radius(m::Mesh{Dc,Dp}; tol = 1.0e-6) where {Dc,Dp}
    Dp == 3 || error("JeGeom: shell_radius needs an embedded mesh (Dp = 3).")
    rmin, rmax = Inf, 0.0
    for ip = 1:nnode(m)
        r = sqrt(sum(abs2, view(m.coords, :, ip)))
        rmin = min(rmin, r); rmax = max(rmax, r)
    end
    (rmin > 0 && (rmax - rmin) <= tol * rmax) ||
        error("JeGeom: the nodes are not on one sphere (r ∈ [$rmin, $rmax]).")
    return 0.5 * (rmin + rmax)
end

"""
    project_to_shell!(hm; radius=nothing) -> (R, lon, lat)

Radially snap every high-order node onto the sphere. `radius` defaults to the
mean radius of the linear vertices (they are the geometry the file asserts).
Returns the radius and the (lon, lat) of every node.
"""
function project_to_shell!(hm::HighOrderMesh{2,Dp}; radius = nothing) where {Dp}
    Dp == 3 || error("JeGeom: project_to_shell! needs Dp = 3 (a 2D shell embedded in 3D).")
    R = radius === nothing ? shell_radius(hm.linear) : Float64(radius)
    n = npoin(hm)
    lon = Vector{eltype(hm.coords)}(undef, n)
    lat = Vector{eltype(hm.coords)}(undef, n)
    dmax = 0.0
    for ip = 1:n
        x, y, z = hm.coords[1, ip], hm.coords[2, ip], hm.coords[3, ip]
        r = sqrt(x*x + y*y + z*z)
        r > 0 || error("JeGeom: node $ip is at the origin.")
        s = R / r
        dmax = max(dmax, abs(r - R))
        hm.coords[1, ip] = x * s
        hm.coords[2, ip] = y * s
        hm.coords[3, ip] = z * s
        lon[ip] = atan(y, x)
        lat[ip] = asin(clamp(hm.coords[3, ip] / R, -1.0, 1.0))
    end
    return R, lon, lat
end

lonlat(hm::HighOrderMesh) = begin
    n = npoin(hm)
    lon = Vector{eltype(hm.coords)}(undef, n)
    lat = Vector{eltype(hm.coords)}(undef, n)
    for ip = 1:n
        x, y, z = hm.coords[1, ip], hm.coords[2, ip], hm.coords[3, ip]
        r = sqrt(x*x + y*y + z*z)
        lon[ip] = atan(y, x)
        lat[ip] = asin(clamp(z / r, -1.0, 1.0))
    end
    return lon, lat
end

"""
    snap_boundary_to_latitude!(hm, tag, φ0; radius)

Snap all high-order nodes on boundary edges carrying physical `tag` onto the
latitude φ0 (radians), keeping their longitude and the sphere radius. Vertices
on the edge are snapped too, to round-off.
"""
function snap_boundary_to_latitude!(hm::HighOrderMesh{2,3}, tag::Integer, φ0::Real;
                                    radius = nothing)
    t = hm.topology
    R = radius === nothing ? shell_radius(hm.linear) : Float64(radius)
    G = ngl(hm)
    target = Set{Int32}()
    for f in t.boundary
        face_tag(t, f) == tag && push!(target, Int32(f))
    end
    isempty(target) && error("JeGeom: no boundary edge carries physical tag $tag.")
    snapped = Set{Int32}()
    for iel = 1:length(hm.linear.cells)
        for le = 1:4
            e = t.cell_edges[iel][le]::Int32
            e in target || continue
            for l = 1:G
                ip = le == 1 ? hm.conn[iel, l, 1] :
                     le == 2 ? hm.conn[iel, G, l] :
                     le == 3 ? hm.conn[iel, G + 1 - l, G] :
                               hm.conn[iel, 1, G + 1 - l]
                ip in snapped && continue
                push!(snapped, ip)
                x, y = hm.coords[1, ip], hm.coords[2, ip]
                λ = atan(y, x)
                cφ = cos(φ0)
                hm.coords[1, ip] = R * cφ * cos(λ)
                hm.coords[2, ip] = R * cφ * sin(λ)
                hm.coords[3, ip] = R * sin(φ0)
            end
        end
    end
    return length(snapped)
end
