# Partitioning of forest leaves. Periodic-aware mode keeps every periodic
# partner of a leaf on the same rank, so periodic seams need no halo exchange.
# See docs/periodicity.md §5.

export partition_forest, leaf_components

# Union-find over leaves, merging periodic partners.
function leaf_components(F::QuadForest)
    reg = _registry(F)
    uf = _UnionFind(nleaves(F))
    for (key, entries) in reg
        (key[1] < 0 && F.edge_periodic[Int(-key[1])]) || continue
        first = Int32(0)
        for e in entries
            idx = F.index[cell_key(e.cell)]
            if first == 0
                first = idx
            else
                _union!(uf, first, idx)
            end
        end
    end
    return uf
end

function leaf_components(F::P4estForest{D}) where {D}
    leaves = forest_leaves(F)
    n = length(leaves)
    uf = _UnionFind(n)
    (F.per === nothing || n == 0) && return uf
    pf = _periodic_tree_faces(F)
    isempty(pf) && return uf
    idx = Dict{Any,Int32}(cell_key(c) => Int32(i) for (i, c) in enumerate(leaves))
    for (c, f, _, nbcell) in _face_table(F)
        (c.tree, Int(f)) in pf || continue
        _leaf_on_tree_face(c, Int(f)) || continue
        i = get(idx, cell_key(c), Int32(0))
        j = get(idx, cell_key(nbcell), Int32(0))
        (i > 0 && j > 0 && i != j) && _union!(uf, i, j)
    end
    return uf
end

# 2D Morton key of a leaf centroid; shells use (lon, lat).
function _leaf_morton(F::QuadForest, c::Cell{2})
    cc = cell_coords(F, c)
    Dp = size(cc, 1)
    x = sum(cc[1, :]) / 4
    y = sum(cc[2, :]) / 4
    if F.radius !== nothing
        z = sum(cc[3, :]) / 4
        r = sqrt(x*x + y*y + z*z)
        x = atan(y, x)
        y = asin(clamp(z / r, -1.0, 1.0))
    end
    return (x, y)
end

function _leaf_center(F::P4estForest{2,Dp}, c::Cell{2}) where {Dp}
    m = F.md.mesh
    ids = m.cells[Int(c.tree)]
    p1 = ntuple(d -> Float64(m.coords[d, ids[1]]), Dp)
    p2 = ntuple(d -> Float64(m.coords[d, ids[2]]), Dp)
    p3 = ntuple(d -> Float64(m.coords[d, ids[3]]), Dp)
    p4 = ntuple(d -> Float64(m.coords[d, ids[4]]), Dp)
    h = Float64(cell_length(c.level))
    u = (Float64(c.x[1]) + 0.5 * h) / _LMAX
    v = (Float64(c.x[2]) + 0.5 * h) / _LMAX
    return ntuple(d -> (1-u)*(1-v)*p1[d] + u*(1-v)*p2[d] +
                       u*v*p3[d] + (1-u)*v*p4[d], Dp)
end

function _leaf_center(F::P4estForest{3,Dp}, c::Cell{3}) where {Dp}
    cc = _hex_leaf_coords(F, c)
    return ntuple(d -> sum(cc[d, k] for k = 1:8) / 8, Dp)
end

@inline _morton3(ix::UInt64, iy::UInt64, iz::UInt64) =
    _spread21(ix) | (_spread21(iy) << 1) | (_spread21(iz) << 2)

function _morton_keys(F::P4estForest{2})
    pts = [_leaf_center(F, c) for c in forest_leaves(F)]
    isempty(pts) && return UInt64[]
    xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
    xmin, xmax = extrema(xs); ymin, ymax = extrema(ys)
    lx = max(xmax - xmin, 1e-30); ly = max(ymax - ymin, 1e-30)
    return [_morton2(UInt64(clamp(floor(Int, (pt[1] - xmin) / lx * (2^21 - 1)), 0, 2^21 - 1)),
                     UInt64(clamp(floor(Int, (pt[2] - ymin) / ly * (2^21 - 1)), 0, 2^21 - 1)))
            for pt in pts]
end

function _morton_keys(F::P4estForest{3})
    pts = [_leaf_center(F, c) for c in forest_leaves(F)]
    isempty(pts) && return UInt64[]
    xs = first.(pts)
    ys = [p[2] for p in pts]
    zs = [p[3] for p in pts]
    xmin, xmax = extrema(xs); ymin, ymax = extrema(ys); zmin, zmax = extrema(zs)
    lx = max(xmax - xmin, 1e-30); ly = max(ymax - ymin, 1e-30); lz = max(zmax - zmin, 1e-30)
    return [_morton3(UInt64(clamp(floor(Int, (p[1] - xmin) / lx * (2^21 - 1)), 0, 2^21 - 1)),
                     UInt64(clamp(floor(Int, (p[2] - ymin) / ly * (2^21 - 1)), 0, 2^21 - 1)),
                     UInt64(clamp(floor(Int, (p[3] - zmin) / lz * (2^21 - 1)), 0, 2^21 - 1)))
            for p in pts]
end

function _forest_leaf_weights(weights, leaves)
    n = length(leaves)
    if weights === nothing
        return ones(Float64, n)
    elseif weights isa AbstractVector
        length(weights) == n ||
            error("JeGeom: partition_forest: weights length $(length(weights)) != $n leaves.")
        w = Float64[Float64(x) for x in weights]
    elseif weights isa Function
        w = Float64[Float64(weights(c)) for c in leaves]
    else
        error("JeGeom: partition_forest: weights must be nothing, a vector or a function.")
    end
    all(x -> isfinite(x) && x >= 0, w) ||
        error("JeGeom: partition_forest: weights must be finite and non-negative.")
    sum(w) > 0 || error("JeGeom: partition_forest: total weight must be positive.")
    return w
end

function _assign_groups!(ranks::Vector{Int32}, np::Integer,
                         groups::Dict{Int32,Vector{Int32}},
                         ckeys::Dict{Int32,UInt64},
                         gweights::Dict{Int32,Float64})
    order = sort!(collect(keys(groups)); by = r -> ckeys[r])
    ng = length(order)
    gw = [gweights[r] for r in order]
    cum = cumsum(gw)
    total = cum[end]
    t = 1
    for r = 0:np-1
        target = r == np - 1 ? total :
                 ceil((r + 1) * total / np - 1e-12 * max(total, 1.0))
        t0 = t
        while t <= ng && (cum[t] <= target + 1e-12 * max(total, 1.0) || t == t0)
            for i in groups[order[t]]
                ranks[i] = Int32(r)
            end
            t += 1
        end
        t > ng && break
    end
    return ranks
end

"""
    partition_forest(F, nparts; periodic_aware = true, weights = nothing,
                     comm = MPI.COMM_WORLD) -> Partition

Assign leaves to `nparts` ranks (contiguous Morton blocks). With
`periodic_aware`, periodic partners always share a rank. `weights` may be
`nothing` (one per leaf), a vector indexed like `forest_leaves(F)`, or a
function of a leaf. `Partition.cell_to_rank` indexes `forest_leaves(F)`.
For a `P4estForest` the call expects a serial/replicated forest.
"""
function partition_forest(F::QuadForest, np::Integer;
                          periodic_aware::Bool = true,
                          weights = nothing,
                          comm::MPI.Comm = MPI.COMM_WORLD)
    n = nleaves(F)
    np >= 1 || error("JeGeom: partition_forest: nparts must be >= 1.")
    ranks = Vector{Int32}(undef, n)
    if np == 1
        fill!(ranks, Int32(0))
        return Partition(comm, 1, ranks)
    end
    pts = [_leaf_morton(F, c) for c in F.leaves]
    xs = first.(pts)
    ys = last.(pts)
    xmin, xmax = extrema(xs)
    ymin, ymax = extrema(ys)
    lx = max(xmax - xmin, 1e-30)
    ly = max(ymax - ymin, 1e-30)
    key(i) = _morton2(UInt64(clamp(floor(Int, (xs[i] - xmin) / lx * (2^21 - 1)),
                                    0, 2^21 - 1)),
                      UInt64(clamp(floor(Int, (ys[i] - ymin) / ly * (2^21 - 1)),
                                    0, 2^21 - 1)))
    w = _forest_leaf_weights(weights, F.leaves)

    if !periodic_aware && weights === nothing
        perm = sortperm(collect(1:n), by = key)
        for r = 0:np-1
            lo = div(r * n, np) + 1
            hi = div((r + 1) * n, np)
            for k = lo:hi
                ranks[perm[k]] = Int32(r)
            end
        end
        return Partition(comm, np, ranks)
    end

    uf = periodic_aware ? leaf_components(F) : _UnionFind(n)
    groups = Dict{Int32,Vector{Int32}}()
    for i = 1:n
        r = _find!(uf, i)
        push!(get!(groups, r, Int32[]), Int32(i))
    end
    ckeys = Dict{Int32,UInt64}()
    gweights = Dict{Int32,Float64}()
    for (r, members) in groups
        ckeys[r] = minimum(key(Int(i)) for i in members)
        gweights[r] = sum(w[Int(i)] for i in members)
    end
    _assign_groups!(ranks, np, groups, ckeys, gweights)
    return Partition(comm, np, ranks)
end

function partition_forest(F::P4estForest, np::Integer;
                          periodic_aware::Bool = true,
                          weights = nothing,
                          comm::MPI.Comm = MPI.COMM_WORLD)
    leaves = forest_leaves(F)
    n = length(leaves)
    np >= 1 || error("JeGeom: partition_forest: nparts must be >= 1.")
    ranks = Vector{Int32}(undef, n)
    if np == 1
        fill!(ranks, Int32(0))
        return Partition(comm, 1, ranks)
    end
    keys = _morton_keys(F)
    w = _forest_leaf_weights(weights, leaves)

    if !periodic_aware && weights === nothing
        perm = sortperm(keys)
        for r = 0:np-1
            lo = div(r * n, np) + 1
            hi = div((r + 1) * n, np)
            for k = lo:hi
                ranks[perm[k]] = Int32(r)
            end
        end
        return Partition(comm, np, ranks)
    end

    uf = periodic_aware ? leaf_components(F) : _UnionFind(n)
    groups = Dict{Int32,Vector{Int32}}()
    for i = 1:n
        r = _find!(uf, i)
        push!(get!(groups, r, Int32[]), Int32(i))
    end
    ckeys = Dict{Int32,UInt64}()
    gweights = Dict{Int32,Float64}()
    for (r, members) in groups
        ckeys[r] = minimum(keys[Int(i)] for i in members)
        gweights[r] = sum(w[Int(i)] for i in members)
    end
    _assign_groups!(ranks, np, groups, ckeys, gweights)
    return Partition(comm, np, ranks)
end

partition_forest(F::QuadForest, ctx::Context;
                 periodic_aware::Bool = true, weights = nothing) =
    partition_forest(F, nranks(ctx); periodic_aware = periodic_aware,
                     weights = weights, comm = comm(ctx))

partition_forest(F::P4estForest, ctx::Context;
                 periodic_aware::Bool = true, weights = nothing) =
    partition_forest(F, nranks(ctx); periodic_aware = periodic_aware,
                     weights = weights, comm = comm(ctx))
