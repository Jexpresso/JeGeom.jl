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

"""
    partition_forest(F, nparts; periodic_aware = true) -> Partition

Assign leaves to `nparts` ranks (contiguous Morton blocks). With
`periodic_aware`, periodic partners always share a rank. `Partition.cell_to_rank`
indexes `forest_leaves(F)`.
"""
function partition_forest(F::QuadForest, np::Integer; periodic_aware::Bool = true)
    n = nleaves(F)
    np >= 1 || error("JeGeom: partition_forest: nparts must be >= 1.")
    ranks = Vector{Int32}(undef, n)
    if np == 1
        fill!(ranks, Int32(0))
        return Partition(MPI.COMM_WORLD, 1, ranks)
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

    if !periodic_aware
        perm = sortperm(collect(1:n), by = key)
        for r = 0:np-1
            lo = div(r * n, np) + 1
            hi = div((r + 1) * n, np)
            for k = lo:hi
                ranks[perm[k]] = Int32(r)
            end
        end
        return Partition(MPI.COMM_WORLD, np, ranks)
    end

    uf = leaf_components(F)
    groups = Dict{Int32,Vector{Int32}}()
    for i = 1:n
        r = _find!(uf, i)
        push!(get!(groups, r, Int32[]), Int32(i))
    end
    ckeys = Dict{Int32,UInt64}()
    for (r, members) in groups
        kmin = typemax(UInt64)
        for i in members
            kmin = min(kmin, key(Int(i)))
        end
        ckeys[r] = kmin
    end
    order = sort!(collect(keys(groups)); by = r -> ckeys[r])
    weights = [length(groups[r]) for r in order]
    cum = cumsum(weights)
    total = cum[end]
    t = 1
    for r = 0:np-1
        target = r == np - 1 ? total : cld((r + 1) * total, np)
        t0 = t
        while t <= length(order) && (cum[t] <= target || t == t0)
            for i in groups[order[t]]
                ranks[i] = Int32(r)
            end
            t += 1
        end
        t > length(order) && break
    end
    return Partition(MPI.COMM_WORLD, np, ranks)
end

partition_forest(F::QuadForest, ctx::Context; periodic_aware::Bool = true) =
    partition_forest(F, nranks(ctx); periodic_aware = periodic_aware)
