# Distributed numbering of geometric entities from canonical integer keys.
# Each rank hashes its local unique keys to a bucket rank; the bucket owner
# deduplicates the keys, assigns contiguous global ids, and returns the id and
# the lowest rank that holds the key (a valid owner rank for that entity).

export number_keys

@inline function _mix64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

@inline function _key_bucket(key::NTuple{K,Int64}, np::Int) where {K}
    h = UInt64(0x243f6a8885a308d3)
    for v in key
        h = _mix64(h ⊻ reinterpret(UInt64, v))
    end
    return Int(h % UInt64(np))
end

"""
    number_keys(keys, comm = MPI.COMM_WORLD) -> (gids, owners, nglobal)

Assign contiguous global ids `1:nglobal` to the union of the local key vectors
on all ranks. `keys` must be unique within each rank. `owners[i]` is the lowest
rank that holds `keys[i]` (0-based), and is identical on every rank holding the
same key.
"""
function number_keys(keys::AbstractVector{NTuple{K,Int64}},
                     comm::MPI.Comm = MPI.COMM_WORLD) where {K}
    n = length(keys)
    np = MPI.Comm_size(comm)
    rank = MPI.Comm_rank(comm)
    if np == 1
        return collect(Int64, 1:n), zeros(Int32, n), Int64(n)
    end
    buckets = [Int[] for _ = 1:np]
    for i = 1:n
        b = _key_bucket(keys[i], np)
        push!(buckets[b + 1], i)
    end
    send_counts = Int32[length(buckets[b]) for b = 1:np]
    send_flat = Vector{Int64}(undef, K * n)
    pos = 1
    for b = 1:np, i in buckets[b]
        for k = 1:K
            send_flat[pos] = keys[i][k]
            pos += 1
        end
    end
    recv_counts = MPI.Alltoall(MPI.UBuffer(send_counts, 1), comm)
    recv_flat = Vector{Int64}(undef, K * sum(recv_counts))
    MPI.Alltoallv!(MPI.VBuffer(send_flat, Int32.(K) .* send_counts),
                   MPI.VBuffer(recv_flat, Int32.(K) .* recv_counts), comm)

    # This rank is the bucket owner for everything in recv_flat.
    keymap = Dict{NTuple{K,Int64},Int}()
    nkeys = 0
    minrank = Int32[]
    req_uid = Vector{Int32}(undef, sum(recv_counts))
    pos = 1
    q = 1
    for src = 0:np-1
        nc = Int(recv_counts[src + 1])
        for _ = 1:nc
            key = ntuple(k -> recv_flat[pos + k - 1], K)
            pos += K
            uid = get(keymap, key, 0)
            if uid == 0
                nkeys += 1
                uid = nkeys
                keymap[key] = uid
                push!(minrank, Int32(src))
            elseif Int32(src) < minrank[uid]
                minrank[uid] = Int32(src)
            end
            req_uid[q] = Int32(uid)
            q += 1
        end
    end
    owned = MPI.Allgather(nkeys, comm)
    base = sum(Int.(owned[1:rank]); init = 0)
    nglobal = Int64(sum(Int.(owned)))

    send_resp = Vector{Int64}(undef, 2 * length(req_uid))
    resp_counts = Int32[2 * recv_counts[j] for j = 1:np]
    rpos = 1
    for q = 1:length(req_uid)
        uid = Int(req_uid[q])
        send_resp[rpos] = Int64(base + uid)
        send_resp[rpos + 1] = Int64(minrank[uid])
        rpos += 2
    end
    recv_resp = Vector{Int64}(undef, 2 * n)
    recv_resp_counts = Int32[2 * send_counts[j] for j = 1:np]
    MPI.Alltoallv!(MPI.VBuffer(send_resp, resp_counts),
                   MPI.VBuffer(recv_resp, recv_resp_counts), comm)

    gids = Vector{Int64}(undef, n)
    owners = Vector{Int32}(undef, n)
    rpos = 1
    for b = 1:np, i in buckets[b]
        gids[i] = recv_resp[rpos]
        owners[i] = Int32(recv_resp[rpos + 1])
        rpos += 2
    end
    return gids, owners, nglobal
end
