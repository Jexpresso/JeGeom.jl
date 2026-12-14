# Partitioning and distributed-mesh bookkeeping. The mesh is replicated;
# partition_cells is deterministic and local_mesh extracts one rank's cells.

export Partition, GlobalNumbering, DistributedMesh
export partition_cells, local_mesh, rank_of, local_cells_of, nlocal_cells

struct Partition
    comm::MPI.Comm
    nparts::Int
    cell_to_rank::Vector{Int32}
end

rank_of(p::Partition, iel::Integer) = p.cell_to_rank[iel]
local_cells_of(p::Partition, r::Integer) = findall(==(Int32(r)), p.cell_to_rank)
nlocal_cells(p::Partition, r::Integer) = count(==(Int32(r)), p.cell_to_rank)

struct GlobalNumbering
    local_to_global::Vector{Int64}
    local_to_owner::Vector{Int32}
    own_to_local::Vector{Int32}
end

struct DistributedMesh{MD<:MeshData}
    meshdata::MD
    part::Partition
    cells::GlobalNumbering
end

#---------------------------------------------------------------------------------
# Morton key of the cell centroids (x,y interleaved, 21 bits each).
#---------------------------------------------------------------------------------
@inline function _spread21(x::UInt64)
    x &= 0x1fffff
    x = (x | (x << 32)) & 0x1f00000000ffff
    x = (x | (x << 16)) & 0x1f0000ff0000ff
    x = (x | (x << 8))  & 0x100f00f00f00f00f
    x = (x | (x << 4))  & 0x10c30c30c30c30c3
    x = (x | (x << 2))  & 0x1249249249249249
    return x
end
@inline _morton2(ix::UInt64, iy::UInt64) = _spread21(ix) | (_spread21(iy) << 1)

"""
    partition_cells(md, ctx; method = :morton) -> Partition

Split the cells over `nranks(ctx)` in contiguous Morton blocks (the same rule
for a level-0 forest: equal counts per rank, spatially compact).
"""
function partition_cells(md::MeshData, ctx::Context; method::Symbol = :morton)
    n = ncell(md.mesh)
    np = nranks(ctx)
    cell_to_rank = Vector{Int32}(undef, n)
    if np == 1
        fill!(cell_to_rank, Int32(0))
        return Partition(ctx.comm, np, cell_to_rank)
    end
    method === :morton || error("JeGeom: partition_cells: unknown method $method.")
    cx = Vector{Float64}(undef, n)
    cy = Vector{Float64}(undef, n)
    for iel = 1:n
        c = cell_centroid(md.mesh, iel)
        cx[iel] = c[1]; cy[iel] = c[2]
    end
    xmin, xmax = extrema(cx); ymin, ymax = extrema(cy)
    lx = max(xmax - xmin, 1e-30); ly = max(ymax - ymin, 1e-30)
    keys = Vector{UInt64}(undef, n)
    for iel = 1:n
        ix = UInt64(clamp(floor(Int, (cx[iel] - xmin) / lx * (2^21 - 1)), 0, 2^21 - 1))
        iy = UInt64(clamp(floor(Int, (cy[iel] - ymin) / ly * (2^21 - 1)), 0, 2^21 - 1))
        keys[iel] = _morton2(ix, iy)
    end
    perm = sortperm(keys)
    for r = 0:np-1
        lo = div(r * n, np) + 1
        hi = div((r + 1) * n, np)
        for k = lo:hi
            cell_to_rank[perm[k]] = Int32(r)
        end
    end
    return Partition(ctx.comm, np, cell_to_rank)
end

"""
    local_mesh(md, part, r) -> MeshData

Extract rank r's cells with local node numbering (vertices sorted by their
global id, so the local numbering is deterministic). Physical boundary tags are
recovered by testing the local boundary edges against the parent boundary
segments.
"""
function local_mesh(md::MeshData{2,Dp,Quad4,TF}, part::Partition, r::Integer) where {Dp,TF}
    m = md.mesh
    t = md.topology
    cells_local = local_cells_of(part, r)
    isempty(cells_local) && error("JeGeom: rank $r owns no cells.")

    # local node map: parent node id -> local id, sorted by parent id
    parent_nodes = Int32[]
    for iel in cells_local
        append!(parent_nodes, m.cells[iel])
    end
    sort!(parent_nodes)
    unique!(parent_nodes)
    g2l = Dict{Int32,Int32}(pn => Int32(i) for (i, pn) in enumerate(parent_nodes))

    coords = Matrix{TF}(undef, Dp, length(parent_nodes))
    for (i, pn) in enumerate(parent_nodes)
        @views coords[:, i] .= m.coords[:, pn]
    end

    cell_tags_parent = t.labels.d_to_dface_to_entity[3]
    cells = Vector{Vector{Int32}}()
    cell_tags = Int32[]
    for iel in cells_local
        push!(cells, Int32[g2l[p] for p in m.cells[iel]])
        push!(cell_tags, cell_tags_parent[iel])
    end

    # boundary tags: match local boundary midpoints to parent boundary segments
    scale = maximum(abs, coords)
    tol = 1e-9 * max(scale, 1.0)
    parent_bedges = Tuple{NTuple{2,NTuple{Dp,Float64}},Int32}[]
    for f in t.boundary
        tag = face_tag(t, f)
        tag > 0 || continue
        a, b = t.edges[f][1], t.edges[f][2]
        pa = ntuple(d -> Float64(m.coords[d, a]), Dp)
        pb = ntuple(d -> Float64(m.coords[d, b]), Dp)
        push!(parent_bedges, ((pa, pb), tag))
    end

    placeholder = FaceLabeling([length(parent_nodes), 0, length(cells)];
                               tag_to_name = t.labels.tag_to_name)
    m0 = Mesh(coords, ConnTable(cells; T = Int32), Quad4(), placeholder)
    t0 = build_topology(m0, Quad4(), Dict{Int32,Int32}(),
                        Dict{Tuple{Int32,Int32},Int32}(), Dict{Tuple,Int32}(),
                        cell_tags; tag_to_name = t.labels.tag_to_name)

    edge_tags = Dict{Tuple{Int32,Int32},Int32}()
    for f in t0.boundary
        a, b = t0.edges[f][1], t0.edges[f][2]
        pa = ntuple(d -> Float64(coords[d, a]), Dp)
        pb = ntuple(d -> Float64(coords[d, b]), Dp)
        pm = ntuple(d -> 0.5 * (pa[d] + pb[d]), Dp)
        tag = Int32(0)
        for ((qa, qb), ttag) in parent_bedges
            if _point_on_segment(pm, qa, qb, tol)
                tag = ttag
                break
            end
        end
        tag > 0 && (edge_tags[_key2(a, b)] = tag)
    end

    raw = RawMesh(2, Dp, Quad4(), coords, cells, cell_tags,
                  Dict{Int32,Int32}(), edge_tags, Dict{Tuple,Int32}(),
                  t.labels.tag_to_name)
    return mesh_data(raw)
end
