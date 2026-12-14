# AMR backend interface.
# Cell = (anchor, tree, level); Connectivity = signed-permutation face glues
# (periodic glues included); FaceNeighbor carries the shared-face reference map.

export Cell, Connectivity, FaceNeighbor, CellRelation, AbstractForest
export max_forest_level, cell_length, cell_children, cell_parent, cell_key

const max_forest_level = 30

struct Cell{D}
    x::NTuple{D,Int32}     # anchor, lower corner in tree coordinates
    tree::Int32
    level::Int8
end

Base.:(==)(a::Cell{D}, b::Cell{D}) where {D} =
    a.tree == b.tree && a.level == b.level && a.x == b.x
Base.hash(c::Cell, h::UInt) = hash((c.tree, c.level, c.x), h)

cell_length(level::Integer) = Int32(1) << (max_forest_level - level)
cell_length(c::Cell) = cell_length(c.level)

function cell_children(c::Cell{D}) where {D}
    h = cell_length(c.level + 1)
    out = Vector{Cell{D}}(undef, 1 << D)
    for ch = 0:(1 << D)-1
        x = ntuple(d -> c.x[d] + (((ch >> (d-1)) & 1) == 1 ? h : Int32(0)), D)
        out[ch+1] = Cell{D}(x, c.tree, c.level + 1)
    end
    return out
end

function cell_parent(c::Cell{D}) where {D}
    c.level == 0 && return c
    h = cell_length(c.level)
    x = ntuple(d -> c.x[d] & ~h, D)
    return Cell{D}(x, c.tree, c.level - 1)
end

# A stable key for dictionaries: (tree, level, anchor...)
cell_key(c::Cell{D}) where {D} = (Int(c.tree), Int(c.level), c.x...)

# Coarse connectivity: signed-permutation face glues between trees.
# Local face f = 2n+s+1 (f = 2n+s with f stored 1-based); neighbor 0 = boundary.
# Periodic faces are ordinary glues here, so balance/ghosts/neighbors/partition
# see them from the start.
struct Connectivity{D}
    ntrees::Int
    neighbor::Matrix{Int32}          # ntrees × 2D   neighbour tree (0 = boundary)
    neighbor_face::Matrix{Int8}      # ntrees × 2D   neighbour's local face (1-based)
    perm::Array{Int8,3}              # ntrees × 2D × D
    flip::Array{Int8,3}              # ntrees × 2D × D
end

function Connectivity{D}(ntrees::Integer) where {D}
    return Connectivity{D}(ntrees,
                           zeros(Int32, ntrees, 2D),
                           fill(Int8(-1), ntrees, 2D),
                           zeros(Int8, ntrees, 2D, D),
                           zeros(Int8, ntrees, 2D, D))
end

# Face neighbour in the reference coordinates of both leaves.
# r[perm[d]] = scale[d] * xi[d] + shift[d], with the shared piece
# lo <= xi <= hi in this leaf's reference coordinates.
struct FaceNeighbor{D}
    tree::Int32
    face::Int8
    level::Int8
    perm::NTuple{D,Int8}          # our axis d maps to neighbour axis perm[d]
    lo::NTuple{D,Float64}
    hi::NTuple{D,Float64}
    scale::NTuple{D,Float64}
    shift::NTuple{D,Float64}
    owner::Int32
    gid::Int64
end

function (nb::FaceNeighbor{D})(xi::NTuple{D,Float64}) where {D}
    r = zeros(D)
    for d = 1:D
        r[Int(nb.perm[d])] = nb.scale[d] * xi[d] + nb.shift[d]
    end
    return ntuple(i -> r[i], D)
end

# How one new leaf relates to the old leaves it came from.
struct CellRelation
    kind::Symbol           # :same, :refined, :coarsened
    new::Cell
    old::Vector{Cell}      # 1 for :same/:refined, n for :coarsened
end

#---------------------------------------------------------------------------------
# Interface (docstring only — implementations in Forest.jl / future adapters)
#---------------------------------------------------------------------------------
abstract type AbstractForest{D} end
