# ConnTable — CSR connectivity. Row i is t.ptrs[i]:t.ptrs[i+1]-1; getindex
# returns a view, so iterating a row does not allocate.

export ConnTable, rowlength

struct ConnTable{T <: Integer}
    ptrs::Vector{T}   # length nrow + 1
    data::Vector{T}
end

function ConnTable(rows::AbstractVector{<:AbstractVector{<:Integer}}; T::Type{<:Integer} = Int32)
    ptrs = Vector{T}(undef, length(rows) + 1)
    ptrs[1] = 1
    data = T[]
    for (i, r) in enumerate(rows)
        append!(data, T.(r))
        ptrs[i+1] = length(data) + 1
    end
    return ConnTable(ptrs, data)
end

Base.length(c::ConnTable) = length(c.ptrs) - 1
Base.getindex(c::ConnTable, i::Integer) = view(c.data, c.ptrs[i]:(c.ptrs[i+1]-1))
Base.getindex(c::ConnTable, i::Integer, j::Integer) = c.data[c.ptrs[i] + j - 1]
rowlength(c::ConnTable, i::Integer) = c.ptrs[i+1] - c.ptrs[i]

function Base.iterate(c::ConnTable, i::Int = 1)
    i > length(c) && return nothing
    return (c[i], i + 1)
end
Base.eltype(::Type{ConnTable{T}}) where {T} = SubArray{T,1,Vector{T},Tuple{UnitRange{Int}},true}
