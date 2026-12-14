# MPI context: a thin wrapper around MPI.COMM_WORLD. Readers and constructors
# take it explicitly; the library owns no global MPI state.

export Context, init!, finalize!, rank, nranks, comm, root_bcast, read_bcast

mutable struct Context
    comm::MPI.Comm
    rank::Int
    nranks::Int
end

"""
    init!(; threadlevel = :serialized) -> Context

Initialise MPI if it is not already initialised and wrap `MPI.COMM_WORLD`.
Safe to call from a serial programme (nranks == 1).
"""
function init!(; threadlevel::Symbol = :serialized)
    MPI.Initialized() || MPI.Init(threadlevel = threadlevel)
    c = MPI.COMM_WORLD
    return Context(c, MPI.Comm_rank(c), MPI.Comm_size(c))
end

function finalize!(::Context)
    MPI.Finalized() || MPI.Finalize()
    return nothing
end

rank(ctx::Context)   = ctx.rank
nranks(ctx::Context) = ctx.nranks
comm(ctx::Context)   = ctx.comm

"""
    root_bcast(ctx, f)

Evaluate `f()` on rank 0 and broadcast the (serialisable) result to every rank.
This is the pattern the mesh reader uses: one rank parses the file, everybody
gets an identical copy.
"""
function root_bcast(ctx::Context, f)
    x = ctx.rank == 0 ? f() : nothing
    return MPI.bcast(x, 0, ctx.comm)
end

"""
    read_bcast(ctx, path) -> Vector{UInt8}

Read a file on rank 0 and broadcast its bytes. Every rank gets the same bytes,
so a parser run on every rank is guaranteed to produce the same mesh; it also
avoids N ranks hammering the filesystem (and the 5 MB/s frp tunnel to the
cluster) with the same file.
"""
function read_bcast(ctx::Context, path::AbstractString)
    bytes = ctx.rank == 0 ? read(path) : UInt8[]
    return MPI.bcast(bytes, 0, ctx.comm)
end
