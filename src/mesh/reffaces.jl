# Reference face orientations for tensor-product cells.
# A face grid is parameterized by (a, b) = (1, 1), (G, 1), (G, G), (1, G)
# at its four loop corners. These helpers map a face grid onto a cell's
# (i, j, k) indices and relate two cells' loops by a square symmetry.

# (i, j, k) of face-grid point (a, b) on local Hex8 face lf.
@inline function cell_face_index(::Hex8, lf::Integer, a::Integer, b::Integer, G::Integer)
    lf == 1 && return (b, a, 1)
    lf == 2 && return (a, 1, b)
    lf == 3 && return (G, a, b)
    lf == 4 && return (G + 1 - a, G, b)
    lf == 5 && return (1, G + 1 - a, b)
    return (a, b, G)
end

# D4 element as (transpose, flip_u, flip_v); offsets are 0-based in [0, G-1].
@inline function d4_apply(t::NTuple{3,Bool}, u::Integer, v::Integer, G::Integer)
    n = G - 1
    u1 = t[2] ? n - u : u
    v1 = t[3] ? n - v : v
    return t[1] ? (v1, u1) : (u1, v1)
end

# Offset pair of corner j (1..4).
@inline function d4_corner_offsets(j::Integer, G::Integer)
    n = G - 1
    j == 1 && return (0, 0)
    j == 2 && return (n, 0)
    j == 3 && return (n, n)
    return (0, n)
end

@inline function d4_corner_index(u::Integer, v::Integer, G::Integer)
    n = G - 1
    u == 0 && v == 0 && return 1
    u == n && v == 0 && return 2
    u == n && v == n && return 3
    return 4
end

"""
    d4_between(local_corners, canonical_corners, G) -> (transpose, flip_u, flip_v)

Square symmetry mapping a local face grid onto the canonical face grid, from
the corner correspondence between the two loops.
"""
const _D4_TRANSFORMS = ((false, false, false), (false, true, false),
                        (false, false, true), (false, true, true),
                        (true, false, false), (true, true, false),
                        (true, false, true), (true, true, true))

# Corner permutation (1..4) of a D4 transform.
function d4_corner_perm(t::NTuple{3,Bool})
    return ntuple(4) do j
        u, v = d4_corner_offsets(j, 2)
        u2, v2 = d4_apply(t, u, v, 2)
        d4_corner_index(u2, v2, 2)
    end
end

function d4_from_perm(perm)
    for t in _D4_TRANSFORMS
        d4_corner_perm(t) == perm && return t
    end
    error("JeGeom: d4_from_perm: corner correspondence is not a square symmetry.")
end

function d4_between(local_corners, canonical_corners, G::Integer)
    for t in _D4_TRANSFORMS
        ok = true
        for j = 1:4
            u, v = d4_corner_offsets(j, G)
            u2, v2 = d4_apply(t, u, v, G)
            if canonical_corners[d4_corner_index(u2, v2, G)] != local_corners[j]
                ok = false
                break
            end
        end
        ok && return t
    end
    error("JeGeom: d4_between: face loops do not match.")
end
