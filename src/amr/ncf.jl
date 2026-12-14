# Nodal interpolation for non-conforming faces (interior or periodic).
# Given a FaceNeighbor (our face -> neighbour face), the weights express the
# LGL values on our face grid from the values on the neighbour's face grid.
# Same-level maps give permutation matrices; coarse/fine maps give the usual
# 2:1 hanging-face interpolation.

export face_interpolation_weights

function _lagrange_row(xi::Vector{Float64}, x::Float64)
    G = length(xi)
    w = zeros(G)
    for c = 1:G
        p = 1.0
        for m = 1:G
            m == c && continue
            p *= (x - xi[m]) / (xi[c] - xi[m])
        end
        w[c] = p
    end
    return w
end

# M[a, c] = Lagrange basis c (on xi) evaluated at scale*xi[a] + shift.
function _face_lagrange(xi::Vector{Float64}, scale::Float64, shift::Float64)
    G = length(xi)
    M = Matrix{Float64}(undef, G, G)
    for a = 1:G
        @views M[a, :] .= _lagrange_row(xi, scale * xi[a] + shift)
    end
    return M
end

"""
    face_interpolation_weights(basis, nb, face) -> Matrix{Float64}

Weights `W` such that the nodal values on our face (`u_ours = W * u_neighbour`)
follow from the neighbour's face values for a `FaceNeighbor` `nb` across our
face `face` (0-based, same convention as `face_neighbors`).

Face-grid ordering: lexicographic over the face's tangent axes in ascending
axis order, first tangent axis fastest (2D: one axis, length `ngl`;
3D: `ngl^2`). Polynomials of degree <= `nop` in the neighbour's tangent
coordinates are reproduced exactly.
"""
function face_interpolation_weights(basis::LGLBasis, nb::FaceNeighbor{D},
                                    face::Integer) where {D}
    G = basis.ngl
    xi = Float64.(collect(basis.ξ))
    d = Int(face) >> 1
    ta = _tangent_axes(d, D)
    dn = Int(nb.perm[d+1]) - 1
    tb = _tangent_axes(dn, D)
    L = Vector{Matrix{Float64}}(undef, D-1)
    src = Vector{Int}(undef, D-1)
    for k = 1:D-1
        j = findfirst(j -> Int(nb.perm[ta[j]+1]) == tb[k] + 1, 1:D-1)
        j === nothing &&
            error("JeGeom: face_interpolation_weights: map is not a face symmetry.")
        ax = ta[j] + 1
        L[k] = _face_lagrange(xi, Float64(nb.scale[ax]), Float64(nb.shift[ax]))
        src[k] = j
    end
    if D == 2
        return L[1]
    else
        W = zeros(G * G, G * G)
        for b = 1:G, a = 1:G
            m = a + G * (b - 1)
            idx = (a, b)
            for c2 = 1:G, c1 = 1:G
                nidx = c1 + G * (c2 - 1)
                W[m, nidx] = L[1][idx[src[1]], c1] * L[2][idx[src[2]], c2]
            end
        end
        return W
    end
end
