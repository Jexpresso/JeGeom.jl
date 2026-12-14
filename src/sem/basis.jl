# Legendre–Gauss–Lobatto nodes, weights and nodal derivative matrix.
# dψ[i,j] = dL_i/dξ(ξ_j); nop is the polynomial order, ngl = nop + 1.

export LGLBasis, lgl_nodes, lgl_weights, derivative_matrix

struct LGLBasis{TF<:AbstractFloat}
    nop::Int          # polynomial order
    ngl::Int          # nop + 1
    ξ::Vector{TF}     # nodes, ascending in [-1, 1]
    ω::Vector{TF}     # weights
    dψ::Matrix{TF}    # dψ[i,j] = dL_i/dξ(ξ_j)
end

function LGLBasis(nop::Integer; TF::Type{<:AbstractFloat} = Float64)
    nop >= 1 || error("JeGeom: nop must be >= 1 (ngl = nop+1 >= 2).")
    N = Int(nop)
    ngl = N + 1
    ξ = Vector{TF}(undef, ngl)
    ω = Vector{TF}(undef, ngl)
    _lgl_nodes_weights!(ξ, ω, N)
    dψ = _lgl_derivative(ξ)
    return LGLBasis{TF}(N, ngl, ξ, ω, dψ)
end

lgl_nodes(b::LGLBasis) = b.ξ
lgl_weights(b::LGLBasis) = b.ω
derivative_matrix(b::LGLBasis) = b.dψ

# Legendre P_N, P'_N, P''_N by the three-term recurrence.
function _legendre_derivs(N::Int, x::T) where {T<:AbstractFloat}
    N == 0 && return (one(T), zero(T), zero(T))
    p0, d0, s0 = one(T), zero(T), zero(T)
    p1, d1, s1 = x, one(T), zero(T)
    for k = 2:N
        a = T(2k - 1)
        b = T(k - 1)
        p2 = (a * x * p1 - b * p0) / T(k)
        d2 = (a * (p1 + x * d1) - b * d0) / T(k)
        s2 = (a * (T(2) * d1 + x * s1) - b * s0) / T(k)
        p0, d0, s0 = p1, d1, s1
        p1, d1, s1 = p2, d2, s2
    end
    return (p1, d1, s1)
end

_legendre(N::Int, x::T) where {T<:AbstractFloat} = _legendre_derivs(N, x)[1]

function _lgl_nodes_weights!(ξ::Vector{T}, ω::Vector{T}, N::Int) where {T<:AbstractFloat}
    ngl = N + 1
    if N == 1
        ξ[1] = -one(T); ξ[2] = one(T)
        ω[1] = one(T);  ω[2] = one(T)
        return
    end
    ξ[1] = -one(T); ξ[ngl] = one(T)
    ω[1] = T(2) / (T(N) * T(N + 1))
    ω[ngl] = ω[1]
    niter = 100
    tol = T(4) * eps(T)
    for j = 1:div(N + 1, 2) - 1       # interior nodes, one half + mirror
        x = -cos(T(j + 0.25) * T(π) / T(N) - T(3) / (T(8) * T(N) * T(π) * T(j + 0.25)))
        for _ = 1:niter
            p, dp, ddp = _legendre_derivs(N, x)
            dx = -dp / ddp
            x += dx
            abs(dx) <= tol * max(abs(x), one(T)) && break
        end
        p, dp, ddp = _legendre_derivs(N, x)
        k = j + 1
        ξ[k] = x
        ξ[ngl + 1 - k] = -x
        w = T(2) / (T(N) * T(N + 1) * p * p)
        ω[k] = w
        ω[ngl + 1 - k] = w
    end
    if iseven(N)
        p, _, _ = _legendre_derivs(N, zero(T))
        k = div(N, 2) + 1
        ξ[k] = zero(T)
        ω[k] = T(2) / (T(N) * T(N + 1) * p * p)
    end
    return
end

function _lgl_derivative(ξ::Vector{T}) where {T<:AbstractFloat}
    ngl = length(ξ)
    N = ngl - 1
    dψ = Matrix{T}(undef, ngl, ngl)
    pn = [_legendre(N, x) for x in ξ]
    for j = 1:ngl, i = 1:ngl
        if i != j
            dψ[i, j] = (pn[j] / pn[i]) / (ξ[j] - ξ[i])
        end
    end
    # column sums of the derivative of a partition of unity vanish:
    #   Σ_i dL_i/dξ(ξ_j) = 0
    for j = 1:ngl
        s = zero(T)
        for i = 1:ngl
            i == j && continue
            s += dψ[i, j]
        end
        dψ[j, j] = -s
    end
    return dψ
end
