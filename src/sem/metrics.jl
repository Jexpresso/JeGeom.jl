# Element Jacobian at LGL nodes: signed area in 2D, |x_ξ × x_η| on a shell.

export element_jacobian, jacobian_range

function element_jacobian(hm::HighOrderMesh{2,Dp}, iel::Integer) where {Dp}
    G = ngl(hm)
    D = hm.basis.dψ
    TF = eltype(hm.coords)
    J = Matrix{TF}(undef, G, G)
    @inbounds for j = 1:G, i = 1:G
        xξ = zero(TF); yξ = zero(TF); zξ = zero(TF)
        xη = zero(TF); yη = zero(TF); zη = zero(TF)
        for k = 1:G
            pk = hm.conn[iel, k, j]
            qk = hm.conn[iel, i, k]
            xξ += D[k,i] * hm.coords[1, pk]; yξ += D[k,i] * hm.coords[2, pk]
            xη += D[k,j] * hm.coords[1, qk]; yη += D[k,j] * hm.coords[2, qk]
            if Dp == 3
                zξ += D[k,i] * hm.coords[3, pk]
                zη += D[k,j] * hm.coords[3, qk]
            end
        end
        if Dp == 2
            J[i,j] = xξ * yη - yξ * xη
        else
            cx = yξ * zη - zξ * yη
            cy = zξ * xη - xξ * zη
            cz = xξ * yη - yξ * xη
            J[i,j] = sqrt(cx*cx + cy*cy + cz*cz)
        end
    end
    return J
end

"""
    jacobian_range(hm) -> (Jmin, Jmax, element_of_min)

The smallest and largest Jacobian over every node of every element — the
standard grid-quality check (Jmin <= 0 means a folded element).
"""
function jacobian_range(hm::HighOrderMesh)
    Jmin, Jmax, imin = Inf, -Inf, 0
    for iel = 1:length(hm.linear.cells)
        J = element_jacobian(hm, iel)
        lo, hi = extrema(J)
        if lo < Jmin
            Jmin = lo; imin = iel
        end
        Jmax = max(Jmax, hi)
    end
    return Jmin, Jmax, imin
end
