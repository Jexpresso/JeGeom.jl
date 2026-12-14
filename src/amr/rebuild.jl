# High-order rebuild from a (possibly refined) linear mesh; today a thin wrapper
# over build_high_order.

export rebuild_high_order

"""
    rebuild_high_order(md, nop) -> HighOrderMesh

Build the SEM high-order mesh on the linear mesh + topology `md`.
"""
rebuild_high_order(md::MeshData, nop_::Integer) = build_high_order(md, nop_)
