# Periodicity: design contract for JeGeom

> 目标：周期边界不是事后补丁，而是网格、森林、DOF 三层的一等公民。
> 原则：**几何保留镜像节点，解只保留每个周期轨道一个 DOF；周期拓扑进森林
> connectivity；AMR 先用"周期感知标记"，周期非协调面留作可选扩展。**

---

## 1. 数据模型

```julia
struct PeriodicPair
    tag_a::Int          # physical tag on one side (e.g. "periodicX_low")
    tag_b::Int          # the other side
    shift::NTuple{3,Float64}       # x_b = shift + R * x_a
    rotation::NTuple{9,Float64}    # R, usually identity
end

struct Periodicity
    pairs::Vector{PeriodicPair}
end
```

`MeshData` 增加：

```julia
dof_of_node :: Vector{Int32}   # 镜像节点 -> 周期轨道（DOF）
n_dof       :: Int
periodicity :: Periodicity
```

- `mesh.coords` / `mesh.cells` **不变**：每个周期位置仍然有自己的镜像节点和坐标。
  几何、Jacobian、VTK 全部正确。
- 只有**解**按 `dof_of_node` 合并：`q[dof_of_node[ip]]`。
- 镜像节点数 ≥ DOF 数；例如 2D 周期盒子的四个角在 DOF 上是一个点。

## 2. 建网格时做什么

1. 从 `.msh` 读物理组，按 `PeriodicPair` 选出两组边界实体。
2. 配对实体：
   - **顶点**：`x_b = shift + R x_a`（坐标 key 要做容差 + `+0.0` 规范化，
     避免 `-0.0` 和舍入误差；Jexpresso 踩过这个坑）。
   - **边**：端点配对后，边上的 LGL 节点映射为
     `l ↔ l`（同向）或 `l ↔ ngl+1-l`（反向）。
   - **面（3D）**：4 个角点的对应关系给出一个 D4 元素（旋转/反射/转置），
     张量积 LGL 网格 `(i,j)` 按同一个 D4 映射到对面。LGL 节点在 D4 下精确对应，
     没有插值误差。
3. 对所有配对做 **union-find**：
   - 多个周期方向（torus）取传递闭包；
   - 角点可以有 2^d 个镜像，全部并成一个 DOF。
4. DOF 编号 = union-find 的根，压缩成 `1..n_dof`。
5. 记录 `dof_of_node`；周期元数据写进缓存/restart 指纹。

## 3. 算子和 DSS

| 层 | 改动 |
|---|---|
| RHS / 组装 | `RHS[dof_of_node[connijk[e,i,j]]]`（镜像节点 -> DOF） |
| 质量矩阵 | `M_dof[dof] += M_image[ip]`，然后 `Minv = 1/M_dof` |
| DSS | `ip2gip[ip] = gid_of_dof[dof_of_node[ip]]`；`assemble_mpi!` 按全局 DOF 求和，再散射回镜像节点 |
| 输出 / restart | 把 DOF 值展开回 `npoin` 个镜像节点（VTK、restart 文件仍按镜像写） |

**注意**：`Minv` 必须按"镜像质量和"求逆，不能对每个镜像单独求逆——
周期 DSS 等价于把两份质量加在一起。

## 4. 森林 / AMR

### 4.1 周期拓扑进 connectivity

森林的 `Connectivity{D}` 必须支持周期 face glue：

- p4est 语义：`tree_to_tree[tree, face]` 指向伙伴 tree/face，带 signed permutation；
- hyperforest 语义：`TreeFace` 的 `perm/flip` 本来就允许指向任意 tree（包括周期）；
- 结构化盒子可以用 `brick(n, periodic)`；非结构 gmsh 网格用第 2 节的配对结果填
  `tree_to_tree/tree_to_face`。

这样 refine/coarsen、**2:1 balance**、ghost、`face_neighbors`、partition 全部
自动看到周期面。**不要**在事后用几何位置重新发现周期关系。

### 4.2 方案 A：周期感知标记（第一版，默认）

独立标记会让左边界单元细化、右边界不细化，周期面变成非协调面。
第一版用标记约束避免它：

1. 记录周期**单元对**（由边界实体配对派生，多个方向做闭包）；
2. 每步算完 flags 后，对每个周期对取并：
   - 任一侧 `refine` → 两侧都 `refine`；
   - 任一侧 `coarsen` → 两侧都 `coarsen`；
3. 再做 2:1 balance。

结果：周期面**永远共形**，`dof_of_node` 保持 1:1 配对；不需要迭代
"refine → 检测 → 再 refine"。代价是周期附近多一层单元。

### 4.3 方案 B：周期非协调面（后续，可选）

允许两侧不同层，把周期面当普通 NCF 面：

- `face_neighbors` 返回跨周期面的所有细叶子 + 参考坐标映射；
- CG 层把"周期配对"和"悬挂节点插值"组合：粗侧面节点 = 细侧节点插值；
- 复用内部 NCF 的 `IPc/IPp`/mortar 机制，只把邻居查找换成周期映射；
- 3D 还要组合 D4 置换与多层细化模式；AMR restart 要保存周期+NCF 元数据。

方案 B 单元数最优，但工作量明显更大；**A 不阻塞 B**：接口里
`FaceNeighbor` 已带周期变换，mortar 层不要假设周期面必须同层。

**已实现（2026-12-14）**：
- 森林 `scheme = :ncf`（`P4estForest` 与参考 `QuadForest`）：`refine!/coarsen!`
  不做周期闭包、`balance!` 只做 2:1（p4est 的周期 glue 已在 connectivity 里，
  2:1 自动跨周期面）；周期面两侧可以不同层。
- `face_neighbors` 在周期 NCF 面上返回细侧 1 个粗邻居（切向 `scale=±0.5`）或
  粗侧多个细邻居（`lo/hi` 为各自的子块，`scale=±2`），映射含周期 D4 置换；
  2D 与参考后端逐项一致，3D 物理坐标 + 周期平移逐点吻合。
- `face_kind(F, c, f)` 返回 `:periodic | :interior | :boundary`，CG 层据此区分
  周期缝与普通内部面。
- `face_interpolation_weights(basis, nb, f)`：由邻居面节点值得到本面节点值的
  LGL 插值矩阵（同层映射为置换矩阵，粗/细为 2:1 悬挂插值，3D 为张量积 + 轴
  置换），对邻居切向坐标中次数 ≤ nop 的多项式精确成立。

**留给 Jexpresso CG 层**：把 face 插值矩阵、周期 DOF 轨道和内部 NCF 的
IPc/IPp/mortar 组装成全局约束算符；AMR restart 保存周期+NCF 元数据。

## 5. 分区

可选 `:periodic_aware` 模式：

1. 先对基本域（不含镜像）做 Morton 划分（`partition_forest`，支持权重）；
2. 把周期伙伴单元指定给同一个 rank（`leaf_components` union-find；周期 NCF
   面两侧不同层时也整组分配）；
3. 这样所有周期对都变成 rank 本地，周期方向完全不进 MPI halo。

`QuadForest` 与 `P4estForest`（2D/3D，串行/复制森林）都实现了
`partition_forest(F, np; periodic_aware, weights)` 和 `leaf_components(F)`。
这是真正降低 MPI 成本的手段。代价只是边界那一薄层单元的负载略不均。

周期 NCF 森林的 checkpoint 通过 `load_forest(md, file; per, scheme)` 恢复
周期元数据；`periodic_closure(F::P4estForest, cells)` 提供与 `QuadForest`
相同的方案 A 闭包接口。

## 6. 边界情况清单

- **多周期方向**：union-find 闭包；torus 的角点/棱边。
- **倾斜/非正交周期面**：`PeriodicPair` 带正交 `rotation`；配对仍用角点集合。
- **混合边界**：角点同时属于周期面和壁面时，只按声明的 tag 配对；壁面检测要
  排除周期 tag。
- **精确几何**：周期边界若同时有 exact geometry（例如球壳缝），两侧投影必须
  一致；`project_to_shell!` 在镜像节点上分别执行即可。
- **坐标 key**：`round` + `abs(0.0)` 规范化；容差相对网格尺度。
- **AMR restart**：从叶子列表重建后，周期配对必须确定性重算；元数据进 fingerprint。
- **1D/2D/3D**：2D 只有边配对（最简单，先做）；3D 需要面 D4。
- **DG**：DG 不需要 CG 的 DOF 合并；周期面用普通 face flux 配对即可，可复用同一
  `PeriodicPair` 元数据。

## 7. 验收测试

1. **1D/2D 周期通道**：给每个 DOF 赋随机值，`assemble_mpi!` 后两侧镜像节点的值
   逐位相等；质量守恒 `δmass/mass ~ 1e-15`。
2. **高阶配对**：边反向、面 D4 的每种对称各一个用例；配对后的节点坐标经周期
   变换逐位相等。
3. **多方向**：2D torus（periodicX + periodicY），四角同一个 DOF。
4. **AMR 方案 A**：人为只标记一侧，检查伙伴单元被强制标记；周期面共形；
   2:1 balance 后仍共形。
5. **MPI**：1/2/8 rank 的 `dof_of_node` 轨道和全局 DOF 编号一致。
6. **分区**：`:periodic_aware` 下周期对同 rank；周期 halo 为空。

## 8. 落地顺序

进度（2026-12-14）：1–6 已完成并有测试（`test_periodic.jl`、`test_periodic3d.jl`、
`test_forest.jl`）。

1. ✅ `PeriodicPair` + 顶点/边配对 + `dof_of_node`（2D，正交周期）；
2. ✅ 2D torus + 多方向 union-find；
3. ✅ DOF 散射工具（`sum_to_dof` / `expand_to_nodes`，2D 验证）；
4. ✅ AMR 方案 A（周期感知标记）+ 森林 connectivity 的周期 glue（2D 森林）；
5. ✅ 3D 面 D4 配对（Hex8 边界配对 + 顶点/边/面节点的 DOF 图）；
6. ✅ 可选：`:periodic_aware` 分区（`partition_forest`）；
7. ✅ 方案 B（周期 NCF）的网格/接口部分：`:ncf` 模式、`face_neighbors` 跨周期 NCF 面、`face_kind`、`face_interpolation_weights`；周期 NCF 森林的 save/load、周期感知加权分区和 `periodic_closure` 已完成；CG 约束组装在 Jexpresso 侧。
