# AMR 层：森林接口与 2D 实现

状态：参考 `QuadForest`（2D，含自适应用、2:1 balance、周期方案 A、周期感知分区）保留为
串行 oracle；**p4est 后端 2D/3D 已完成**：connectivity、leaves、refine/coarsen/balance、
周期方案 A（跨 rank 闭包）、`forest_mesh`、face-neighbour/ghost 查询、
`lnodes` 并行节点编号。周期面的设计约定见 `periodicity.md`。

## 1. 数据结构

- `Cell{D}`：`(anchor, tree, level)`。`anchor` 是树坐标系 `[0, 2^max_forest_level)^D`
  中单元的下角；每棵树的根是 `(0,0)`、level 0。
- `Connectivity{D}`：粗网格树之间的面 glue（`neighbor` / `neighbor_face` /
  `perm` / `flip`）。周期面在这里就是普通 glue，refine/balance/ghost 天然可见。
  面编号 `f = 2d + s`（d 为法向轴，s=0/-、1/+），数组里 1-based。
- `FaceNeighbor{D}`：`r[perm[d]] = scale[d]*ξ[d] + shift[d]`，把本叶参考坐标映到
  邻居参考坐标；`lo/hi` 是共享片在本叶参考坐标中的范围（非协调面时是半面等）。
  `owner` 与 `gid` 留给 MPI 层。
- `CellRelation`：`(kind, new, old)`，`kind ∈ {:same, :refined, :coarsened}`；
  `:coarsened` 时 `old` 是合并前的多个叶。

## 2. 2D 森林（`QuadForest`）

叶子按 `cell_key = (tree, level, anchor...)` 排序，`index::Dict` 提供 O(1) 查找。

邻面查找不用几何搜索，而用 **face entity registry**：

- 每个叶面属于一个一维实体：
  - 叶面落在树边界上 → 实体是粗网格边（`-edge id`），周期的两条边共享
    同一个代表边 id；`E` 是从代表边规范方向量起的坐标（0..2^30）。
  - 叶面在树内部 → 实体是 `(tree, axis, fixed coordinate)`，`E` 是切向坐标。
- registry 把每个实体映射到覆盖它的叶面列表 `(cell, face, E0, E1)`。
- 两个叶面相邻当且仅当 `E` 区间重叠。由此直接得到：
  - 协调面：两条区间完全重合；
  - 非协调面：一条区间是另一条的一半/两半（2:1 后最多差一级）；
  - 周期面：两侧天然落在同一实体上，无需事后几何配对。

仿射映射由区间推出（`r = h/hn`，切向 `±r`，法向 `-1`），与坐标无关，
所以曲面/嵌入网格（Dp=3 的球壳）同样适用。

## 3. 自适应操作（方案 A）

- `scheme = :symmetric`（默认）/`:ncf`（见 `periodicity.md` §4.3）：`:symmetric`
  下
  `refine!(F, cells; periodic=true)` 标记的叶子 + 周期伙伴（传递闭包）一起加密，
  周期面永远共形；`:ncf` 下周期面允许非协调，按普通 NCF 面处理（2:1 仍由
  `balance!` 保证）。
- `coarsen!(F, cells; periodic=true)`：先把标记提升为完整 family（四个兄弟都标），
  再让周期伙伴连同其 family 一起 coarsen。否则另一侧只剩部分孩子，周期面会
  非协调。
- `balance!`：按 registry 检查同一实体上任意两片，层级差 > 1 就把粗的一侧加密；
  周期实体上还要求两侧层级相等（方案 A 的不变量）。只加密，必然终止。

## 4. 几何与输出

- `cell_coords(F, c)`：粗单元四角双线性插值得到叶角点；若粗网格是球壳
  （所有顶点满足 `|x| = R`），角点再径向投影到 `R`。
- `forest_mesh(F)`：生成线性 Quad4 网格。顶点按坐标合并（悬挂点和周期镜像
  都不会被误并），边界叶面继承粗网格的物理 tag。
- `rebuild_high_order(md, nop)` 可直接用于 `forest_mesh` 的结果；
  `attach_periodicity` 可以在加密后的网格上重新自动配对（周期面共形时成立）。

## 5. 测试

`test/test_forest.jl`：均匀加密、自适应/NCF 映射、2:1 balance、周期 refine/coarsen
对称性、重启、球壳投影、加密后高阶 + 周期 DOF 图。

## 6. 分区 / load balancing

`partition_forest(F, np; periodic_aware=true, weights=nothing)`：叶子按 Morton
连续分块，`weights` 可以是 `nothing`、按 `forest_leaves(F)` 排的向量或
`cell -> weight` 函数（按权重而非叶子数均衡负载）。周期感知模式下先用
union-find（`leaf_components`）把周期伙伴并成组，再整组分配，保证周期弧
不跨 rank（周期 halo 为空）。`Partition.cell_to_rank` 以 `forest_leaves(F)`
为下标。球壳网格用 (lon, lat) 做 Morton 键。`QuadForest` 与 `P4estForest`
（2D/3D，后者针对串行/复制森林）都支持；`P4estForest` 的周期组由周期树面
与 p4est face table 得到。

## 7. p4est 后端（`P4estForest`）

`src/amr/P4estForest.jl` 把 p4est 藏在 `AbstractForest{D}` 后面（P4est.jl 绑定）：

- **connectivity 由粗网格生成**：顶点 + `tree_to_vertex` 来自我们的 MeshData，
  `p4est_connectivity_complete` 从共享顶点推导内部面邻居；边界按 p4est 2.x
  语义写成**自引用** `(tree, face)`。
- **周期缝**在 complete 之后显式补上：partner tree/face 来自我们的
  `coarse_faces`，方向 `o = (face_sign 相同 ? 0 : 1)`，编码
  `tree_to_face = face + 4*o`（2D）。
- leaves = 本 rank 的 p4est quadrants，转成我们的 `Cell{2}`；`forest_leaves`
  与参考 `QuadForest` 在 level 0/1 逐单元一致（测试）。
- `refine!/coarsen!/balance!` 先做周期闭包（用临时 QuadForest 视图，方案 A），
  再调用 p4est 的 C 回调（marks 放在模块级 `Ref{Set}` 中，回调是顶层函数）。
- `forest_mesh` 复用 QuadForest 的几何/tag 代码（p4est 只提供单元集合）。

connectivity 构造（2D/3D 相同思路）：
- 先用 `_quotient_vertices` 把周期镜像顶点并成商顶点，`p4est_connectivity_complete`
  由共享顶点推导内部面邻居和 corner/edge incidence（这是 lnodes 周期共节点所必需的）；
- 然后**所有面的 glue（内部面 + 周期缝）用我们自己的数据覆盖**：2D 来自
  `coarse_faces`，3D 由拓扑共享节点 + D4 角点对应反查 p8est orientation
  （`p8est_connectivity_face_neighbor_corner`）。不能只靠 complete 的面匹配：
  3D 周期盒子中两片共面面片在商顶点下会共享全部 4 个顶点，complete 会误配。

face-neighbour 表（`_face_table`）：
- 读 `p4est_mesh_new` 的 `quad_to_quad`/`quad_to_face`/`quad_to_half` 编码（同尺寸 /
  粗邻居 / 悬挂细邻居 / 边界自引用），用 connectivty 的 corner map 拟合树面切向仿射
  映射，再与叶子的树坐标合成 `FaceNeighbor`（含 `perm/scale/shift/lo/hi`）；
- ghost 邻居也进表：从 ghost 层的 quadrant（`p.piggy3.which_tree`）和
  `mesh.ghost_to_proc` 取树号和 owner rank；
- 周期闭包（refine/coarsen）与 balance 的周期同层检查都在全表上做；多 rank 时
  closure 通过 `MPI.gather`+`bcast` 交换活动集合直到收敛，各 rank 只标自己的 local leaves。

并行节点编号（`src/partition/lnodes.jl`）：
- `lnodes_numbering(F, degree)` 包装 `p4est_lnodes_new`/`p8est_lnodes_new`：
  `element_nodes`（LGL 网格与我们的高阶 conn 顺序一致，x 最快）、owned/nonlocal 节点、
  `global_node_ids`；2D 周期环面对应 1024 个全局节点、3D 27-hex 对应 343 个，
  与串行 `build_high_order` + 周期 DOF 图的划分逐节点一致（单/2 rank 测试）。

3D 部分（同一文件）：
- `p8est_connectivity_new(nv, nt, 0, 0, 0, 0)` + 顶点/`tree_to_vertex`（p8est 角点
  顺序 x+2y+4z）+ 自引用边界，`p8est_connectivity_complete` 推导内部面邻居。
- 周期缝用 `Periodicity3D.periodic_face_pairs` 的 D4 角点映射，调用 p8est 的
  `p8est_connectivity_face_neighbor_corner` 反查出 orientation `o∈0..3`
  （p8est 只允许立方体旋转，不允许镜像），编码 `tree_to_face = nface + 6*o`，
  两侧用同一个 `o`。
- `forest_leaves` / `nleaves` / `refine!` / `coarsen!` / `balance!` / `forest_mesh`
  （三线性插值、按坐标合并顶点、继承面 tag）均已实现；3D 周期方案 A 闭包由
  face-neighbor 查询完成，`periodic=true` 时保持周期面共形。
- 森林 checkpoint：`save_forest(F, filename)` / `load_forest(md, filename;
  per, scheme)`；周期/NCF 配置由 `per`、`scheme` 恢复，`face_kind`/`face_neighbors`
  与保存前一致。

## 8. NCF 工具

- `face_kind(F, c, f) -> :periodic | :interior | :boundary`（两个后端都有）。
- `face_interpolation_weights(basis, nb, f)`（`amr/ncf.jl`）：从邻居面节点值到
  本面节点值的 LGL 插值矩阵（2D 向量、3D 张量积 + 轴置换），对同层/悬挂/
  周期面都适用，次数 ≤ nop 的多项式精确。

## 9. 说明

- Tri3/Tet4 只做线性读取/topology：SEM 高阶是张量积 LGL（Quad4/Hex8），
  没有三角形/四面体基。
- 下一步属于集成层：把 p4est 森林 + `lnodes` 编号 + 周期 DOF 图接进 Jexpresso 的
  网格/CG 层（P4），以及 GPU 化。
