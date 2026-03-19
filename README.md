# Mesh Primitive Approximation

这个项目的目标是把输入 mesh 近似成少量、可解释、可导出的几何 primitive，并默认输出对比可视化 OBJ。  
当前实现支持传统 primitive，也支持表达能力更强的 `superquadric`，并且支持两种候选生成方式与一种可选的预分割方式。

项目当前只有一个主脚本 [mesh_primitive_approx.py](/home/xiakuanhao/task/mesh_primitive_approx.py)，但内部已经按“几何表示 / 采样 / 候选生成 / 全局选择 / 导出”拆成了清晰的函数层次。这个 README 既说明如何使用，也说明整个算法思路和代码框架。

## 设计目标

- 用少量 primitive 近似原始 mesh，而不是逐三角形复制原始表面。
- 优先输出可以解释的结构化结果，而不仅仅是一份可视化。
- 输入文件不会被修改。
- 所有结果统一写入 `output/` 目录或你指定的输出目录。
- 尽量允许在依赖不完整或 mesh 质量一般的环境里继续工作，例如：
  `trimesh` 体积查询不可用时，退回体素占据查询；
  `networkx` 缺失时，退回更轻量的 mesh 清理路径。

## 核心思路

这个程序不是直接做“最优解析解拟合”，而是采用一个更稳妥的工程流程：

1. 先把 mesh 变成一个“可查询占据关系”的对象。
2. 在包围盒里随机采样点评估体积误差，在物体内部采样点拟合 candidate，在表面采样点支持 RANSAC 风格检测。
3. 从若干局部点集出发，为每种 primitive 生成一批候选参数。
4. 用全局体积对称差作为统一目标函数，贪心地从候选中选出最能降低误差的 primitive。
5. 把选中的 primitive、检测阶段结果、分割结果和可视化场景一起导出。

这个思路的优点是：

- 各种 primitive 可以共享同一套评估标准。
- 支持把 `cluster`、`ransac`、`coacd` 组合成不同工作流。
- 不依赖特定 mesh 拓扑质量，面对开口 mesh、薄片 mesh 时也有退路。

## 支持的 primitive

- `sphere`
- `box`
- `cylinder`
- `capsule`
- `pyramid`
- `superquadric`

其中 `superquadric` 是当前最值得开的 primitive。  
它通过尺寸参数和两个形状指数控制几何外形，能覆盖球状、椭球状、偏盒状、偏柱状等连续过渡形态，比单独用 `box` 或 `sphere` 更灵活。

## 算法总流程

完整运行流程在 [mesh_primitive_approx.py](/home/xiakuanhao/task/mesh_primitive_approx.py) 的 `main -> approximate_mesh -> export_results` 这条路径上。

### 1. 读取与清理 mesh

入口函数：

- `load_mesh`

主要工作：

- 用 `trimesh.load(..., force="mesh")` 读取输入。
- 如果读到的是 `Scene`，把其中所有 `Trimesh` 合并。
- 删除未引用顶点、退化面，并尝试 `mesh.process(validate=True)`。
- 如果环境里缺 `networkx`，退回轻量清理路径，而不是直接失败。

### 2. 构建占据查询

相关代码：

- `OccupancyOracle`

主要思路：

- 如果 mesh 是 watertight 且体积有效，直接使用 `mesh.contains(points)` 做点是否在物体内部的查询。
- 如果 mesh 非 watertight 或体积不可靠，就把 mesh 体素化，再用 voxel occupancy 来判断内部点。

这样做的原因是：  
后面的全局误差评估依赖“点在不在目标体积内”，这个判断必须稳定，不能完全依赖输入 mesh 是否完美闭合。

### 3. 采样三类点

相关代码：

- `sample_occupancy`
- `sample_inside_points`
- `sample_surface_points`

这三类点各自用途不同：

- `eval_points`
  在 padded bounding box 内均匀采样，用来估计全局体积对称差。
- `fit_points`
  从目标物体内部采样，用来产生候选 primitive。
- `surface_points`
  从原始表面采样，用于 `ransac` 模式下的局部候选生成和表面支持判断。

当前误差评估的核心不是 Chamfer Distance，而是体积对称差：

```text
symmetric_difference_ratio = mean(xor(target_inside, approx_inside))
symmetric_difference_volume = symmetric_difference_ratio * bbox_volume
relative_volume_error = symmetric_difference_volume / target_volume_estimate
```

对应实现见：

- `symmetric_difference_cost`
- `occupancy_metrics`

### 4. 可选的 CoACD 预分割

相关代码：

- `segment_mesh_coacd`
- `segment_fit_point_masks`

如果启用 `--segmenter coacd`，程序会先调用 CoACD 把输入 mesh 分解为若干近似凸段，然后把每个 segment 映射回 `fit_points` 上的布尔 mask。  
后续 `cluster` 模式可以优先在这些 segment 内生成候选，而不是一开始就在整个残差点集上盲搜。

这一步的作用不是直接产生最终 primitive，而是给后续拟合提供更有结构的局部点集。

`--coacd-threshold` 的含义是“允许每段保留多少凹性”：

- 越小，分得越细，segment 越多，更接近凸分解。
- 越大，分得越粗，segment 越少，保留更多凹陷。

代码中已经对这个参数做了前置检查，要求它位于 `[0.01, 1.0]`。

### 5. 候选生成

相关代码：

- `fit_sphere_candidates`
- `fit_box_candidates`
- `fit_axial_candidates`
- `fit_superquadric_candidates`
- `fit_candidates`
- `cluster_residual_points`
- `build_ransac_subsets`
- `ransac_candidate_specs`

这里的策略不是“每轮只拟合一个候选”，而是：

1. 先根据当前 detector 生成多个局部点集。
2. 对每个点集、每种 primitive 生成多组参数候选。
3. 把这些候选全部丢进统一的全局体积误差评估里比较。

#### `cluster` 模式

流程：

- 先取当前尚未被已有 primitive 覆盖的 `fit_points`。
- 如果启用了 `coacd`，优先加入各个 segment 对应的点集。
- 再用 `kmeans2` 对残差体内点做若干聚类，得到多个局部子集。
- 对每个子集调用 `fit_candidates(..., sample_mode="volume")`。

适合：

- 结构较块状、体积主导的问题。
- 希望直接围绕体内分布做拟合的问题。

#### `ransac` 模式

流程：

- 从还没被当前解解释掉的表面点里取残差。
- 用 `NearestNeighbors` 生成局部 patch，再混合一些全局随机子集。
- 对每个子集调用 `fit_candidates(..., sample_mode="surface")`。
- 先看候选在表面上的支持度，再看它是否真的能降低全局体积误差。

适合：

- 表面结构更明显的问题。
- 希望候选更像 Efficient-RANSAC 风格局部检测的问题。

### 6. 贪心选择 primitive

核心函数：

- `approximate_mesh`

主循环做的事情是：

1. 根据当前残差点集生成一批候选。
2. 对每个候选，计算把它并入当前解后的全局体积对称差。
3. 选出最能降低全局误差的候选。
4. 如果改善不足，就停止。
5. 重复直到达到 `--max-primitives` 或已经没有有价值的改进。

这是一个典型的贪心加法模型，而不是回溯搜索。  
实现简单、速度可控，而且便于把不同 primitive 放在同一轮里竞争。

为了避免薄片或开口 mesh 在第一步完全选不出 primitive，代码还提供了：

- `--first-step-tolerance`

它允许第一步接受一个“相比空解略差但能作为种子”的 primitive，后续再通过更多 primitive 把整体误差降下来。

### 7. 导出结果

相关代码：

- `export_results`
- `build_visualization_scene`
- `build_detector_scene`
- `build_segmentation_scene`
- `export_segment_meshes`
- `format_summary`

程序会把三类结果导出出来：

- 结构化 JSON
- 合并后的 primitive mesh
- 对比可视化 OBJ

如果用了 `ransac` 或 `coacd`，还会额外导出 detector / segmentation 的中间结果，方便调参和排错。

## 代码框架

虽然当前只有一个主文件，但逻辑可以按以下模块理解。

### 1. 数据结构层

相关定义：

- `PrimitiveSpec`
- `OccupancyOracle`

`PrimitiveSpec` 是项目的核心数据结构。它统一描述一个 primitive：

- `kind`
- `center`
- `rotation`
- `params`

它同时封装了多个和 primitive 相关的能力：

- `contains`
  判断点是否在 primitive 内部。
- `surface_distance`
  计算表面距离，用于 `ransac` 支持度判断。
- `volume`
  计算体积。
- `to_mesh`
  生成可导出的三角网格。
- `to_json_dict`
  生成可序列化的输出格式。

这样做的好处是：  
候选生成、误差评估、可视化导出都围绕同一套抽象工作，不需要为每种 primitive 到处写特殊分支。

### 2. 几何构造层

相关函数：

- `make_pyramid_mesh`
- `make_superquadric_mesh`
- `signed_power`
- `normalize`
- `rotation_from_basis`
- `pca_frames`
- `robust_extent`

这一层负责两类事情：

- 根据参数构造 mesh 几何
- 从点云中估计几何的朝向、尺寸和稳健尺度

这里最常用的先验是 PCA：

- `box` 用主轴方向作为包围盒朝向
- `cylinder` / `capsule` / `pyramid` 用一套轴向坐标系估计高度和半径
- `superquadric` 也以 PCA 坐标系为初始方向

### 3. 分割与采样层

相关函数：

- `segment_mesh_coacd`
- `segment_fit_point_masks`
- `sample_occupancy`
- `sample_inside_points`
- `sample_surface_points`

这一层负责准备后续拟合所需的数据。  
从维护角度看，它是“把输入 mesh 变成后续优化可消费的离散样本”的桥梁。

### 4. 候选生成层

相关函数：

- `fit_sphere_candidates`
- `fit_box_candidates`
- `fit_axial_candidates`
- `fit_superquadric_candidates`
- `fit_candidates`
- `cluster_residual_points`
- `build_ransac_subsets`
- `ransac_candidate_specs`

这一层只做一件事：  
给定一个点集，生成一批“可能合适”的 primitive 候选，但不负责决定最终选谁。

候选生成采取的是“多尺度、多参数、略带冗余”的策略，而不是一次性求闭式最优解。  
这样会产生更多候选，但能显著提高贪心选择阶段找到好解的概率。

### 5. 优化与评估层

相关函数：

- `approximate_mesh`
- `symmetric_difference_cost`
- `occupancy_metrics`

这一层决定最终结果：

- 当前已有 primitive 覆盖了多少体积
- 新候选能否真正降低对称差
- 是否已经该停止
- 最终 IoU / precision / recall / relative volume error 是多少

### 6. 导出与 CLI 层

相关函数：

- `resolve_output_paths`
- `default_output_dir`
- `export_results`
- `build_visualization_scene`
- `build_detector_scene`
- `build_segmentation_scene`
- `format_summary`
- `parse_args`
- `validate_args`
- `main`

这一层负责：

- 参数解析
- 参数合法性检查
- 输出路径组织
- JSON / OBJ 导出
- 命令行摘要打印

## 当前文件结构

```text
.
├── mesh_primitive_approx.py
├── README.md
├── tests/
│   └── test_mesh_primitive_approx.py
├── input_obj/
└── output/
```

说明：

- [mesh_primitive_approx.py](/home/xiakuanhao/task/mesh_primitive_approx.py)
  主实现文件，包含算法、CLI 和导出逻辑。
- [tests/test_mesh_primitive_approx.py](/home/xiakuanhao/task/tests/test_mesh_primitive_approx.py)
  回归测试，覆盖几何判定、拟合结果、可视化导出、分割导出和参数校验。

## 安装

基础依赖：

```bash
python -m pip install numpy scipy trimesh scikit-learn pytest
```

如果要启用凸分解：

```bash
python -m pip install coacd
```

如果 `trimesh` 在运行 `mesh.contains` 时提示缺少 `rtree`，还需要：

```bash
python -m pip install rtree
```

## 输出规则

默认情况下，程序会为每个输入文件自动创建一个输出目录：

```bash
output/<输入文件名去后缀>/
```

例如输入：

```bash
input_obj/Bottle.obj
```

默认输出目录就是：

```bash
output/Bottle/
```

这个目录中会放生成文件。  
不会往 `input_obj/` 目录里写任何结果文件，也不会改动原始输入。

## 默认生成文件

程序默认会生成这些文件：

- `result.json`
- `approx.obj`
- `visualize.obj`

如果启用了 `--detector ransac`，还会额外生成：

- `detector.obj`

如果启用了 `--segmenter coacd`，还会额外生成：

- `segmentation.obj`
- `segments/segment_001.obj`
- `segments/segment_002.obj`
- ...

各文件含义：

- `approx.obj`
  最终保留下来的 primitive 合并结果。
- `visualize.obj`
  最终结果的可视化对比；默认左边是原始 mesh，右边是近似结果。
- `detector.obj`
  `ransac` 检测阶段的候选结果，不一定等于最终保留的 primitive。
- `segmentation.obj`
  `coacd` 分割结果可视化。
- `segments/`
  每个分割块单独导出的 OBJ。
- `result.json`
  结构化结果，包含 primitive 参数、误差指标、history、detector / segmenter 信息等。

## 最简单的运行

```bash
python mesh_primitive_approx.py input.obj
```

运行后会自动生成：

```bash
output/<input_stem>/result.json
output/<input_stem>/approx.obj
output/<input_stem>/visualize.obj
```

## 推荐运行方式

### 1. 只用 superquadric 拟合

```bash
python mesh_primitive_approx.py input.obj \
  --primitive superquadric \
  --max-primitives 4
```

### 2. superquadric 和其他 primitive 一起搜索

```bash
python mesh_primitive_approx.py input.obj \
  --primitive superquadric box sphere cylinder capsule \
  --max-primitives 4
```

### 3. Efficient-RANSAC 风格检测

```bash
python mesh_primitive_approx.py input.obj \
  --detector ransac \
  --primitive superquadric box sphere cylinder capsule \
  --max-primitives 4
```

### 4. 先做凸分解，再拟合

```bash
python mesh_primitive_approx.py input.obj \
  --segmenter coacd \
  --detector cluster \
  --primitive superquadric box sphere cylinder capsule \
  --max-primitives 6
```

### 5. 强制要求体积差不超过 10%

```bash
python mesh_primitive_approx.py input.obj \
  --primitive superquadric box sphere cylinder capsule \
  --max-primitives 4 \
  --max-relative-volume-error 0.10
```

这里的约束是：

```text
relative_volume_error = symmetric_difference_volume / target_volume_estimate
```

如果最终误差超过阈值，程序会先打印摘要，再以非零状态退出。

## 关键参数说明

### 基本控制

- `--primitive`
  指定允许使用的 primitive 类型集合。

- `--max-primitives`
  最多保留多少个 primitive。

- `--detector`
  候选生成后端，当前支持 `cluster` 与 `ransac`。

- `--segmenter`
  是否启用预分割，当前支持 `none` 与 `coacd`。

### 采样与误差

- `--samples`
  全局体积误差评估使用的 Monte Carlo 采样数。越大越稳，越慢。

- `--inside-samples`
  从物体内部采样的点数，用于候选拟合。

- `--surface-samples`
  从表面采样的点数，主要供 `ransac` 使用。

- `--padding`
  对包围盒额外扩展的比例，避免评估边界过紧。

- `--voxel-resolution`
  非 watertight fallback 时的体素分辨率。

- `--min-improvement`
  如果本轮加入 primitive 后误差下降不足这个值，就停止。

- `--first-step-tolerance`
  允许第一步接受一个略差于空解但能作为种子的 primitive，适合薄片或开口 mesh。

- `--max-relative-volume-error`
  最终硬约束；超过阈值则返回非零退出码。

### RANSAC 参数

- `--ransac-local-iterations`
  局部 patch 提案次数。

- `--ransac-global-iterations`
  全局随机提案次数。

- `--ransac-patch-size`
  每个 patch 使用的表面点数。

- `--ransac-distance-threshold`
  表面支持判定阈值，相对于最大 bbox extent 的比例。

### CoACD 参数

- `--coacd-threshold`
  CoACD 的 concavity threshold，范围要求是 `[0.01, 1.0]`。越小分得越细。

- `--coacd-max-convex-hull`
  允许的最大分块数上限。

- `--coacd-resolution`
  CoACD 采样分辨率。

- `--coacd-preprocess-resolution`
  CoACD 预处理分辨率。

- `--coacd-mcts-nodes`
  CoACD MCTS 节点数。

- `--coacd-mcts-iterations`
  CoACD MCTS 迭代次数。

- `--coacd-mcts-max-depth`
  CoACD MCTS 最大深度。

### 输出参数

- `--output-dir`
  输出目录，默认是 `output/<input_stem>/`。

- `--export-json`
  只改 JSON 文件名，结果仍然写在输出目录中。

- `--export-mesh`
  只改最终近似 mesh 文件名。

- `--export-visualization-obj`
  只改最终可视化 OBJ 文件名。

- `--export-detector-visualization-obj`
  只改 detector 可视化 OBJ 文件名。

- `--export-segmentation-obj`
  只改 segmentation 可视化 OBJ 文件名。

- `--export-segments-dir`
  只改 segment 导出目录名。

## 如何扩展

如果后面要扩展这个项目，建议沿着现有框架走，而不是把逻辑继续堆到 `approximate_mesh` 里。

### 新增 primitive

通常需要改这些位置：

1. 在 `PrimitiveSpec.contains` 中加 inside-test。
2. 在 `PrimitiveSpec.surface_distance` 中加表面距离。
3. 在 `PrimitiveSpec.volume` 中加体积计算。
4. 在 `PrimitiveSpec.to_mesh` 中加网格导出。
5. 新写一个 `fit_xxx_candidates`。
6. 在 `fit_candidates` 和 CLI `choices` 里注册它。

### 新增 detector

通常需要改这些位置：

1. 新建 detector 的候选生成函数。
2. 在 `approximate_mesh` 主循环中增加 detector 分支。
3. 如果需要中间结果导出，再补对应 scene builder 或导出逻辑。

### 新增 segmenter

通常需要改这些位置：

1. 新增 `segment_mesh_xxx`。
2. 让它输出 `List[trimesh.Trimesh]`。
3. 在 `approximate_mesh` 中生成 `segmentation_masks`。
4. 在 `parse_args`、`validate_args`、`export_results` 中接入。

## 示例

### `Bottle.obj`

```bash
python mesh_primitive_approx.py input_obj/Bottle.obj \
  --segmenter coacd \
  --detector cluster \
  --primitive superquadric box sphere cylinder capsule \
  --max-primitives 4
```

这条命令会把所有生成文件写到：

```bash
output/Bottle/
```

不会修改：

```bash
input_obj/Bottle.obj
input_obj/Bottle_cvx.obj
```

### `SnowFlake.obj`

对于薄、分叉多、结构复杂的模型，通常更适合：

```bash
python mesh_primitive_approx.py input_obj/SnowFlake.obj \
  --segmenter coacd \
  --detector cluster \
  --primitive superquadric box sphere cylinder capsule \
  --max-primitives 32 \
  --samples 80000 \
  --inside-samples 40000 \
  --surface-samples 30000 \
  --coacd-threshold 0.01 \
  --coacd-max-convex-hull 128 \
  --coacd-resolution 4000 \
  --first-step-tolerance 0.02
```

## 测试

运行：

```bash
pytest -q
```

当前测试主要覆盖：

- primitive 几何 inside-test
- box / capsule / superquadric 拟合回归
- detector 可视化 OBJ 导出
- segmentation 可视化 OBJ 导出
- 输出目录路径解析
- CoACD 参数校验

## 当前实现的边界

- 选择策略是贪心的，不保证全局最优。
- 候选生成依赖点采样和 PCA，面对高度对称或极端退化情况可能不稳定。
- `ransac` 当前更接近“Efficient-RANSAC 风格提案”，不是论文级完整实现。
- `superquadric` 目前使用离散候选而非连续数值优化。
- 大采样数和大 `coacd` 分辨率会显著增加运行时间。

如果后面要继续提升质量，优先方向通常是：

- 更强的候选去重与排序
- 局部连续优化 primitive 参数
- 多步回溯或替换式搜索
- 更稳定的薄片 / 开口 mesh 处理
