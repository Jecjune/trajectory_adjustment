# 轨迹处理工具

提供两套独立管线：

| 管线 | 入口 | 用途 |
|------|------|------|
| 轨迹偏移调整 | `adjustment/pipeline.py` | 末端位姿平移 → IK 重新求解关节角 |
| 轨迹平滑 | `optimization/pipeline.py` | 加权滑动平均 + 二分搜索最优窗口 |

---

## 环境准备

Python 3.10+，依赖 `numpy` 与 `hex_dynamic`。

```bash
cd trajectory_adjustment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

# 一、轨迹偏移调整（adjustment/）

对机械臂录制的轨迹 JSON 进行**末端位姿平移**，并通过逆运动学重新求解关节角。

```
原始关节角 → FK → 末端位置 + 偏移量 → IK → 新关节角
```

输出 JSON 保留输入中的全部字段，仅更新被处理帧的 `positions_rad`（及可选的 `joint_feedback`）。

## 快速开始

1. 编辑 `adjustment/config.py`，设置输入文件、输出路径和偏移量。
2. 运行：

```bash
.venv/bin/python adjustment/pipeline.py
```

## 配置说明（`adjustment/config.py`）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `MODEL_PATH` | 机械臂 URDF 模型路径 | `xpkg_urdf_archer_y6.urdf` |
| `INPUT_JSON` | 输入轨迹 JSON | `trajectory/<JSON_NAME>` |
| `OUTPUT_JSON` | 输出轨迹 JSON | `trajectory_adj/<JSON_NAME>` |
| `ISSUES_OUTPUT` | 近似 IK 问题明细 CSV | `output.csv` |
| `STRIDE` | 采样步长，每隔 N 帧处理一帧 | `1` |
| `TRANSLATION_DX/DY/DZ` | 末端位置偏移（米），基坐标系 | `-0.1, 0, 0` |
| `END_EFFECTOR_NAME` | 末端坐标系名称 | `link_6` |
| `END_POSE` | 工具偏移 `[x,y,z,qw,qx,qy,qz]` | `[0, 0, 0.15, 0.707, 0, -0.707, 0]` |
| `IK_EPS` | 解析 IK 数值稳定性阈值 | `1e-3` |
| `NUM_WORKERS` | 并行进程数，`0` = 自动 | `0` |
| `ROUNDTRIP_POS_TOL_M` | 往返验证允许最大末端位置误差 (m) | `0.01` |
| `SYNC_JOINT_FEEDBACK` | 是否同步更新 `joint_feedback` | `True` |
| `ALLOW_IK_APPROXIMATE` | IK 失败时是否仍写近似解 | `True` |
| `HOLD_LAST_GOOD_ON_IK_FAILURE` | IK 失败时延续上一帧成功解 | `True` |

IK 使用 `hex_dynamic.DynUtil.inverseKinematicsAnalyticArcherY6` 几何解析解。

### `SYNC_JOINT_FEEDBACK`

| 值 | 行为 |
|----|------|
| `True` | 同步 `joint_feedback[].position_rad`，并校验一致性 |
| `False` | 不修改 `joint_feedback`，不做检查 |

### `ALLOW_IK_APPROXIMATE`

| 值 | 行为 |
|----|------|
| `False` | 任一帧 IK 未收敛则不写输出文件 |
| `True` | IK 未收敛时仍写入近似关节角；终端汇总近似帧数量 |

### `HOLD_LAST_GOOD_ON_IK_FAILURE`

| 值 | 行为 |
|----|------|
| `False` | IK 失败帧写入近似解 |
| `True` | IK 失败帧改写为上一帧成功关节角 |

### 验证项

| 检查项 | 失败时阻止写文件 |
|--------|:---:|
| 关节角在 [-π, π] 内 | 是 |
| JSON 结构完整 | 是 |
| IK 求解失败 | 取决于 `ALLOW_IK_APPROXIMATE` |
| 末端往返位置误差超阈值 | 是 |
| `joint_feedback` 一致性 | 是（仅 `SYNC_JOINT_FEEDBACK=True`） |
| URDF 关节限位超限 | 否（仅警告） |

---

# 二、轨迹平滑（optimization/）

对**关节空间**轨迹做加权滑动平均平滑，通过二分搜索自动选择满足跟踪误差约束的最大滤波窗口，在平滑与跟踪保真度之间取得最优平衡。

```
原始关节角 → 加权滑动平均 → 差分计算速度/加速度 → 验证
```

## 快速开始

1. 编辑 `optimization/config.py`，设置输入/输出路径和参数。
2. 运行：

```bash
.venv/bin/python optimization/pipeline.py
```

## 配置说明（`optimization/config.py`）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `JSON_NAME` | 输入/输出 JSON 文件名 | — |
| `MODEL_PATH` | URDF 模型路径（读取关节限位） | `xpkg_urdf_archer_y6.urdf` |
| `STRIDE` | 帧采样步长，`1` = 全部帧 | `1` |
| `SAMPLE_INTERVAL_S` | 采样间隔 (s)，`None` 从输入 JSON 读取 | `None` |
| `FILTER_WINDOW_MIN` | 滤波窗口搜索范围下限（帧） | `5` |
| `FILTER_WINDOW_MAX` | 滤波窗口搜索范围上限（帧） | `51` |
| `MAX_TRACKING_ERR_RAD` | 最大允许跟踪误差 (rad) | `0.15` |
| `V_MAX_RAD_S` | 关节速度限制 (rad/s) | `6.0` |
| `A_MAX_RAD_S2` | 关节加速度限制 (rad/s²) | `30.0` |
| `MAX_VEL_VIOLATION_RAD_S` | 速度超限容忍 (rad/s) | `1.0` |
| `MAX_ACCEL_VIOLATION_RAD_S2` | 加速度超限容忍 (rad/s²) | `5.0` |
| `UPDATE_VELOCITIES` | 是否更新输出中的 `velocities_rad_s` | `True` |
| `SYNC_JOINT_FEEDBACK` | 是否同步更新 `joint_feedback` | `True` |

## 关键参数调节

### 滤波窗口选择

二分搜索在 `[FILTER_WINDOW_MIN, FILTER_WINDOW_MAX]` 范围内自动选取**最大窗口**，使其满足 `MAX_TRACKING_ERR_RAD` 约束。窗口越大平滑越强，但偏离原始轨迹越远。

- 增大 `FILTER_WINDOW_MAX`：允许更强的平滑效果
- 减小 `MAX_TRACKING_ERR_RAD`：要求更紧密跟踪原始轨迹
- 增大 `STRIDE`：降低采样密度，加快处理速度

### 跟踪误差超限时的排查

当二分搜索无法在搜索范围内找到满足约束的窗口（所有窗口均超限）时：

1. 放宽 `MAX_TRACKING_ERR_RAD`（如 0.15 → 0.25）
2. 减小 `FILTER_WINDOW_MAX`（如 51 → 25）
3. 或检查原始轨迹是否存在异常跳变

## 验证项

| 检查项 | 失败时阻止写文件 |
|--------|:---:|
| 关节角在 [-π, π] 内 | 是 |
| JSON 结构完整 | 是 |
| `joint_feedback` 一致性 | 是（仅 `SYNC_JOINT_FEEDBACK=True`） |
| 跟踪误差超 `MAX_TRACKING_ERR_RAD` | **是** |
| 速度/加速度超限 | 否（仅警告） |
| URDF 关节限位超限 | 否（仅警告） |

---

# 三、分析工具（analysis/）

`plot_trajectory.py` 提供轨迹关节角曲线可视化，支持单轨迹绘制、双轨迹对比（如原始 vs 平滑后）、单关节/全关节显示、时间窗口缩放。

```bash
# 单轨迹全图
.venv/bin/python analysis/plot_trajectory.py -i trajectory/xxx.json -o full.png

# 对比原始 vs 平滑后
.venv/bin/python analysis/plot_trajectory.py \
    -i trajectory/xxx.json --compare-opt trajectory_adj/xxx.json -o compare.png

# 单关节放大
.venv/bin/python analysis/plot_trajectory.py \
    -i trajectory/xxx.json -j 5 --xlim 100 105 -o zoom.png
```

---

# 四、输入 / 输出格式

输入文件为机械臂录制轨迹：

```json
{
  "joint_count": 6,
  "sample_count": 12802,
  "samples": [
    {
      "frame_index": 0,
      "positions_rad": [0.03, -1.59, 3.13, -1.40, 0.01, 0.02],
      "velocities_rad_s": [...],
      "efforts_nm": [...],
      "joint_feedback": [...]
    }
  ]
}
```

输出在输入基础上更新每帧的 `positions_rad`（及可选的 `joint_feedback`），**不修改** `velocities_rad_s`、`efforts_nm` 等其他字段。

---

# 五、项目结构

```
trajectory_adjustment/
├── adjustment/             # 轨迹偏移调整管线
│   ├── config.py
│   └── pipeline.py
├── optimization/           # 轨迹平滑管线
│   ├── config.py
│   ├── pipeline.py         # 加权滑动平均 + 二分搜索
│   ├── moving_average.py   # 滑动平均滤波器
│   ├── metrics.py          # 平滑效果指标
│   └── ct_spline.py        # CT-Spline 优化器（供 analysis/ 使用）
├── analysis/               # 轨迹可视化工具
│   ├── plot_trajectory.py
│   ├── compare_strides.py    # （不提交，临时对比脚本）
│   └── verify_jerk_theory.py # （不提交，jerk 理论验证）
├── common/                 # 共享模块
│   ├── kinematics.py       # FK / IK
│   └── math_utils.py       # 四元数、SE(3)、角度归一化
├── rawdata/                # 原始录制轨迹（不提交）
├── trajectory/             # 待优化/调整的输入轨迹
├── trajectory_adj/         # 调整/优化后的输出轨迹
├── xpkg_urdf_archer_y6.urdf
├── requirements.txt
└── .venv/
```

---

## 常见问题

**Q: IK 使用什么求解方法？**
A: Archer Y6 专用几何解析 IK（`inverseKinematicsAnalyticArcherY6`），每帧 O(1) 求解。

**Q: 偏移是在哪个坐标系下施加的？**
A: 偏移加在 FK 得到的末端位置向量（基坐标系）上，姿态不变。

**Q: 为什么有 URDF 限位警告但仍能输出？**
A: 原始录制数据本身可能已略超限位；强制裁剪会降低末端精度，因此仅报告警告。

**Q: 并行处理不可用怎么办？**
A: 脚本自动回退到单进程顺序处理。

**Q: 如何只处理部分帧？**
A: 调大 `STRIDE`，如 `STRIDE = 10` 表示每 10 帧处理 1 帧。

