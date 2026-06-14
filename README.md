# 轨迹偏移调整工具

对机械臂录制的轨迹 JSON（如 `cam1.json`）进行**末端位姿平移**，并通过逆运动学重新求解关节角，输出新的轨迹文件。

处理流程：

```
原始关节角 → 正运动学(FK) → 末端位置 + 偏移量 → 逆运动学(IK) → 新关节角
```

输出 JSON 会保留输入文件中的全部字段，仅更新被处理帧的 `positions_rad`（以及可选的 `joint_feedback`）。

---

## 环境准备

本项目使用 Python 3.10+，依赖 `numpy` 与 `hex_dynamic`。

```bash
cd trajectory_adjustment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 快速开始

1. 编辑 `config.py`，设置输入文件、输出路径和偏移量。
2. 运行脚本：

```bash
.venv/bin/python adjust_trajectory.py
```

成功时终端会打印 `Wrote adjusted_trajectory.json`，并在当前目录生成输出文件。

---

## 配置说明（`config.py`）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `MODEL_PATH` | 机械臂 URDF 模型路径 | `xpkg_urdf_archer_y6.urdf` |
| `INPUT_JSON` | 输入轨迹 JSON | `cam1.json` |
| `OUTPUT_JSON` | 输出轨迹 JSON | `adjusted_trajectory.json` |
| `ISSUES_OUTPUT` | 近似 IK 问题点明细 CSV（每次运行覆盖重写） | `output.csv` |
| `STRIDE` | 采样步长，每隔 N 帧处理一帧 | `1`（处理全部帧） |
| `TRANSLATION_DX/DY/DZ` | 末端位置偏移（米），加在基坐标系 XYZ 上 | `-0.1, 0, 0` |
| `END_EFFECTOR_NAME` | 末端坐标系名称（与 FK/IK 一致） | `joint_6` |
| `END_POSE` | 工具偏移 `[x,y,z,qw,qx,qy,qz]`，`None` 时末端为 `joint_6`（`oMi[6]`）；有值时 FK/IK 均在最后一关节上叠加该变换 | `None` |
| `IK_EPS` | 解析 IK 数值稳定性阈值 | `1e-3` |
| `NUM_WORKERS` | 并行进程数，`0` 表示自动检测 CPU 核心数 | `0` |
| `ROUNDTRIP_POS_TOL_M` | 往返验证允许的最大末端位置误差（米） | `0.01`（10 mm） |
| `SYNC_JOINT_FEEDBACK` | 是否同步更新 `joint_feedback` | `True` |
| `ALLOW_IK_APPROXIMATE` | IK 失败时是否仍写入近似解 | `True` |
| `HOLD_LAST_GOOD_ON_IK_FAILURE` | IK 失败时是否沿用上一帧成功关节角 | `False` |

IK 使用 `hex_dynamic.DynUtil.inverseKinematicsAnalyticArcherY6` 几何解析解。目标不可达或关节超限时可能返回 `success=False`，此时仍会给出 clamp 后的关节角；是否写入输出由 `ALLOW_IK_APPROXIMATE` 控制。

### 偏移量示例

```python
# 末端沿基坐标系 X 轴负方向平移 5 cm
TRANSLATION_DX = -0.05
TRANSLATION_DY = 0.0
TRANSLATION_DZ = 0.0
```

偏移加在**末端位置**上，**姿态（四元数）保持不变**。

### 处理不同输入文件

```python
INPUT_JSON = "cam3.json"
OUTPUT_JSON = "cam3_adjusted.json"
```

### `SYNC_JOINT_FEEDBACK` 选项

| 值 | 行为 |
|----|------|
| `True` | 同步更新 `joint_feedback[].position_rad`，并校验其与 `positions_rad` 一致；不一致则失败 |
| `False` | 不修改 `joint_feedback`，也不做一致性检查 |

若下游只读取 `positions_rad`，可设为 `False`。

### `ALLOW_IK_APPROXIMATE` 选项

| 值 | 行为 |
|----|------|
| `False` | 任一帧 IK 未收敛则不写输出文件 |
| `True` | IK 未收敛时仍写入该帧的近似关节角；终端汇总近似帧数量及最大末端误差 |

开启后终端示例：

```
IK failures: 19/12802
Max position error: 4.8 mm
Frames exceeding 10 mm: 0/12783
IK approximate frames: 19/12802, max error 995.0 mm
```

近似帧不参与往返位置误差阈值检查；已收敛帧仍须满足 `ROUNDTRIP_POS_TOL_M`。近似帧统计仅打印在终端，不写入输出 JSON。

### `HOLD_LAST_GOOD_ON_IK_FAILURE` 选项

| 值 | 行为 |
|----|------|
| `False` | IK 失败帧写入近似解（或受 `ALLOW_IK_APPROXIMATE` 约束） |
| `True` | IK 失败帧改为写入**上一帧 IK 成功**的关节角，直到下一帧 IK 成功；若开头连续失败且尚无成功帧，仍保留近似解 |

启用后终端摘要会额外显示「沿用上一成功解」计数；`output.csv` 中对应行 `held_last_good=1`。沿用帧不参与往返位置误差阈值检查。

---

## 输入 / 输出格式

输入文件为机械臂录制轨迹，结构大致如下：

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

输出在输入基础上：

- 更新每帧的 `positions_rad`（及可选的 `joint_feedback`）
- 新增顶层字段 `stride`、`translation_offset`
- **不修改** `velocities_rad_s`、`efforts_nm` 等其他字段

当 `STRIDE > 1` 时，只有被采样的帧会更新 `positions_rad`，其余帧保持原值。

---

## 运行结果与验证

脚本处理完成后会自动验证，终端输出示例：

```
Done – 12802 frames in 1.2 s (10843.3 frames/s)
IK failures: 0/12802
Max position error: 4.8 mm
Frames exceeding 10 mm: 0/12802
URDF joint-limit violations: 1292/12802
Wrote adjusted_trajectory.json
```

### 验证项

| 检查项 | 失败时是否阻止写文件 |
|--------|---------------------|
| 关节角在 \([-π, π]\) 内 | 是 |
| JSON 结构完整 | 是 |
| IK 求解失败 | 是（`ALLOW_IK_APPROXIMATE=False`）/ 否（`True`，写入近似解） |
| 末端往返位置误差超阈值 | 是 |
| `joint_feedback` 与 `positions_rad` 一致（仅 `SYNC_JOINT_FEEDBACK=True`） | 是 |
| URDF 关节限位超限 | 否（仅警告） |

### 失败时的行为

若 IK 失败或关键验证未通过：

- **不会写入** `OUTPUT_JSON`（不会覆盖已有文件）
- 进程退出码为 `1`
- 终端打印 `ERROR: ...` 说明原因

---

## 项目文件

```
trajectory_adjustment/
├── adjust_trajectory.py   # 主脚本
├── config.py              # 配置文件
├── requirements.txt       # Python 依赖
├── kinematics.py          # 正 / 逆运动学封装
├── math_utils.py          # 数学工具（四元数、SE(3) 等）
├── xpkg_urdf_archer_y6.urdf
├── cam1.json / cam2.json / cam3.json   # 示例输入
└── .venv/                 # Python 虚拟环境
```

---

## 常见问题

**Q: IK 使用什么求解方法？**

A: Archer Y6 专用几何解析 IK（`inverseKinematicsAnalyticArcherY6`），每帧 O(1) 求解，不再使用数值迭代。

**Q: 偏移是在哪个坐标系下施加的？**

A: 偏移直接加在 FK 得到的末端**位置向量**（基坐标系）上，姿态不变。

**Q: 为什么有 URDF 限位警告但仍能成功输出？**

A: 原始录制数据本身可能已略超限位；强制裁剪会显著降低末端精度，因此目前仅报告警告，不阻断输出。

**Q: 并行处理不可用怎么办？**

A: 部分环境（如沙箱）无法使用 `ProcessPoolExecutor`，脚本会自动回退到单进程顺序处理，结果一致。

**Q: 如何只处理部分帧？**

A: 调大 `STRIDE`，例如 `STRIDE = 10` 表示每 10 帧处理 1 帧。
