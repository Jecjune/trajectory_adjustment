"""Configuration for trajectory smoothing pipeline.

Edit this file to set input/output paths and tuning parameters before running
轨迹平滑处理脚本 — trajectory_smoothing.py.
"""

# ---------------------------------------------------------------------------
# 轨迹文件名称 (不含路径) / Trajectory file name (without path)
# ---------------------------------------------------------------------------
JSON_NAME = "zero_gravity_1_8439_20260625_154256imu.json"

# 输入轨迹路径 (相对于本目录) / Input trajectory path (relative to this directory)
INPUT_JSON = f"../trajectory/{JSON_NAME}"

# 输出轨迹路径 (相对于本目录) / Output trajectory path (relative to this directory)
OUTPUT_JSON = JSON_NAME

# ---------------------------------------------------------------------------
# 采样 / Sampling
# ---------------------------------------------------------------------------

# Process every N-th frame (1 = all frames)
STRIDE = 1

# Sample interval (seconds); if None, read from input JSON sample_interval_s
SAMPLE_INTERVAL_S = None

# ---------------------------------------------------------------------------
# 滤波窗口搜索范围 / Filter Window Search Range
# ---------------------------------------------------------------------------

# Binary search picks the largest window whose max tracking error stays
# below MAX_TRACKING_ERR_RAD (inclusive range, in frames).
FILTER_WINDOW_MIN = 5
FILTER_WINDOW_MAX = 51

# ---------------------------------------------------------------------------
# 运动学约束 (仅用于校验输出) / Kinematic Limits (validation only)
# ---------------------------------------------------------------------------

# Per-joint velocity / acceleration limits
V_MAX_RAD_S = 6.0     # 角速度上限 (rad/s)
A_MAX_RAD_S2 = 30.0   # 角加速度上限 (rad/s²)

# ---------------------------------------------------------------------------
# 输出选项 / Output Options
# ---------------------------------------------------------------------------

UPDATE_VELOCITIES = True    # 是否更新速度字段 / update velocities_rad_s in output
SYNC_JOINT_FEEDBACK = True  # 是否同步 joint_feedback / sync joint_feedback positions

# ---------------------------------------------------------------------------
# 关节角限位 (仅用于校验; None 则跳过) / Joint Angle Limits (validation only)
# ---------------------------------------------------------------------------

# Length must match joint_count. Set to None to skip limit validation.
JOINT_LOWER_LIMIT_RAD = None   # 例 / e.g.: [-3.14, -3.14, -3.14, -3.14, -3.14, -3.14]
JOINT_UPPER_LIMIT_RAD = None   # 例 / e.g.: [ 3.14,  3.14,  3.14,  3.14,  3.14,  3.14]

# ---------------------------------------------------------------------------
# 校验容忍度 / Validation Tolerances
# ---------------------------------------------------------------------------

# Maximum allowed per-joint deviation from the raw recording
MAX_TRACKING_ERR_RAD = 0.15

# Velocity / acceleration violation tolerance (absolute excess allowed)
MAX_VEL_VIOLATION_RAD_S = 1.0
MAX_ACCEL_VIOLATION_RAD_S2 = 5.0
