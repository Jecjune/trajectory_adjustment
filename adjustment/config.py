MODEL_PATH = "xpkg_urdf_archer_y6.urdf"
JSON_NAME = "zero_gravity_1_8439_20260626_130459c45new.json"
INPUT_JSON = f"trajectory/{JSON_NAME}"
OUTPUT_JSON = f"trajectory_adj/{JSON_NAME}"
ISSUES_OUTPUT = "output.csv"
STRIDE = 1

# Translation offset (meters)
TRANSLATION_DX = -0.1
TRANSLATION_DY = 0.0
TRANSLATION_DZ = -0.05

# Analytic IK (DynUtil.inverseKinematicsAnalyticArcherY6)
END_EFFECTOR_NAME = "link_6"
# [x, y, z, qw, qx, qy, qz]
END_POSE = [0.0, 0.0, 0.15, 0.7071068, 0.0, -0.7071068, 0.0]
IK_EPS = 1e-3

# Parallel workers (0 = auto-detect CPU count)
NUM_WORKERS = 0

# Validation: max allowed FK round-trip position error (meters)
ROUNDTRIP_POS_TOL_M = 0.01

# When True, update joint_feedback[].position_rad to match positions_rad and
# validate consistency. When False, leave joint_feedback unchanged and skip
# that check.
SYNC_JOINT_FEEDBACK = True

# When True, IK 未收敛时仍写入近似关节角，并在输出中汇总近似帧数量与最大误差。
# When False, 任一帧 IK 失败则直接退出。
ALLOW_IK_APPROXIMATE = True

# When True, IK 未收敛时沿用上一帧成功求解的关节角，直到下一帧 IK 成功；
# 若失败帧之前尚无成功帧，则仍保留近似解。
HOLD_LAST_GOOD_ON_IK_FAILURE = True
