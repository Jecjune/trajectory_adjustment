MODEL_PATH = "xpkg_urdf_archer_y6.urdf"
INPUT_JSON = "rawdata/cam1.json"
OUTPUT_JSON = "adjusted_trajectory.json"
STRIDE = 1

# Translation offset (meters)
TRANSLATION_DX = -0.1
TRANSLATION_DY = 0.0
TRANSLATION_DZ = 0.0

# IK solver parameters
IK_DT = 1.0  # DLS step scale per iteration (1.0 = full correction step)
IK_PINV_DT = 0.1  # integrate step for pseudoinverse fallback solver
IK_EXIT_EPS = 1e-3
IK_FEASIBLE_EPS = 1e-2
IK_DAMP = 1e-12
IK_MAX_ITER = 300

# Parallel workers (0 = auto-detect CPU count)
NUM_WORKERS = 0

# Validation: max allowed FK round-trip position error (meters)
ROUNDTRIP_POS_TOL_M = 0.01

# When True, update joint_feedback[].position_rad to match positions_rad and
# validate consistency. When False, leave joint_feedback unchanged and skip
# that check.
SYNC_JOINT_FEEDBACK = True

# When True, IK 未收敛时仍写入近似关节角，并在输出中汇总近似帧数量与最大误差。
# When False, 任一帧 IK 失败则不写输出文件。
ALLOW_IK_APPROXIMATE = True

# When True, full-offset IK failure triggers a search for the largest reachable
# fraction of the offset (shortest-distance target along the offset ray).
IK_DEGRADE_ON_FAILURE = True
IK_DEGRADE_STEPS = 12
