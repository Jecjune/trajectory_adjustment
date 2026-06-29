"""Configuration for trajectory smoothing pipeline."""

JSON_NAME = "zero_gravity_1_8439_20260626_130459c45new.json"
MODEL_PATH = "xpkg_urdf_archer_y6.urdf"
INPUT_JSON = f"trajectory/{JSON_NAME}"
OUTPUT_JSON = f"trajectory_adj/{JSON_NAME}"

# Process every N-th frame (1 = all frames)
STRIDE = 1

# Sample interval (seconds); if None, read from input JSON sample_interval_s
SAMPLE_INTERVAL_S = None

# Filter window search range (inclusive); binary search picks the largest
# window whose max tracking error stays below MAX_TRACKING_ERR_RAD
FILTER_WINDOW_MIN = 5
FILTER_WINDOW_MAX = 51

# Per-joint limits (rad/s, rad/s^2); used at validation only
V_MAX_RAD_S = 6.0
A_MAX_RAD_S2 = 30.0

# Output options
UPDATE_VELOCITIES = True
SYNC_JOINT_FEEDBACK = True

# Joint angle limits (rad); used for validation only.
# Length must match joint_count. Set to None to skip limit validation.
JOINT_LOWER_LIMIT_RAD = None   # e.g. [-3.14, -3.14, -3.14, -3.14, -3.14, -3.14]
JOINT_UPPER_LIMIT_RAD = None   # e.g. [ 3.14,  3.14,  3.14,  3.14,  3.14,  3.14]

# Validation (measured against raw recording)
MAX_TRACKING_ERR_RAD = 0.15
MAX_VEL_VIOLATION_RAD_S = 1.0
MAX_ACCEL_VIOLATION_RAD_S2 = 5.0
