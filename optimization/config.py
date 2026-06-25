"""Configuration for CT-Spline trajectory optimization."""

MODEL_PATH = "xpkg_urdf_archer_y6.urdf"
INPUT_JSON = "rawdata/cam1.json"
OUTPUT_JSON = "optimization_data/spline_optimized_trajectory.json"

# Process every N-th frame (1 = all frames)
STRIDE = 1

# Downsample factor for spline waypoints (larger = fewer knots, smoother)
WAYPOINT_STRIDE = 50

# Sample interval (seconds); if None, read from input JSON sample_interval_s
SAMPLE_INTERVAL_S = None

# CT-Spline cost weights
W_TRACK = 5.0       # fidelity to original joint positions
W_JERK = 0.1        # minimize jerk (smoothness)
W_ACCEL = 0.0       # reserved (accel limits checked at validation)
W_VEL = 0.01        # Tikhonov regularization on knot velocities

# Per-joint limits (rad/s, rad/s^2); scalar broadcasts to all joints
V_MAX_RAD_S = 2.0
A_MAX_RAD_S2 = 5.0

# Boundary conditions: fix start/end knot velocities to zero
FIX_START_VELOCITY = True
FIX_END_VELOCITY = True

# Projected-gradient iterations for limit penalties
LIMIT_PENALTY_ITERS = 40
LEARNING_RATE = 0.05
TOL = 1e-6
MAX_ITER = 200

# Output options
UPDATE_VELOCITIES = True
SYNC_JOINT_FEEDBACK = True

# Validation
MAX_TRACKING_ERR_RAD = 0.25   # max allowed |q_opt - q_orig| per joint (rad)
MAX_VEL_VIOLATION_RAD_S = 1.0
MAX_ACCEL_VIOLATION_RAD_S2 = 5.0
