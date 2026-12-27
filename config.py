from pathlib import Path

# Project root directory for resolving asset paths safely
BASE_DIR = Path(__file__).resolve().parent

# Asset & log paths
ALARM_PATH = BASE_DIR / "alarm.wav"
YOLO_MODEL_PATH = BASE_DIR / "yolov8n.pt"
LOG_FILE_PATH = BASE_DIR / "logs.csv"

# Camera settings
CAMERA_INDEX = 0

# Detection thresholds
EYE_THRESHOLD = 0.20          # Default EAR threshold (can be calibrated with 'c' key)
CALIBRATION_DURATION = 3.0    # Seconds to sample open-eye EAR during calibration
CALIBRATION_SCALE = 0.78      # Closed-eye threshold = baseline_ear * CALIBRATION_SCALE

YAWN_THRESHOLD = 0.06
HEAD_TILT_ANGLE_THRESHOLD = 20.0
HEAD_DOWN_PITCH_RATIO = 0.36
HEAD_UP_PITCH_RATIO = 0.62

# Alert timing
CONFIRM_TIME = 3.0            # Seconds a condition must persist before alerting
VOICE_COOLDOWN = 5.0          # Minimum seconds between consecutive alerts
ALERT_BANNER_DURATION = 3.0   # Seconds to display active alert banner on UI

# Fatigue analyzer rolling window
FATIGUE_WINDOW_SECONDS = 60.0

# Performance settings
PHONE_DETECT_EVERY_N_FRAMES = 6  # Run YOLO every N frames and cache result
ENABLE_LANE_DETECTION = False    # Enable only when using a road-facing camera
