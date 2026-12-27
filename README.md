# AI Driver Drowsiness & Distraction Monitoring System

A real-time Computer Vision driver monitoring system that detects fatigue (eye closure, blinking, yawning, head tilts/nods) and distractions (mobile phone usage, optional lane departure), triggers non-blocking voice/alarm alerts, logs events to CSV, and renders a modern dark-mode dashboard.

---

## Key Features

### Modern Dark-Mode Dashboard (`1280×720`)
- **Crisp TrueType Typography**: Uses Pillow (`Segoe UI` / `Segoe UI Bold` & `Consolas` monospace) for anti-aliased headings, labels, and jitter-free numeric telemetry.
- **Circular Radial Fatigue Gauge**: Automotive-style 240° arc gauge with smooth animated score transitions.
- **Glassmorphic HUD Overlays**: Translucent bottom bar inside the camera feed showing live `EAR`, calibrated threshold, `MOUTH`, and `TILT` angle, plus translucent alert and calibration banners.
- **Hold-to-Alert Progress Bar**: Shows real-time persistence progress (`0–100%`) before an alarm triggers so you get immediate visual feedback.
- **No-Face Guidance Overlay**: Gently dims the feed and prompts *"Position your face in the frame"* when no driver is detected.
- **Embedded Rolling Timeline**: Area chart displaying the last 100 fatigue score samples with `40%` and `70%` threshold lines.

### Interactive Controls (Keyboard & Clickable Buttons)
| Action | Hotkey | Description |
| :--- | :---: | :--- |
| **Calibrate EAR** | `C` | Samples open-eye EAR for 3 seconds to auto-set a personalized closure threshold |
| **Mute / Unmute** | `M` | Toggles alarm siren and text-to-speech alerts |
| **Reset Session** | `R` | Resets blink, yawn, and head-tilt counters and clears the fatigue timeline |
| **Full Graph** | `G` | Opens a Matplotlib plot of the fatigue history |
| **Quit** | `ESC` | Closes the application cleanly |

All main controls (`Calibrate`, `Mute`, `Reset`, `Graph`) are also clickable buttons in the top header bar.

### Detection & Alert Engine
- **MediaPipe Face Mesh (`0.10.21`)**: Tracks eye aspect ratio (EAR), mouth yawn gap, head roll angle, and scale-invariant head pitch ratio.
- **Rolling 60s Fatigue Window**: Uses a time-windowed deque in `fatigue_analyzer.py` so the fatigue score recovers naturally when the driver stays alert.
- **YOLOv8 Phone Detection**: Uses local `yolov8n.pt` with frame skipping (`PHONE_DETECT_EVERY_N_FRAMES = 6`) and result caching for smooth FPS.
- **Optional Lane Detection**: Short-circuits when `ENABLE_LANE_DETECTION = False` in `config.py` (recommended when using a single face-facing camera).
- **Asynchronous Audio Alerts**: Preloads `alarm.wav` via `pygame.mixer.Sound` and runs `pyttsx3` speech on a background thread so video never freezes.
- **Structured CSV Logging**: Writes timestamped alerts (`timestamp,event,fatigue_score,ear`) to `logs.csv`.

---

## How It Works (Architecture Diagram)

```mermaid
flowchart LR
    CAM["Webcam Feed\n(cv2.VideoCapture)"] --> PRE["Flip & Resize\n(BGR → RGB)"]
    PRE --> MP["MediaPipe Face Mesh\n(EAR, Mouth, Pitch, Roll)"]
    PRE --> YOLO["YOLOv8n Phone Detector\n(every 6 frames, cached)"]
    PRE --> LANE["Lane Detector\n(optional, config toggle)"]

    MP --> FA["Fatigue Analyzer\n(60s rolling window)"]
    FA --> FP["Fatigue Predictor"]

    FA --> LOGIC["Alert Logic\n(3s confirm + 5s cooldown)"]
    FP --> LOGIC
    YOLO --> LOGIC
    LANE --> LOGIC

    LOGIC --> UI["Dashboard UI\n(1280×720 Pillow + OpenCV)"]
    LOGIC --> AUDIO["Alert System\n(pygame Sound + pyttsx3 thread)"]
    LOGIC --> LOG["CSV Logger\n(logs.csv)"]
```

### Alert Confirmation & Fatigue State Flow

```mermaid
flowchart TD
    S["Frame Metrics\n(EAR, Mouth, Pitch, Roll)"] --> C{"Condition Active?\n(Eyes closed / Yawn / Tilt)"}
    C -- No --> R["Reset Timer\nUpdate Rolling Window"]
    C -- Yes --> T["Increment Hold Timer\n(Show Progress Bar)"]
    T --> D{"Elapsed > 3.0s?"}
    D -- No --> UI1["Keep Monitoring"]
    D -- Yes --> CD{"Cooldown > 5.0s?"}
    CD -- No --> UI2["Show Alert Banner Only"]
    CD -- Yes --> M{"Muted?"}
    M -- No --> A["Play Alarm + Speak Alert"]
    M -- Yes --> L["Log Event to logs.csv"]
    A --> L
```

---

## Project Architecture

| File | Description |
| :--- | :--- |
| [`main.py`](main.py) | Central controller: webcam capture, detection loop, Pillow/OpenCV dashboard UI, hotkeys, and mouse callbacks |
| [`config.py`](config.py) | Centralized settings: thresholds, asset paths, calibration timing, rolling window, and YOLO frame-skip interval |
| [`fatigue_analyzer.py`](fatigue_analyzer.py) | Edge-triggered blink/yawn/tilt tracking with a 60s rolling window and `reset()` support |
| [`fatigue_predictor.py`](fatigue_predictor.py) | Evaluates recent blink, yawn, and tilt counts to flag upcoming fatigue risk |
| [`phone_detector.py`](phone_detector.py) | Runs local YOLOv8n (`yolov8n.pt`) cell phone detection with frame skipping |
| [`lane_detector.py`](lane_detector.py) | Optional Canny/Hough lane departure detector (toggleable in `config.py`) |
| [`alert_system.py`](alert_system.py) | Preloaded `alarm.wav` playback and non-blocking `pyttsx3` voice alerts |
| [`logger.py`](logger.py) | Appends structured alert events to `logs.csv` |
| [`run.bat`](run.bat) | Windows setup & launcher script (creates `.venv`, installs dependencies via `uv`, launches `main.py`) |

---

## Quick Start

### Windows (One-Click)
Double-click [`run.bat`](run.bat) or run from PowerShell:
```powershell
.\run.bat
```

### Manual Setup
```powershell
uv venv .venv --python 3.10
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe main.py
```

---

## Configuration

All tunable parameters live in [`config.py`](config.py):
- `CAMERA_INDEX` — webcam index (default `0`)
- `EYE_THRESHOLD`, `CALIBRATION_DURATION`, `CALIBRATION_SCALE`
- `YAWN_THRESHOLD`, `HEAD_TILT_ANGLE_THRESHOLD`, `HEAD_DOWN_PITCH_RATIO`, `HEAD_UP_PITCH_RATIO`
- `CONFIRM_TIME`, `VOICE_COOLDOWN`, `ALERT_BANNER_DURATION`
- `FATIGUE_WINDOW_SECONDS` (default `60.0`)
- `PHONE_DETECT_EVERY_N_FRAMES` (default `6`)
- `ENABLE_LANE_DETECTION` (default `False`)

---

## Demo

See [`Drowsiness Demo.mp4`](Drowsiness%20Demo.mp4) in the repository for a recording of the live dashboard.
