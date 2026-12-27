import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np
import time
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

import config
from fatigue_analyzer import FatigueAnalyzer
from fatigue_predictor import FatiguePredictor
from phone_detector import PhoneDetector
from lane_detector import LaneDetector
from alert_system import AlertSystem
from logger import log_event


mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14]

NOSE = 1
CHIN = 152
LEFT_EAR = 234
RIGHT_EAR = 454
FOREHEAD = 10

# ---------- MODERN DARK PALETTE (BGR for OpenCV, RGB helper for Pillow) ---------- #
BG_COLOR = (18, 14, 12)         # Deep Obsidian
HEADER_BG = (24, 19, 16)        # Elevated Charcoal
PANEL_BG = (30, 24, 20)         # Card Surface
CARD_BG = (42, 34, 28)          # Inner Sub-card
BTN_HOVER_BG = (62, 50, 42)     # Button Hover
BORDER_COLOR = (68, 58, 50)     # Subtle Divider / Border

TEXT_PRIMARY = (242, 242, 245)
TEXT_MUTED = (160, 160, 168)

COLOR_ALERT = (116, 204, 52)    # Emerald Green
COLOR_WARNING = (34, 191, 245)  # Warm Amber
COLOR_DANGER = (75, 75, 240)    # Crisp Crimson
COLOR_ACCENT = (255, 200, 60)   # Cyan-Gold Accent
COLOR_NEUTRAL = (115, 115, 122) # Slate Gray


def bgr_to_rgb(c):
    return (c[2], c[1], c[0])


def load_font(candidates, size):
    """Load the first available TrueType font from Windows Fonts, with fallback."""
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


# Preload crisp UI fonts once
WIN_FONTS = r"C:\Windows\Fonts"
FONT_BRAND = load_font([os.path.join(WIN_FONTS, "segoeuib.ttf"), os.path.join(WIN_FONTS, "arialbd.ttf")], 22)
FONT_STATUS = load_font([os.path.join(WIN_FONTS, "segoeuib.ttf"), os.path.join(WIN_FONTS, "arialbd.ttf")], 26)
FONT_GAUGE_NUM = load_font([os.path.join(WIN_FONTS, "segoeuib.ttf"), os.path.join(WIN_FONTS, "arialbd.ttf")], 34)
FONT_SECTION = load_font([os.path.join(WIN_FONTS, "segoeuib.ttf"), os.path.join(WIN_FONTS, "arialbd.ttf")], 13)
FONT_LABEL = load_font([os.path.join(WIN_FONTS, "segoeui.ttf"), os.path.join(WIN_FONTS, "arial.ttf")], 15)
FONT_SMALL = load_font([os.path.join(WIN_FONTS, "segoeui.ttf"), os.path.join(WIN_FONTS, "arial.ttf")], 13)
FONT_MONO = load_font([os.path.join(WIN_FONTS, "consola.ttf"), os.path.join(WIN_FONTS, "segoeui.ttf")], 15)
FONT_MONO_BOLD = load_font([os.path.join(WIN_FONTS, "consolab.ttf"), os.path.join(WIN_FONTS, "segoeuib.ttf")], 16)
FONT_BANNER = load_font([os.path.join(WIN_FONTS, "segoeuib.ttf"), os.path.join(WIN_FONTS, "arialbd.ttf")], 19)
FONT_BTN = load_font([os.path.join(WIN_FONTS, "segoeuib.ttf"), os.path.join(WIN_FONTS, "arialbd.ttf")], 13)


def distance(p1, p2):
    return np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))


def eye_ratio(landmarks, eye):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye]
    vertical = distance(p2, p6) + distance(p3, p5)
    horizontal = distance(p1, p4)
    if horizontal == 0:
        return 0.0
    return vertical / (2.0 * horizontal)


def head_tilt_angle(landmarks):
    left = landmarks[LEFT_EAR]
    right = landmarks[RIGHT_EAR]
    dx = right.x - left.x
    dy = right.y - left.y
    return np.degrees(np.arctan2(dy, dx))


def draw_rounded_rect(img, pt1, pt2, color, radius=10, thickness=-1):
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def draw_glass_rect(img, pt1, pt2, color, alpha=0.68, radius=8):
    x1, y1 = max(0, int(pt1[0])), max(0, int(pt1[1]))
    x2, y2 = min(img.shape[1], int(pt2[0])), min(img.shape[0], int(pt2[1]))
    if x2 <= x1 or y2 <= y1:
        return
    overlay = img[y1:y2, x1:x2].copy()
    draw_rounded_rect(overlay, (0, 0), (x2 - x1 - 1, y2 - y1 - 1), color, radius=radius, thickness=-1)
    cv2.addWeighted(overlay, alpha, img[y1:y2, x1:x2], 1 - alpha, 0, img[y1:y2, x1:x2])


def draw_radial_gauge(img, center, radius, pct, color, track_color=CARD_BG, thickness=12):
    """Draw a smooth automotive-style radial progress arc (240 degree sweep)."""
    cx, cy = int(center[0]), int(center[1])
    start_angle = 150
    sweep = 240
    # Background track
    cv2.ellipse(img, (cx, cy), (radius, radius), 0, start_angle, start_angle + sweep,
                track_color, thickness, cv2.LINE_AA)
    # Active arc
    active_sweep = int(sweep * max(0.0, min(1.0, pct / 100.0)))
    if active_sweep > 0:
        cv2.ellipse(img, (cx, cy), (radius, radius), 0, start_angle, start_angle + active_sweep,
                    color, thickness, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Error: Could not open camera index {config.CAMERA_INDEX}. "
              "Make sure your webcam is connected and not used by another application.")
        return

    fatigue = FatigueAnalyzer()
    predictor = FatiguePredictor()
    phone_detector = PhoneDetector()
    lane_detector = LaneDetector()
    alerts = AlertSystem()

    eye_threshold = config.EYE_THRESHOLD
    calibrating = False
    calibration_start = 0.0
    calibration_samples = []
    muted = False
    pending_action = None

    last_voice_alert = 0.0
    active_alert_message = ""
    active_alert_until = 0.0

    eyes_start = None
    yawn_start = None
    tilt_start = None
    down_start = None
    up_start = None

    fatigue_history = []
    display_score = 0.0
    prev_frame_time = time.time()
    fps = 0.0

    # Clickable header buttons: (id, label, x1, y1, x2, y2)
    BUTTONS = [
        ("calibrate", "Calibrate [C]", 810, 17, 926, 51),
        ("mute",      "Mute [M]",      936, 17, 1036, 51),
        ("reset",     "Reset [R]",     1046, 17, 1146, 51),
        ("graph",     "Graph [G]",     1156, 17, 1258, 51),
    ]
    mouse_pos = (-1, -1)

    def on_mouse(event, x, y, flags, param):
        nonlocal mouse_pos, pending_action
        mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            for bid, _, x1, y1, x2, y2 in BUTTONS:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    pending_action = bid
                    break

    def trigger_alert(message, current_time, current_score=0, current_ear=None):
        nonlocal last_voice_alert, active_alert_message, active_alert_until
        active_alert_message = message.upper()
        active_alert_until = current_time + config.ALERT_BANNER_DURATION

        if current_time - last_voice_alert > config.VOICE_COOLDOWN:
            if not muted:
                alerts.speak(message)
                alerts.alarm()
            log_event(message, fatigue_score=current_score, ear=current_ear)
            last_voice_alert = current_time

    win_name = "AI Driver Monitoring System"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    with mp_face_mesh.FaceMesh(refine_landmarks=True) as face_mesh:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break

            current = time.time()
            dt = current - prev_frame_time
            prev_frame_time = current
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            frame = cv2.flip(frame, 1)

            phone_detected = phone_detector.detect_phone(frame)
            lane_departure = lane_detector.detect_lane_departure(frame)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status = "NO FACE"
            score = 0
            ear = None
            mouth_open = 0.0
            angle = 0.0
            head_down = False
            head_up = False
            hold_label = ""
            hold_progress = 0.0

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                ear = (eye_ratio(landmarks, LEFT_EYE) + eye_ratio(landmarks, RIGHT_EYE)) / 2.0

                if calibrating:
                    calibration_samples.append(ear)
                    if current - calibration_start >= config.CALIBRATION_DURATION:
                        if calibration_samples:
                            baseline_ear = float(np.mean(calibration_samples))
                            eye_threshold = max(0.12, min(0.35, baseline_ear * config.CALIBRATION_SCALE))
                            print(f"Calibrated EAR threshold: {eye_threshold:.3f} (baseline: {baseline_ear:.3f})")
                        calibrating = False
                        calibration_samples = []

                eyes_closed = ear < eye_threshold
                mouth_open = distance(landmarks[MOUTH[0]], landmarks[MOUTH[1]])
                yawn = mouth_open > config.YAWN_THRESHOLD

                angle = head_tilt_angle(landmarks)
                head_tilt = abs(angle) > config.HEAD_TILT_ANGLE_THRESHOLD

                forehead = landmarks[FOREHEAD]
                nose = landmarks[NOSE]
                chin = landmarks[CHIN]
                total_face_h = chin.y - forehead.y
                pitch_ratio = (chin.y - nose.y) / total_face_h if total_face_h > 0 else 0.5
                head_down = pitch_ratio < config.HEAD_DOWN_PITCH_RATIO
                head_up = pitch_ratio > config.HEAD_UP_PITCH_RATIO

                fatigue.update(eyes_closed, yawn, head_tilt, head_down or head_up)
                score = fatigue.fatigue_score()

                fatigue_history.append(score)
                if len(fatigue_history) > 200:
                    fatigue_history.pop(0)

                recent_blinks, recent_yawns, recent_tilts = fatigue.recent_counts()
                fatigue_predicted = predictor.predict(recent_blinks, recent_yawns, recent_tilts)

                candidates = []
                if eyes_closed and not calibrating:
                    if eyes_start is None:
                        eyes_start = current
                    elapsed = current - eyes_start
                    candidates.append(("EYES CLOSED", elapsed))
                    if elapsed > config.CONFIRM_TIME:
                        trigger_alert("Eyes closed detected", current, score, ear)
                else:
                    eyes_start = None

                if yawn:
                    if yawn_start is None:
                        yawn_start = current
                    elapsed = current - yawn_start
                    candidates.append(("YAWNING", elapsed))
                    if elapsed > config.CONFIRM_TIME:
                        trigger_alert("Yawning detected", current, score, ear)
                else:
                    yawn_start = None

                if head_tilt:
                    if tilt_start is None:
                        tilt_start = current
                    elapsed = current - tilt_start
                    candidates.append(("HEAD TILT", elapsed))
                    if elapsed > config.CONFIRM_TIME:
                        trigger_alert("Head tilt detected", current, score, ear)
                else:
                    tilt_start = None

                if head_down:
                    if down_start is None:
                        down_start = current
                    elapsed = current - down_start
                    candidates.append(("LOOKING DOWN", elapsed))
                    if elapsed > config.CONFIRM_TIME:
                        trigger_alert("Driver looking down", current, score, ear)
                else:
                    down_start = None

                if head_up:
                    if up_start is None:
                        up_start = current
                    elapsed = current - up_start
                    candidates.append(("LOOKING UP", elapsed))
                    if elapsed > config.CONFIRM_TIME:
                        trigger_alert("Driver looking up", current, score, ear)
                else:
                    up_start = None

                if candidates:
                    hold_label, max_elapsed = max(candidates, key=lambda c: c[1])
                    hold_progress = min(1.0, max_elapsed / config.CONFIRM_TIME)

                if phone_detected:
                    trigger_alert("Mobile phone detected", current, score, ear)
                if lane_departure:
                    trigger_alert("Lane departure detected", current, score, ear)
                if fatigue_predicted:
                    trigger_alert("Fatigue risk detected", current, score, ear)

                if score > 70:
                    status = "DROWSY"
                elif score > 40:
                    status = "WARNING"
                else:
                    status = "ALERT"

            # Smooth animated fatigue score interpolation
            display_score += (score - display_score) * 0.15

            # ---------- MODERN DASHBOARD UI ---------- #
            win_w, win_h = 1280, 720
            canvas = np.full((win_h, win_w, 3), BG_COLOR, dtype=np.uint8)

            if status == "DROWSY":
                badge_color = COLOR_DANGER
            elif status == "WARNING":
                badge_color = COLOR_WARNING
            elif status == "NO FACE":
                badge_color = COLOR_NEUTRAL
            else:
                badge_color = COLOR_ALERT

            # 1. Header bar & button backgrounds
            cv2.rectangle(canvas, (0, 0), (win_w, 68), HEADER_BG, -1)
            cv2.line(canvas, (0, 68), (win_w, 68), BORDER_COLOR, 1)

            dot_color = COLOR_ALERT if results.multi_face_landmarks else COLOR_NEUTRAL
            cv2.circle(canvas, (30, 34), 6, dot_color, -1, cv2.LINE_AA)

            # FPS pill & Audio indicator pill
            draw_rounded_rect(canvas, (290, 21), (368, 47), CARD_BG, radius=13, thickness=-1)
            audio_bg = (52, 38, 82) if muted else (38, 66, 36)
            draw_rounded_rect(canvas, (380, 21), (484, 47), audio_bg, radius=13, thickness=-1)

            # Header clickable button shapes
            for bid, _, x1, y1, x2, y2 in BUTTONS:
                hovered = (x1 <= mouse_pos[0] <= x2 and y1 <= mouse_pos[1] <= y2)
                bg = BTN_HOVER_BG if hovered else CARD_BG
                border = COLOR_ACCENT if hovered else BORDER_COLOR
                if bid == "mute" and muted:
                    bg = (52, 38, 82)
                    border = COLOR_DANGER
                draw_rounded_rect(canvas, (x1, y1), (x2, y2), bg, radius=8, thickness=-1)
                draw_rounded_rect(canvas, (x1, y1), (x2, y2), border, radius=8, thickness=1)

            # 2. Camera Feed Card
            cam_card_x, cam_card_y, cam_card_w, cam_card_h = 20, 88, 820, 608
            draw_rounded_rect(canvas, (cam_card_x, cam_card_y),
                              (cam_card_x + cam_card_w, cam_card_y + cam_card_h),
                              PANEL_BG, radius=14, thickness=-1)
            draw_rounded_rect(canvas, (cam_card_x, cam_card_y),
                              (cam_card_x + cam_card_w, cam_card_y + cam_card_h),
                              BORDER_COLOR, radius=14, thickness=1)

            pad = 12
            frame_h, frame_w = frame.shape[:2]
            scale = min((cam_card_w - pad * 2) / frame_w, (cam_card_h - pad * 2) / frame_h)
            new_w = int(frame_w * scale)
            new_h = int(frame_h * scale)
            resized = cv2.resize(frame, (new_w, new_h))

            x_offset = cam_card_x + (cam_card_w - new_w) // 2
            y_offset = cam_card_y + (cam_card_h - new_h) // 2
            canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

            # Face Mesh overlays
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                def get_pt(idx):
                    pt = landmarks[idx]
                    return (int(pt.x * new_w) + x_offset, int(pt.y * new_h) + y_offset)

                left_pts = np.array([get_pt(i) for i in LEFT_EYE], dtype=np.int32)
                right_pts = np.array([get_pt(i) for i in RIGHT_EYE], dtype=np.int32)
                eye_color = COLOR_DANGER if ear < eye_threshold else COLOR_ACCENT
                cv2.polylines(canvas, [left_pts], True, eye_color, 1, cv2.LINE_AA)
                cv2.polylines(canvas, [right_pts], True, eye_color, 1, cv2.LINE_AA)

                m_top, m_bottom = get_pt(MOUTH[0]), get_pt(MOUTH[1])
                mouth_color = COLOR_WARNING if mouth_open > config.YAWN_THRESHOLD else (200, 220, 220)
                cv2.line(canvas, m_top, m_bottom, mouth_color, 2, cv2.LINE_AA)
                cv2.circle(canvas, m_top, 3, mouth_color, -1, cv2.LINE_AA)
                cv2.circle(canvas, m_bottom, 3, mouth_color, -1, cv2.LINE_AA)

                face_indices = LEFT_EYE + RIGHT_EYE + [NOSE, CHIN, LEFT_EAR, RIGHT_EAR]
                face_pts = [get_pt(i) for i in face_indices]
                xs, ys = [p[0] for p in face_pts], [p[1] for p in face_pts]
                min_x = max(x_offset + 4, min(xs) - 22)
                max_x = min(x_offset + new_w - 4, max(xs) + 22)
                min_y = max(y_offset + 4, min(ys) - 32)
                max_y = min(y_offset + new_h - 4, max(ys) + 22)

                L = 22
                bcol = badge_color if status != "ALERT" else COLOR_ACCENT
                for (px, py, dx, dy) in [
                    (min_x, min_y, L, L), (max_x, min_y, -L, L),
                    (min_x, max_y, L, -L), (max_x, max_y, -L, -L),
                ]:
                    cv2.line(canvas, (px, py), (px + dx, py), bcol, 2, cv2.LINE_AA)
                    cv2.line(canvas, (px, py), (px, py + dy), bcol, 2, cv2.LINE_AA)

                # Translucent bottom HUD bar
                draw_glass_rect(canvas, (x_offset + 12, y_offset + new_h - 48),
                                (x_offset + new_w - 12, y_offset + new_h - 10),
                                (15, 12, 10), alpha=0.72, radius=8)
            else:
                # Subtle dimmed guidance overlay when no face is detected
                draw_glass_rect(canvas, (x_offset, y_offset), (x_offset + new_w, y_offset + new_h),
                                (12, 10, 10), alpha=0.45, radius=4)
                draw_glass_rect(canvas, (x_offset + new_w // 2 - 190, y_offset + new_h // 2 - 28),
                                (x_offset + new_w // 2 + 190, y_offset + new_h // 2 + 28),
                                (24, 20, 18), alpha=0.82, radius=10)

            # Hold-to-alert progress bar
            if hold_progress > 0.05 and not calibrating:
                pb_x1, pb_x2 = x_offset + 12, x_offset + new_w - 12
                pb_y1, pb_y2 = y_offset + new_h - 86, y_offset + new_h - 56
                draw_glass_rect(canvas, (pb_x1, pb_y1), (pb_x2, pb_y2), (18, 14, 12), alpha=0.78, radius=6)
                fill_w = int((pb_x2 - pb_x1 - 8) * hold_progress)
                pcol = COLOR_DANGER if hold_progress > 0.7 else COLOR_WARNING
                if fill_w > 4:
                    draw_rounded_rect(canvas, (pb_x1 + 4, pb_y1 + 4),
                                      (pb_x1 + 4 + fill_w, pb_y2 - 4), pcol, radius=4, thickness=-1)

            # Calibration / Active alert banner
            show_banner = None
            if calibrating:
                remaining = max(0.0, config.CALIBRATION_DURATION - (current - calibration_start))
                draw_glass_rect(canvas, (x_offset + 12, y_offset + 12),
                                (x_offset + new_w - 12, y_offset + 56), (170, 115, 20), alpha=0.88, radius=8)
                show_banner = f"CALIBRATING: Look straight with eyes open ({remaining:.1f}s)"
            elif current < active_alert_until and active_alert_message:
                draw_glass_rect(canvas, (x_offset + 12, y_offset + 12),
                                (x_offset + new_w - 12, y_offset + 56), COLOR_DANGER, alpha=0.88, radius=8)
                show_banner = f"ALERT: {active_alert_message}"

            # 3. Right Sidebar Panel
            sb_x, sb_y, sb_w, sb_h = 860, 88, 400, 608
            draw_rounded_rect(canvas, (sb_x, sb_y), (sb_x + sb_w, sb_y + sb_h), PANEL_BG, radius=14, thickness=-1)
            draw_rounded_rect(canvas, (sb_x, sb_y), (sb_x + sb_w, sb_y + sb_h), BORDER_COLOR, radius=14, thickness=1)

            # Status + Radial Gauge Card
            draw_rounded_rect(canvas, (sb_x + 20, sb_y + 18), (sb_x + sb_w - 20, sb_y + 174),
                              CARD_BG, radius=12, thickness=-1)
            gauge_cx = sb_x + sb_w - 92
            gauge_cy = sb_y + 100
            draw_radial_gauge(canvas, (gauge_cx, gauge_cy), 54, display_score, badge_color,
                              track_color=(28, 22, 18), thickness=10)

            # Telemetry Card
            tel_y = sb_y + 190
            draw_rounded_rect(canvas, (sb_x + 20, tel_y), (sb_x + sb_w - 20, tel_y + 192),
                              CARD_BG, radius=12, thickness=-1)
            cv2.line(canvas, (sb_x + 36, tel_y + 38), (sb_x + sb_w - 36, tel_y + 38), BORDER_COLOR, 1)

            # Status pill shapes for Phone / Lane inside telemetry card
            phone_bg = (45, 45, 110) if phone_detected else (38, 70, 38)
            lane_bg = (45, 45, 110) if lane_departure else (38, 70, 38)
            draw_rounded_rect(canvas, (sb_x + sb_w - 86, tel_y + 132), (sb_x + sb_w - 36, tel_y + 154), phone_bg, radius=11)
            draw_rounded_rect(canvas, (sb_x + sb_w - 86, tel_y + 160), (sb_x + sb_w - 36, tel_y + 182), lane_bg, radius=11)

            # Fatigue History Area Graph
            g_x, g_y, g_w, g_h = sb_x + 20, sb_y + 414, sb_w - 40, 174
            draw_rounded_rect(canvas, (g_x, g_y), (g_x + g_w, g_y + g_h), (20, 16, 14), radius=12, thickness=-1)
            draw_rounded_rect(canvas, (g_x, g_y), (g_x + g_w, g_y + g_h), BORDER_COLOR, radius=12, thickness=1)

            y_40 = g_y + g_h - int(40 * (g_h / 100.0))
            y_70 = g_y + g_h - int(70 * (g_h / 100.0))
            cv2.line(canvas, (g_x + 8, y_40), (g_x + g_w - 8, y_40), (45, 85, 45), 1, cv2.LINE_4)
            cv2.line(canvas, (g_x + 8, y_70), (g_x + g_w - 8, y_70), (45, 45, 105), 1, cv2.LINE_4)

            history_subset = fatigue_history[-100:]
            if len(history_subset) > 1:
                step_x = (g_w - 16) / 99.0
                pts = [
                    [g_x + 8 + int(i * step_x), g_y + g_h - 6 - int(v * ((g_h - 16) / 100.0))]
                    for i, v in enumerate(history_subset)
                ]
                area_pts = np.array([[pts[0][0], g_y + g_h - 4]] + pts + [[pts[-1][0], g_y + g_h - 4]], dtype=np.int32)
                area_overlay = canvas.copy()
                cv2.fillPoly(area_overlay, [area_pts], badge_color)
                cv2.addWeighted(area_overlay, 0.20, canvas, 0.80, 0, canvas)
                for i in range(1, len(pts)):
                    val = history_subset[i]
                    lcol = COLOR_DANGER if val > 70 else (COLOR_WARNING if val > 40 else COLOR_ALERT)
                    cv2.line(canvas, tuple(pts[i - 1]), tuple(pts[i]), lcol, 2, cv2.LINE_AA)

            # Pulsing danger border
            if status == "DROWSY" or phone_detected or lane_departure or head_down or head_up:
                pulse = int(4 + 3 * np.sin(current * 8))
                cv2.rectangle(canvas, (0, 0), (win_w - 1, win_h - 1), COLOR_DANGER, pulse)

            # ---------- CRISP TRUETYPE TEXT PASS (Pillow) ---------- #
            pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)

            # Header text
            draw.text((48, 21), "AI DRIVER MONITOR", font=FONT_BRAND, fill=bgr_to_rgb(TEXT_PRIMARY))
            draw.text((302, 26), f"FPS {fps:.0f}", font=FONT_MONO_BOLD, fill=bgr_to_rgb(COLOR_ACCENT))
            audio_text = "MUTED" if muted else "AUDIO ON"
            audio_fg = COLOR_DANGER if muted else COLOR_ALERT
            draw.text((394, 26), audio_text, font=FONT_BTN, fill=bgr_to_rgb(audio_fg))

            # Header buttons
            for bid, label, x1, y1, x2, y2 in BUTTONS:
                lbl = "Unmute [M]" if (bid == "mute" and muted) else label
                bbox = draw.textbbox((0, 0), lbl, font=FONT_BTN)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text(((x1 + x2 - tw) // 2, (y1 + y2 - th) // 2 - 2),
                          lbl, font=FONT_BTN, fill=bgr_to_rgb(TEXT_PRIMARY))

            # Camera overlays text
            if results.multi_face_landmarks:
                hud_text = (f"EAR {ear:.2f} (Thr {eye_threshold:.2f})   |   "
                            f"MOUTH {mouth_open:.3f}   |   TILT {angle:+.1f}°")
                draw.text((x_offset + 28, y_offset + new_h - 38), hud_text,
                          font=FONT_MONO, fill=bgr_to_rgb(TEXT_PRIMARY))
            else:
                msg = "Position your face in the frame"
                bbox = draw.textbbox((0, 0), msg, font=FONT_BANNER)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text((x_offset + (new_w - tw) // 2, y_offset + (new_h - th) // 2 - 2),
                          msg, font=FONT_BANNER, fill=bgr_to_rgb(TEXT_PRIMARY))

            if hold_progress > 0.05 and not calibrating:
                draw.text((x_offset + 26, y_offset + new_h - 80),
                          f"{hold_label}  {int(hold_progress * 100)}%",
                          font=FONT_BTN, fill=bgr_to_rgb(TEXT_PRIMARY))

            if show_banner:
                draw.text((x_offset + 28, y_offset + 22), show_banner,
                          font=FONT_BANNER, fill=bgr_to_rgb(TEXT_PRIMARY))

            # Status & Gauge text
            draw.text((sb_x + 38, sb_y + 42), "DRIVER STATUS", font=FONT_SECTION, fill=bgr_to_rgb(TEXT_MUTED))
            draw.text((sb_x + 38, sb_y + 66), status, font=FONT_STATUS, fill=bgr_to_rgb(badge_color))
            draw.text((sb_x + 38, sb_y + 110), "Rolling 60s window", font=FONT_SMALL, fill=bgr_to_rgb(TEXT_MUTED))

            pct_str = f"{int(round(display_score))}%"
            bbox = draw.textbbox((0, 0), pct_str, font=FONT_GAUGE_NUM)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((gauge_cx - tw // 2, gauge_cy - th // 2 - 4), pct_str,
                      font=FONT_GAUGE_NUM, fill=bgr_to_rgb(TEXT_PRIMARY))
            draw.text((gauge_cx - 22, gauge_cy + 26), "FATIGUE", font=FONT_SMALL, fill=bgr_to_rgb(TEXT_MUTED))

            # Telemetry rows
            draw.text((sb_x + 36, tel_y + 14), "LIVE TELEMETRY", font=FONT_SECTION, fill=bgr_to_rgb(COLOR_ACCENT))
            tel_rows = [
                ("Blinks", str(fatigue.blink_count), None),
                ("Yawns", str(fatigue.yawn_count), None),
                ("Head Tilts / Downs", str(fatigue.head_tilt_count), None),
                ("Phone Detected", "YES" if phone_detected else "NO", phone_detected),
                ("Lane Departure", "YES" if lane_departure else "NO", lane_departure),
            ]
            for i, (name, val, flag) in enumerate(tel_rows):
                ry = tel_y + 50 + i * 28
                draw.text((sb_x + 36, ry), name, font=FONT_LABEL, fill=bgr_to_rgb(TEXT_MUTED))
                if flag is None:
                    bbox = draw.textbbox((0, 0), val, font=FONT_MONO_BOLD)
                    tw = bbox[2] - bbox[0]
                    draw.text((sb_x + sb_w - 38 - tw, ry), val, font=FONT_MONO_BOLD, fill=bgr_to_rgb(TEXT_PRIMARY))
                else:
                    pfg = COLOR_DANGER if flag else COLOR_ALERT
                    bbox = draw.textbbox((0, 0), val, font=FONT_BTN)
                    tw = bbox[2] - bbox[0]
                    draw.text((sb_x + sb_w - 61 - tw // 2, ry + 1), val, font=FONT_BTN, fill=bgr_to_rgb(pfg))

            # Graph labels
            draw.text((g_x, g_y - 22), "FATIGUE TIMELINE", font=FONT_SECTION, fill=bgr_to_rgb(COLOR_ACCENT))
            draw.text((g_x + g_w - 36, y_70 - 17), "70%", font=FONT_SMALL, fill=bgr_to_rgb(COLOR_DANGER))
            draw.text((g_x + g_w - 36, y_40 - 17), "40%", font=FONT_SMALL, fill=bgr_to_rgb(COLOR_ALERT))

            canvas = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            cv2.imshow(win_name, canvas)

            # Handle keyboard + clickable button actions
            key = cv2.waitKey(1) & 0xFF
            action = pending_action
            pending_action = None

            if key == 27:
                break
            elif key == ord("c") or action == "calibrate":
                calibrating = True
                calibration_start = current
                calibration_samples = []
            elif key == ord("m") or action == "mute":
                muted = not muted
            elif key == ord("r") or action == "reset":
                fatigue.reset()
                fatigue_history.clear()
                display_score = 0.0
            elif key == ord("g") or action == "graph":
                plt.plot(fatigue_history)
                plt.title("Driver Fatigue Timeline")
                plt.xlabel("Time")
                plt.ylabel("Fatigue Score")
                plt.show()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
