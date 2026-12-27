from ultralytics import YOLO
from config import YOLO_MODEL_PATH, PHONE_DETECT_EVERY_N_FRAMES


class PhoneDetector:

    def __init__(self, detect_every_n=PHONE_DETECT_EVERY_N_FRAMES):
        self.model = YOLO(str(YOLO_MODEL_PATH))
        self.detect_every_n = max(1, int(detect_every_n))
        self._frame_count = 0
        self._last_result = False

    def detect_phone(self, frame):
        self._frame_count += 1
        if (self._frame_count - 1) % self.detect_every_n != 0:
            return self._last_result

        detected = False
        results = self.model(frame, verbose=False)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if r.names[cls] == "cell phone":
                    detected = True
                    break
            if detected:
                break

        self._last_result = detected
        return detected
