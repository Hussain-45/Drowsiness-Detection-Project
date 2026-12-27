import time
from collections import deque
from config import FATIGUE_WINDOW_SECONDS


class FatigueAnalyzer:

    def __init__(self, window_seconds=FATIGUE_WINDOW_SECONDS):
        self.window_seconds = window_seconds

        self.eye_start = None
        self.eye_duration = 0.0

        # Lifetime totals (for telemetry display)
        self.yawn_count = 0
        self.blink_count = 0
        self.head_tilt_count = 0

        # Rolling window event timestamps (for responsive fatigue scoring)
        self._blink_times = deque()
        self._yawn_times = deque()
        self._head_tilt_times = deque()

        self.last_eye_state = False
        self.last_yawn_state = False
        self.last_head_tilt_state = False

    def reset(self):
        self.eye_start = None
        self.eye_duration = 0.0
        self.yawn_count = 0
        self.blink_count = 0
        self.head_tilt_count = 0
        self._blink_times.clear()
        self._yawn_times.clear()
        self._head_tilt_times.clear()
        self.last_eye_state = False
        self.last_yawn_state = False
        self.last_head_tilt_state = False

    def _prune(self, current):
        cutoff = current - self.window_seconds
        while self._blink_times and self._blink_times[0] < cutoff:
            self._blink_times.popleft()
        while self._yawn_times and self._yawn_times[0] < cutoff:
            self._yawn_times.popleft()
        while self._head_tilt_times and self._head_tilt_times[0] < cutoff:
            self._head_tilt_times.popleft()

    def update(self, eyes_closed, yawn, head_tilt, head_down):
        current = time.time()
        self._prune(current)

        if eyes_closed:
            if self.eye_start is None:
                self.eye_start = current
            self.eye_duration = current - self.eye_start
        else:
            if self.last_eye_state:
                self.blink_count += 1
                self._blink_times.append(current)
            self.eye_start = None
            self.eye_duration = 0.0

        # Edge-triggered yawn count
        if yawn and not self.last_yawn_state:
            self.yawn_count += 1
            self._yawn_times.append(current)

        # Edge-triggered head tilt/down count
        tilt_or_down = head_tilt or head_down
        if tilt_or_down and not self.last_head_tilt_state:
            self.head_tilt_count += 1
            self._head_tilt_times.append(current)

        self.last_eye_state = eyes_closed
        self.last_yawn_state = yawn
        self.last_head_tilt_state = tilt_or_down

    def recent_counts(self):
        self._prune(time.time())
        return (
            len(self._blink_times),
            len(self._yawn_times),
            len(self._head_tilt_times),
        )

    def fatigue_score(self):
        blinks, yawns, tilts = self.recent_counts()
        score = 0

        if self.eye_duration > 2:
            score += 40
        if self.eye_duration > 3:
            score += 30
        if yawns > 3:
            score += 20
        if blinks > 25:
            score += 10
        if tilts > 5:
            score += 20

        return min(score, 100)
