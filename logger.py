import csv
from datetime import datetime
from config import LOG_FILE_PATH


def log_event(event, fatigue_score=0, ear=None):
    """Append an event row to logs.csv with timestamp, event name, fatigue score, and EAR."""
    file_exists = LOG_FILE_PATH.exists() and LOG_FILE_PATH.stat().st_size > 0
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ear_val = f"{ear:.4f}" if ear is not None else ""

    with open(LOG_FILE_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "event", "fatigue_score", "ear"])
        writer.writerow([timestamp, event, fatigue_score, ear_val])
