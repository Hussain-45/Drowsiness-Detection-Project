import pygame
import pyttsx3
import threading
from config import ALARM_PATH


class AlertSystem:

    def __init__(self):
        self.alarm_sound = None
        try:
            pygame.mixer.init()
            if ALARM_PATH.exists():
                self.alarm_sound = pygame.mixer.Sound(str(ALARM_PATH))
            else:
                print(f"Warning: Alarm file not found at {ALARM_PATH}")
        except Exception as e:
            print(f"Warning: Could not initialize pygame mixer: {e}")

    def alarm(self):
        try:
            if self.alarm_sound is not None:
                self.alarm_sound.play()
        except Exception as e:
            print(f"Warning: Could not play alarm: {e}")

    def _speak_worker(self, message):
        try:
            # Initialize pyttsx3 engine in the background thread for COM safety on Windows
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)
            engine.say(message)
            engine.runAndWait()
        except Exception as e:
            print(f"Warning: Text-to-speech failed: {e}")

    def speak(self, message):
        # Run speech asynchronously so it does not block the main video loop
        threading.Thread(target=self._speak_worker, args=(message,), daemon=True).start()

    def eyes_alert(self):
        self.alarm()
        self.speak("Warning. Eyes closed detected")

    def yawn_alert(self):
        self.alarm()
        self.speak("Yawning detected. Please stay alert")

    def head_tilt_alert(self):
        self.alarm()
        self.speak("Head tilt detected")

    def head_down_alert(self):
        self.alarm()
        self.speak("Driver looking down")

    def fatigue_alert(self):
        self.alarm()
        self.speak("Driver fatigue detected. Please take a break")
