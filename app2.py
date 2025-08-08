import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from collections import deque

# === CONFIG ===
line_areas = [(100, 10), (200, 10), (300, 10), (400, 10)]  # (y, height)
min_width_px = 20  # Minimum width in pixels to consider as object
pixels_per_cm = 37.79  # ← UPDATE THIS using calibration step (e.g., 100 px = 10 cm → 10px/cm)

# Store previous widths for smoothing
history_len = 5
width_history = [deque(maxlen=history_len) for _ in range(len(line_areas))]

# === DETECTION ===
def get_smoothed_widths(mask, y, h, index):
    band = mask[y:y + h, :]
    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_width = 0
    best_box = None

    for cnt in contours:
        x, _, w, _ = cv2.boundingRect(cnt)
        if w > min_width_px:
            if w > max_width:
                max_width = w
                best_box = (x, x + w)

    if max_width > 0:
        width_history[index].append(max_width)
        smoothed = int(np.mean(width_history[index]))
        return best_box[0], best_box[1], smoothed
    else:
        return None, None, 0

# === GUI CLASS ===
class WidthDetectorApp:
    def __init__(self, window):
        self.window = window
        self.window.title("Accurate Width Detection (in cm)")
        self.cap = cv2.VideoCapture(0)

        self.canvas = tk.Label(window)
        self.canvas.pack()

        self.update_frame()
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        display = frame.copy()

        # === PREPROCESS ===
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 5)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        for idx, (y, h) in enumerate(line_areas):
            cv2.rectangle(display, (0, y), (frame.shape[1], y + h), (255, 0, 0), 1)
            left, right, smoothed_width = get_smoothed_widths(mask, y, h, idx)

            if smoothed_width > 0:
                real_width = round(smoothed_width / pixels_per_cm, 2)
                cv2.rectangle(display, (left, y), (right, y + h), (0, 255, 0), 2)
                cv2.putText(display, f'Width {idx + 1}: {real_width} cm', (left, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(display, f'No object at line {idx + 1}', (10, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Convert to Tkinter image
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.canvas.imgtk = imgtk
        self.canvas.configure(image=imgtk)

        self.window.after(10, self.update_frame)

    def on_close(self):
        self.cap.release()
        self.window.destroy()

# === RUN APP ===
if __name__ == "__main__":
    root = tk.Tk()
    app = WidthDetectorApp(root)
    root.mainloop()
