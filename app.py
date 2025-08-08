import cv2
import time
import threading
import openpyxl
from collections import defaultdict
from PIL import Image, ImageTk
import customtkinter as ctk
from tkinter import filedialog, Menu, messagebox
from ultralytics import YOLO

class YOLOApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 Detection App")
        self.root.geometry("1200x800")
        self.root.minsize(800, 600)

        self.running = False
        self.cap = None
        self.video_source = None
        self.out = None
        self.save_path = None

        self.crossed_ids = set()
        self.passed_counts = defaultdict(int)

        self.model = YOLO("best.pt")
        self.class_names = self.model.names

        # Example: Different calibration ratios for three vertical areas (top, middle, bottom)
        self.pixel_to_cm_ratios = {
            "top": 0.06,
            "middle": 0.05,
            "bottom": 0.04
        }

        self.create_menu()
        self.setup_ui()
        self.show_start_screen()

    def create_menu(self):
        menubar = Menu(self.root)

        file_menu = Menu(menubar, tearoff=0)
        file_menu.add_command(label="Start Webcam", command=self.use_webcam)
        file_menu.add_command(label="Open Video", command=self.use_video)
        file_menu.add_command(label="Save Webcam Output As...", command=self.select_save_path)
        file_menu.add_command(label="Export to Excel", command=self.export_to_excel)
        file_menu.add_separator()
        file_menu.add_command(label="Quit App", command=self.quit_app)
        menubar.add_cascade(label="File", menu=file_menu)

        controls_menu = Menu(menubar, tearoff=0)
        controls_menu.add_command(label="Stop Detection", command=self.stop)
        menubar.add_cascade(label="Controls", menu=controls_menu)

        self.root.config(menu=menubar)

    def setup_ui(self):
        self.frame = ctk.CTkFrame(self.root)
        self.frame.pack(fill="both", expand=True)

        self.frame.columnconfigure(0, weight=5)
        self.frame.columnconfigure(1, weight=1)
        self.frame.rowconfigure(0, weight=1)

        self.canvas = ctk.CTkLabel(self.frame, text="")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)

        self.count_label = ctk.CTkLabel(self.frame, text="", font=("Arial", 16),
                                    anchor="nw", justify="left", width=200)
        self.count_label.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)

        self.root.bind("<Escape>", lambda e: self.stop())

    def show_start_screen(self):
        self.canvas.configure(image=None, text="")
        self.canvas.image = None
        self.count_label.configure(text="")

        self.start_screen_frame = ctk.CTkFrame(self.canvas)
        self.start_screen_frame.place(relx=0.5, rely=0.5, anchor="center")

        title = ctk.CTkLabel(self.start_screen_frame, text="Welcome to YOLOv8 Detection App", font=("Arial", 24, "bold"))
        title.pack(pady=(0, 20))

        ctk.CTkButton(self.start_screen_frame, text="🎥 Start Webcam", width=200, command=self.use_webcam).pack(pady=10)
        ctk.CTkButton(self.start_screen_frame, text="📂 Open Video", width=200, command=self.use_video).pack(pady=10)
        ctk.CTkButton(self.start_screen_frame, text="📅 Set Save Path", width=200, command=self.select_save_path).pack(pady=10)
        ctk.CTkButton(self.start_screen_frame, text="📊 Export to Excel", width=200, command=self.export_to_excel).pack(pady=10)
        ctk.CTkButton(self.start_screen_frame, text="❌ Quit App", width=200, command=self.quit_app).pack(pady=10)

    def clear_start_screen(self):
        if hasattr(self, 'start_screen_frame'):
            self.start_screen_frame.destroy()

    def use_webcam(self):
        self.video_source = 0
        self.clear_start_screen()
        self.start_video()

    def use_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
        if path:
            self.video_source = path
            self.save_path = None
            self.clear_start_screen()
            self.start_video()

    def select_save_path(self):
        path = filedialog.asksaveasfilename(defaultextension=".mp4",
                                             filetypes=[("MP4 files", "*.mp4")],
                                             title="Save webcam output as...")
        if path:
            self.save_path = path

    def start_video(self):
        if self.running:
            self.stop()

        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            return

        if self.video_source == 0 and self.save_path:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.out = cv2.VideoWriter(self.save_path, fourcc, fps, (width, height))
        else:
            self.out = None

        self.running = True
        threading.Thread(target=self.process_video).start()

    def get_ratio_for_y(self, y):
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if y < height / 3:
            return self.pixel_to_cm_ratios["top"]
        elif y < 2 * height / 3:
            return self.pixel_to_cm_ratios["middle"]
        else:
            return self.pixel_to_cm_ratios["bottom"]

    def process_video(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        frame_delay = 1 / fps
        line_position = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 2)

        while self.running and self.cap.isOpened():
            start_time = time.time()
            ret, frame = self.cap.read()
            if not ret:
                break

            results = self.model.track(frame, persist=True)[0]
            counts = {name: 0 for name in self.class_names.values()}

            cv2.line(frame, (line_position, 0), (line_position, frame.shape[0]), (0, 0, 255), 2)

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                track_id = int(box.id[0]) if box.id is not None else None
                conf = float(box.conf[0])
                obj_name = self.class_names[cls_id]

                width_px = x2 - x1
                y_center = int((y1 + y2) / 2)
                ratio = self.get_ratio_for_y(y_center)
                estimated_width_cm = width_px * ratio

                label = f"{obj_name} {conf:.2f} | {estimated_width_cm:.1f} cm"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cx = int((x1 + x2) / 2)
                if track_id is not None:
                    if (track_id, obj_name) not in self.crossed_ids and cx > line_position:
                        self.crossed_ids.add((track_id, obj_name))
                        self.passed_counts[obj_name] += 1

                counts[obj_name] += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img = img.resize((self.canvas.winfo_width(), self.canvas.winfo_height()))
            imgtk = ImageTk.PhotoImage(img)
            self.canvas.configure(image=imgtk)
            self.canvas.image = imgtk

            count_text = ""
            for cls in self.class_names.values():
                live = counts[cls]
                total = self.passed_counts[cls]
                count_text += f"{cls}: {live} live | {total} passed\n"

            self.count_label.configure(text=count_text.strip())

            if self.out:
                self.out.write(frame)

            elapsed = time.time() - start_time
            time.sleep(max(0, frame_delay - elapsed))

        self.stop()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        if self.out:
            self.out.release()
        self.canvas.configure(image=None)
        self.canvas.image = None
        self.count_label.configure(text="")
        self.show_start_screen()

    def export_to_excel(self):
        if not self.passed_counts:
            messagebox.showinfo("Export", "No data to export yet.")
            return

        save_path = filedialog.asksaveasfilename(defaultextension=".xlsx",
                                                 filetypes=[("Excel files", "*.xlsx")],
                                                 title="Save Counts As...")
        if not save_path:
            return

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Object Counts"
        ws.append(["Object Class", "Passed Count"])

        for obj, count in self.passed_counts.items():
            ws.append([obj, count])

        try:
            wb.save(save_path)
            messagebox.showinfo("Success", f"Excel saved to:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save file:\n{str(e)}")

    def quit_app(self):
        self.stop()
        self.root.destroy()

if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    app = YOLOApp(root)
    root.mainloop()
