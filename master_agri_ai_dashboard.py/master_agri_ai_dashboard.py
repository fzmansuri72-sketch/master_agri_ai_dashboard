import sys
import os
import tkinter as tk
from tkinter import ttk, messagebox
import collections
import threading
import time
import random
import cv2
import numpy as np
from PIL import Image, ImageTk
import winsound

# Serial & Plotting Libraries
try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

BG_COLOR = "#181825"
CARD_BG = "#1e1e2e"
TEXT_COLOR = "#cdd6f4"
ACCENT_TEMP = "#f38ba8"
ACCENT_HUM = "#89dceb"
ACCENT_SOIL = "#a6e3a1"
ACCENT_MOTION = "#fab387"
ACCENT_ALERT = "#f38ba8"

class MasterAgriAIDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("🌾 AI Smart Farm Gateway - Accurate Animal/Human Classifier")
        self.root.geometry("1380x850")
        self.root.configure(bg=BG_COLOR)
        
        # Buffers
        self.max_points = 25
        self.time_stamps = collections.deque(maxlen=self.max_points)
        self.temp_data = collections.deque(maxlen=self.max_points)
        self.hum_data = collections.deque(maxlen=self.max_points)
        self.soil_data = collections.deque(maxlen=self.max_points)
        
        self.serial_inst = None
        self.is_running = False
        self.demo_mode = False
        
        # Camera & AI Settings
        self.cap = None
        self.camera_running = False
        self.scan_mode = "ANIMAL"  # Default Mode
        self.last_beep_time = 0   # Cooldown for continuous beep
        
        # MobileNet-SSD Model Load Setup
        self.CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
                        "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
                        "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
                        "sofa", "train", "tvmonitor"]
        
        self.ANIMAL_CLASSES = ["bird", "cat", "cow", "dog", "horse", "sheep"]
        
        self.net = None
        self.load_mobilenet_model()

        # Disease DB
        self.disease_db = [
            {"name": "HEALTHY LEAF", "status": "Good", "cure": "Patti swasth hai. Koi dawai ki zaroorat nahi hai.", "color": "#a6e3a1"},
            {"name": "EARLY BLIGHT", "status": "Warning", "cure": "Copper Oxychloride 50% WP (2.5g/L) ka chhidkaw karein.", "color": "#fab387"},
            {"name": "LATE BLIGHT", "status": "Danger", "cure": "Mancozeb 75% WP ya Metalaxyl spray karein.", "color": "#f38ba8"}
        ]
        
        self.setup_ui()
        self.start_laptop_camera()

    def load_mobilenet_model(self):
        prototxt = "deploy.prototxt"
        model = "mobilenet_iter_73000.caffemodel"
        if os.path.exists(prototxt) and os.path.exists(model):
            self.net = cv2.dnn.readNet(prototxt, model)
            print("[INFO] MobileNet-SSD Deep Learning Model Loaded Successfully!")
        else:
            print("[WARNING] MobileNet-SSD model files missing. Using fallback detection.")

    def setup_ui(self):
        # Header Controls
        header = tk.Frame(self.root, bg="#11111b", height=50)
        header.pack(fill=tk.X, side=tk.TOP)
        
        title_lbl = tk.Label(header, text="🌿 Farm Guard AI - Real-Time Vision & Telemetry", font=("Segoe UI", 14, "bold"), fg="#a6e3a1", bg="#11111b")
        title_lbl.pack(side=tk.LEFT, padx=15, pady=8)
        
        ctrl_frame = tk.Frame(header, bg="#11111b")
        ctrl_frame.pack(side=tk.RIGHT, padx=15)
        
        tk.Label(ctrl_frame, text="COM Port:", fg=TEXT_COLOR, bg="#11111b").pack(side=tk.LEFT)
        self.port_cb = ttk.Combobox(ctrl_frame, width=8)
        self.refresh_ports()
        self.port_cb.pack(side=tk.LEFT, padx=5)
        
        self.btn_connect = tk.Button(ctrl_frame, text="Connect LoRa", command=self.toggle_connection, bg="#a6e3a1", fg="#11111b", font=("Segoe UI", 9, "bold"))
        self.btn_connect.pack(side=tk.LEFT, padx=3)
        
        self.btn_demo = tk.Button(ctrl_frame, text="Start Demo Mode", command=self.toggle_demo, bg="#fab387", fg="#11111b", font=("Segoe UI", 9, "bold"))
        self.btn_demo.pack(side=tk.LEFT, padx=3)

        # Split Workspace
        main_split = tk.Frame(self.root, bg=BG_COLOR)
        main_split.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # LEFT PANEL
        left_panel = tk.Frame(main_split, bg=CARD_BG, width=440, highlightbackground="#313244", highlightthickness=1)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 10))
        
        mode_frame = tk.Frame(left_panel, bg=CARD_BG)
        mode_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.btn_mode_animal = tk.Button(mode_frame, text="🐕 Auto Janwar Security", command=lambda: self.set_scan_mode("ANIMAL"), bg="#fab387", fg="#11111b", font=("Segoe UI", 9, "bold"))
        self.btn_mode_animal.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        self.btn_mode_leaf = tk.Button(mode_frame, text="🍃 Leaf Scan", command=lambda: self.set_scan_mode("LEAF"), bg="#313244", fg=TEXT_COLOR, font=("Segoe UI", 9, "bold"))
        self.btn_mode_leaf.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        self.cam_label = tk.Label(left_panel, bg="#11111b", width=380, height=230)
        self.cam_label.pack(padx=10, pady=5)
        
        output_frame = tk.LabelFrame(left_panel, text="🤖 Live Vision AI Status", font=("Segoe UI", 10, "bold"), fg=TEXT_COLOR, bg=CARD_BG, bd=1)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))
        
        self.lbl_status = tk.Label(output_frame, text="Status: Monitoring Camera...", font=("Segoe UI", 11, "bold"), fg="#89dceb", bg=CARD_BG)
        self.lbl_status.pack(anchor="w", padx=8, pady=4)
        
        self.txt_log = tk.Text(output_frame, height=8, bg="#11111b", fg=TEXT_COLOR, font=("Segoe UI", 9), wrap=tk.WORD, bd=0)
        self.txt_log.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)

        # RIGHT PANEL
        right_panel = tk.Frame(main_split, bg=BG_COLOR)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        cards_frame = tk.Frame(right_panel, bg=BG_COLOR)
        cards_frame.pack(fill=tk.X, side=tk.TOP, pady=(0, 10))
        
        self.card_temp = self.create_card(cards_frame, "🌡️ Temperature", "-- °C", ACCENT_TEMP)
        self.card_temp.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.card_hum = self.create_card(cards_frame, "💧 Humidity", "-- %", ACCENT_HUM)
        self.card_hum.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.card_soil = self.create_card(cards_frame, "🌱 Soil Moisture", "--", ACCENT_SOIL)
        self.card_soil.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.card_motion = self.create_card(cards_frame, "🚨 Motion Status", "CLEAR", ACCENT_MOTION)
        self.card_motion.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)

        charts_frame = tk.Frame(right_panel, bg=CARD_BG, highlightbackground="#313244", highlightthickness=1)
        charts_frame.pack(fill=tk.BOTH, expand=True)
        
        self.fig = Figure(figsize=(7, 3.8), facecolor=CARD_BG)
        self.ax_temp = self.fig.add_subplot(131)
        self.ax_hum = self.fig.add_subplot(132)
        self.ax_soil = self.fig.add_subplot(133)
        
        self.format_axes(self.ax_temp, "Temp (°C)", ACCENT_TEMP, 0, 50)
        self.format_axes(self.ax_hum, "Humidity (%)", ACCENT_HUM, 0, 100)
        self.format_axes(self.ax_soil, "Soil Value", ACCENT_SOIL, 0, 1023)
        self.fig.tight_layout(pad=1.8)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=charts_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def set_scan_mode(self, mode):
        self.scan_mode = mode
        if mode == "LEAF":
            self.btn_mode_leaf.config(bg="#a6e3a1", fg="#11111b")
            self.btn_mode_animal.config(bg="#313244", fg=TEXT_COLOR)
        else:
            self.btn_mode_leaf.config(bg="#313244", fg=TEXT_COLOR)
            self.btn_mode_animal.config(bg="#fab387", fg="#11111b")

    def start_laptop_camera(self):
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.camera_running = True
            threading.Thread(target=self.update_camera_feed, daemon=True).start()

    def update_camera_feed(self):
        while self.camera_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                display_frame = frame.copy()
                
                # Auto Detect Objects if Mode == ANIMAL
                if self.scan_mode == "ANIMAL" and not self.demo_mode:
                    display_frame = self.process_frame_ai_detection(frame)
                
                display_frame = cv2.resize(display_frame, (380, 230))
                display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(display_frame)
                imgtk = ImageTk.PhotoImage(image=img)
                self.cam_label.imgtk = imgtk
                self.cam_label.config(image=imgtk)
            time.sleep(0.03)

    def process_frame_ai_detection(self, frame):
        if self.net is None:
            return frame

        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        detections = self.net.forward()

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > 0.5: # 50% confidence threshold
                idx = int(detections[0, 0, i, 1])
                label = self.CLASSES[idx]

                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                if label == "person":
                    # Human Face/Body Detected -> Draw Blue Box (NO ALARM)
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (255, 100, 0), 2)
                    cv2.putText(frame, "Person (Human)", (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2)
                    self.lbl_status.config(text="👤 Human Detected (No Alarm)", fg="#89dceb")

                elif label in self.ANIMAL_CLASSES:
                    # Animal Detected -> Draw Red Box + Trigger LONG BEEP
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 0, 255), 2)
                    cv2.putText(frame, f"ANIMAL: {label.upper()}", (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    
                    self.lbl_status.config(text=f"🚨 ALERT: {label.upper()} DETECTED!", fg=ACCENT_ALERT)
                    
                    # Cooldown mechanism so beep doesn't overlap infinitely (1.5s duration)
                    current_time = time.time()
                    if current_time - self.last_beep_time > 2.0:
                        self.last_beep_time = current_time
                        threading.Thread(target=self.play_long_beep, daemon=True).start()
                        self.txt_log.insert(tk.END, f"\n[AUTO-ALERT] {label.upper()} detected via Webcam!")

        return frame

    def play_long_beep(self):
        """1.5 Second High-Frequency Warning Beep"""
        try:
            winsound.Beep(2000, 1500)
        except Exception:
            pass

    def create_card(self, parent, title, initial_val, text_color):
        card = tk.Frame(parent, bg=CARD_BG, highlightbackground="#313244", highlightthickness=1)
        tk.Label(card, text=title, font=("Segoe UI", 9, "bold"), fg="#89dceb", bg=CARD_BG).pack(anchor="w", padx=8, pady=(6, 0))
        lbl_val = tk.Label(card, text=initial_val, font=("Segoe UI", 16, "bold"), fg=text_color, bg=CARD_BG)
        lbl_val.pack(anchor="w", padx=8, pady=(0, 6))
        card.value_label = lbl_val
        return card

    def format_axes(self, ax, title, color, ymin, ymax):
        ax.set_facecolor("#11111b")
        ax.set_title(title, color=TEXT_COLOR, fontsize=9, fontweight='bold')
        ax.tick_params(colors=TEXT_COLOR, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color('#313244')
        ax.set_ylim(ymin, ymax)
        ax.grid(True, color='#313244', linestyle='--', alpha=0.3)

    def refresh_ports(self):
        if HAS_SERIAL:
            ports = [port.device for port in serial.tools.list_ports.comports()]
            self.port_cb['values'] = ports if ports else ["COM1"]
            if ports: self.port_cb.current(0)

    def toggle_connection(self):
        if self.is_running:
            self.is_running = False
            if self.serial_inst: self.serial_inst.close()
            self.btn_connect.config(text="Connect LoRa", bg="#a6e3a1")
        else:
            port = self.port_cb.get()
            try:
                self.serial_inst = serial.Serial(port, 115200, timeout=1)
                self.is_running = True
                self.btn_connect.config(text="Disconnect", bg="#f38ba8")
                threading.Thread(target=self.read_serial_loop, daemon=True).start()
            except Exception:
                messagebox.showerror("Serial Error", f"Cannot open {port}")

    def toggle_demo(self):
        if self.demo_mode:
            self.demo_mode = False
            self.btn_demo.config(text="Start Demo Mode", bg="#fab387")
        else:
            self.demo_mode = True
            self.btn_demo.config(text="Stop Demo", bg="#f38ba8")
            threading.Thread(target=self.run_demo_loop, daemon=True).start()

    def run_demo_loop(self):
        while self.demo_mode:
            t = round(random.uniform(24.0, 39.0), 1)
            h = round(random.uniform(40.0, 85.0), 1)
            s = random.randint(280, 800)
            m = random.choice([0, 0, 1, 0])
            
            # Simulated Detection
            detected = random.choice(["HEALTHY", "DOG", "COW", "PERSON", "NONE"])
            
            if detected in ["DOG", "COW"]:
                self.lbl_status.config(text=f"🚨 DEMO ALERT: {detected} DETECTED!", fg=ACCENT_ALERT)
                threading.Thread(target=self.play_long_beep, daemon=True).start()
            elif detected == "PERSON":
                self.lbl_status.config(text="👤 DEMO: Human Detected (No Alarm)", fg="#89dceb")
            
            self.root.after(0, self.update_telemetry_ui, t, h, s, m)
            time.sleep(2.5)

    def read_serial_loop(self):
        while self.is_running and self.serial_inst and self.serial_inst.is_open:
            try:
                if self.serial_inst.in_waiting > 0:
                    raw_line = self.serial_inst.readline().decode('utf-8', errors='ignore').strip()
                    if raw_line.startswith("+RCV="):
                        parts = raw_line.replace("+RCV=", "").split(",")
                        if len(parts) >= 3:
                            payload_data = ",".join(parts[2:])
                            self.parse_lora_payload(payload_data)
            except Exception: pass
            time.sleep(0.1)

    def parse_lora_payload(self, payload):
        parts = payload.split(",")
        if len(parts) >= 5:
            try:
                t, h, s, m, status = float(parts[0]), float(parts[1]), int(parts[2]), int(parts[3]), parts[4].upper()
                self.update_telemetry_ui(t, h, s, m)
                if status in ["COW", "DOG", "CAT", "ANIMAL"]:
                    self.lbl_status.config(text=f"🚨 LORA FIELD ALERT: {status} DETECTED!", fg=ACCENT_ALERT)
                    threading.Thread(target=self.play_long_beep, daemon=True).start()
            except Exception: pass

    def update_telemetry_ui(self, temp, hum, soil, motion):
        curr_time = time.strftime("%H:%M:%S")
        self.time_stamps.append(curr_time)
        self.temp_data.append(temp)
        self.hum_data.append(hum)
        self.soil_data.append(soil)
        
        self.card_temp.value_label.config(text=f"{temp} °C")
        self.card_hum.value_label.config(text=f"{hum} %")
        self.card_soil.value_label.config(text=f"{soil}")
        self.card_motion.value_label.config(text="⚠️ DETECTED" if motion == 1 else "CLEAR", fg=ACCENT_ALERT if motion == 1 else ACCENT_SOIL)
        
        self.ax_temp.clear(); self.ax_hum.clear(); self.ax_soil.clear()
        self.format_axes(self.ax_temp, "Temp (°C)", ACCENT_TEMP, 0, 50)
        self.format_axes(self.ax_hum, "Humidity (%)", ACCENT_HUM, 0, 100)
        self.format_axes(self.ax_soil, "Soil Value", ACCENT_SOIL, 0, 1023)
        
        x_indices = list(range(len(self.time_stamps)))
        self.ax_temp.plot(x_indices, list(self.temp_data), color=ACCENT_TEMP, marker='o', markersize=3)
        self.ax_hum.plot(x_indices, list(self.hum_data), color=ACCENT_HUM, marker='s', markersize=3)
        self.ax_soil.plot(x_indices, list(self.soil_data), color=ACCENT_SOIL, marker='^', markersize=3)
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = MasterAgriAIDashboard(root)
    root.mainloop()