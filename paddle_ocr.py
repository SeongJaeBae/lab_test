"""
RealSense GUI Recorder
- pyrealsense2 를 이용해 RGB(+Depth) 스트림을 실시간으로 가시화
- 해상도/FPS를 GUI에서 선택 가능
- 녹화 시작/정지 버튼으로 컬러 영상을 mp4 파일로 저장 (옵션으로 .bag 저장도 지원)

필요 패키지:
    pip install pyrealsense2 opencv-python pillow numpy

실행:
    python realsense_recorder_gui.py
"""

import os
import time
import threading
import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import cv2
from PIL import Image, ImageTk

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None


# -----------------------------
# 지원 해상도 / FPS 옵션
# (RealSense 모델에 따라 지원되지 않는 조합이 있을 수 있습니다)
# -----------------------------
RESOLUTION_OPTIONS = [
    "1920x1080",
    "1280x720",
    "848x480",
    "640x480",
    "640x360",
    "424x240",
]
FPS_OPTIONS = ["30", "15", "6"]


class RealSenseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RealSense Live Viewer & Recorder")
        self.root.geometry("1000x750")
        self.root.resizable(False, False)

        # 상태 변수
        self.pipeline = None
        self.config = None
        self.streaming = False
        self.recording = False
        self.video_writer = None
        self.depth_colorizer = rs.colorizer() if rs else None
        self.stream_thread = None
        self.stop_event = threading.Event()
        self.record_lock = threading.Lock()
        self.frame_count = 0
        self.start_time = None

        # OCR 관련 상태
        self.ocr_engine = None
        self.ocr_enabled = False
        self.ocr_busy = False
        self.latest_color_frame = None  # OCR 스레드가 참조할 최신 컬러 프레임
        self.latest_ocr_results = []    # [(box(4점), text, score), ...]
        self.ocr_lock = threading.Lock()
        self.ocr_thread = None
        self.ocr_stop_event = threading.Event()

        self._build_ui()

        if rs is None:
            messagebox.showerror(
                "Error",
                "pyrealsense2 library not found.\n"
                "Please install it with: pip install pyrealsense2",
            )

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # -----------------------------
    # UI 구성
    # -----------------------------
    def _build_ui(self):
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # 해상도 선택
        ttk.Label(control_frame, text="Resolution:").grid(row=0, column=0, padx=5, sticky="w")
        self.resolution_var = tk.StringVar(value="640x480")
        self.resolution_combo = ttk.Combobox(
            control_frame, textvariable=self.resolution_var,
            values=RESOLUTION_OPTIONS, state="readonly", width=12
        )
        self.resolution_combo.grid(row=0, column=1, padx=5)

        # FPS 선택
        ttk.Label(control_frame, text="FPS:").grid(row=0, column=2, padx=5, sticky="w")
        self.fps_var = tk.StringVar(value="30")
        self.fps_combo = ttk.Combobox(
            control_frame, textvariable=self.fps_var,
            values=FPS_OPTIONS, state="readonly", width=6
        )
        self.fps_combo.grid(row=0, column=3, padx=5)

        # Depth 스트림 표시 여부
        self.show_depth_var = tk.BooleanVar(value=True)
        self.depth_check = ttk.Checkbutton(
            control_frame, text="Show Depth Stream", variable=self.show_depth_var
        )
        self.depth_check.grid(row=0, column=4, padx=15)

        # 스트림 시작/정지 버튼
        self.start_btn = ttk.Button(control_frame, text="Start Stream", command=self.start_stream)
        self.start_btn.grid(row=0, column=5, padx=5)

        self.stop_btn = ttk.Button(control_frame, text="Stop Stream", command=self.stop_stream, state="disabled")
        self.stop_btn.grid(row=0, column=6, padx=5)

        # 두번째 줄: 저장 경로 + 녹화 버튼
        save_frame = ttk.Frame(self.root, padding=(10, 0))
        save_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(save_frame, text="Save Folder:").grid(row=0, column=0, padx=5, sticky="w")
        self.save_dir_var = tk.StringVar(value=os.path.join(os.getcwd(), "recordings"))
        self.save_dir_entry = ttk.Entry(save_frame, textvariable=self.save_dir_var, width=50)
        self.save_dir_entry.grid(row=0, column=1, padx=5)

        self.browse_btn = ttk.Button(save_frame, text="Browse", command=self.browse_folder)
        self.browse_btn.grid(row=0, column=2, padx=5)

        self.record_btn = ttk.Button(
            save_frame, text="● Start Recording", command=self.toggle_recording, state="disabled"
        )
        self.record_btn.grid(row=0, column=3, padx=15)

        self.ocr_btn = ttk.Button(
            save_frame, text="Start OCR", command=self.toggle_ocr, state="disabled"
        )
        self.ocr_btn.grid(row=0, column=4, padx=5)

        # 상태 표시줄
        self.status_var = tk.StringVar(value="Idle")
        self.status_label = ttk.Label(self.root, textvariable=self.status_var, foreground="blue")
        self.status_label.pack(side=tk.TOP, anchor="w", padx=12, pady=(5, 0))

        # 영상 표시 영역 (컬러 + 뎁스 좌우 배치)
        video_frame = ttk.Frame(self.root, padding=10)
        video_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.color_label = ttk.Label(video_frame, text="Color Stream", anchor="center")
        self.color_label.grid(row=0, column=0, padx=5)

        self.depth_label = ttk.Label(video_frame, text="Depth Stream", anchor="center")
        self.depth_label.grid(row=0, column=1, padx=5)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.save_dir_var.set(folder)

    # -----------------------------
    # 스트림 시작 / 정지
    # -----------------------------
    def start_stream(self):
        if rs is None:
            messagebox.showerror("Error", "pyrealsense2 library is not installed.")
            return

        if self.streaming:
            return

        res_str = self.resolution_var.get()
        try:
            width, height = map(int, res_str.split("x"))
            fps = int(self.fps_var.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid resolution/FPS value.")
            return

        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            if self.show_depth_var.get():
                self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

            self.pipeline.start(self.config)
        except Exception as e:
            messagebox.showerror(
                "Failed to start stream",
                f"This resolution/FPS combination may not be supported by your camera.\n\nError: {e}",
            )
            self.pipeline = None
            return

        self.streaming = True
        self.stop_event.clear()
        self.width, self.height, self.fps = width, height, fps

        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.record_btn.config(state="normal")
        self.ocr_btn.config(state="normal")
        self.resolution_combo.config(state="disabled")
        self.fps_combo.config(state="disabled")
        self.depth_check.config(state="disabled")
        self.status_var.set(f"Streaming... ({width}x{height} @ {fps}fps)")

    def stop_stream(self):
        if not self.streaming:
            return

        if self.recording:
            self.toggle_recording()  # 녹화 중이면 먼저 정지

        if self.ocr_enabled:
            self.toggle_ocr()  # OCR 중이면 먼저 정지

        self.stop_event.set()
        self.streaming = False

        if self.stream_thread is not None:
            self.stream_thread.join(timeout=2)

        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None

        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.record_btn.config(state="disabled")
        self.ocr_btn.config(state="disabled")
        self.resolution_combo.config(state="readonly")
        self.fps_combo.config(state="readonly")
        self.depth_check.config(state="normal")
        self.status_var.set("Stopped")

        self.color_label.config(image="", text="Color Stream")
        self.depth_label.config(image="", text="Depth Stream")

    # -----------------------------
    # 녹화 시작 / 정지
    # -----------------------------
    def toggle_recording(self):
        if not self.recording:
            save_dir = self.save_dir_var.get().strip()
            if not save_dir:
                messagebox.showerror("Error", "Please specify a save folder.")
                return
            os.makedirs(save_dir, exist_ok=True)

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(save_dir, f"realsense_{timestamp}.mp4")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            with self.record_lock:
                self.video_writer = cv2.VideoWriter(
                    filename, fourcc, self.fps, (self.width, self.height)
                )
                if not self.video_writer.isOpened():
                    messagebox.showerror("Error", "Could not create the video file.")
                    self.video_writer = None
                    return
                self.recording = True
                self.frame_count = 0
                self.start_time = time.time()

            self.record_btn.config(text="■ Stop Recording")
            self.status_var.set(f"Recording... -> {filename}")
            self.current_filename = filename
        else:
            with self.record_lock:
                self.recording = False
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None

            elapsed = time.time() - self.start_time if self.start_time else 0
            self.record_btn.config(text="● Start Recording")
            self.status_var.set(
                f"Recording finished: {getattr(self, 'current_filename', '')} "
                f"({self.frame_count} frames, {elapsed:.1f}s)"
            )

    # -----------------------------
    # OCR 시작 / 정지
    # -----------------------------
    def toggle_ocr(self):
        if PaddleOCR is None:
            messagebox.showerror(
                "Error",
                "paddleocr library not found.\n"
                "Please install it with: pip install paddleocr paddlepaddle",
            )
            return

        if not self.ocr_enabled:
            self.status_var.set("Loading OCR model... (first time may take a while)")
            self.ocr_btn.config(state="disabled")

            self.ocr_enabled = True
            self.ocr_stop_event.clear()
            # 모델 생성과 추론 호출을 반드시 "같은 스레드"에서 수행해야 한다.
            # PaddlePaddle의 C++ predictor는 thread-safe하지 않아서,
            # 생성한 스레드와 다른 스레드에서 호출하면 세그폴트가 날 수 있다.
            self.ocr_thread = threading.Thread(target=self._ocr_loop, daemon=True)
            self.ocr_thread.start()
        else:
            self.ocr_enabled = False
            self.ocr_stop_event.set()
            if self.ocr_thread is not None:
                self.ocr_thread.join(timeout=5)

            with self.ocr_lock:
                self.latest_ocr_results = []

            self.ocr_btn.config(text="Start OCR")
            self.status_var.set("OCR stopped")

    def _ocr_loop(self):
        """OCR 모델 생성 + 추론을 전부 이 스레드 안에서 수행한다.
        PaddleOCR은 비교적 느리므로 매 프레임이 아니라
        가능한 한 빠르게 반복하면서 항상 '가장 최신' 프레임만 처리한다."""
        try:
            self.ocr_engine = PaddleOCR(use_textline_orientation=True, lang="korean")
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("OCR init failed", str(e)))
            self.root.after(0, lambda: self.ocr_btn.config(state="normal"))
            self.ocr_enabled = False
            return

        self.root.after(0, lambda: self.ocr_btn.config(text="■ Stop OCR", state="normal"))
        self.root.after(0, lambda: self.status_var.set("OCR running..."))

        while not self.ocr_stop_event.is_set():
            frame = None
            with self.ocr_lock:
                if self.latest_color_frame is not None:
                    frame = self.latest_color_frame.copy()

            if frame is None:
                time.sleep(0.05)
                continue

            try:
                result = self.ocr_engine.predict(frame)
            except Exception as e:
                print(f"[OCR] inference error: {e}")
                time.sleep(0.1)
                continue

            parsed = []
            if result:
                # PaddleOCR 3.x predict() 결과는 OCRResult 객체(혹은 그 리스트)이며
                # 각 결과는 dict-like 로 rec_texts/rec_scores/rec_polys 키를 가진다.
                for res in result:
                    try:
                        texts = res["rec_texts"]
                        scores = res["rec_scores"]
                        polys = res["rec_polys"]
                    except (KeyError, TypeError):
                        continue
                    for box, text, score in zip(polys, texts, scores):
                        parsed.append((box, text, score))

            with self.ocr_lock:
                self.latest_ocr_results = parsed

    def _get_korean_font(self, size=16):
        if getattr(self, "_korean_font_cache", None) is not None:
            return self._korean_font_cache
        from PIL import ImageFont
        candidates = [
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]
        font = None
        for path in candidates:
            if os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except Exception:
                    continue
        if font is None:
            font = ImageFont.load_default()
        self._korean_font_cache = font
        return font

    def _draw_ocr_overlay(self, image_bgr, scale_x, scale_y):
        """원본 해상도 기준 OCR box 좌표를 화면 표시용 축소 이미지에 맞춰 그려준다.
        한글 텍스트는 cv2.putText가 지원하지 않으므로 PIL로 그린다."""
        with self.ocr_lock:
            results = list(self.latest_ocr_results)

        if not results:
            return image_bgr

        # 박스(사각형)는 OpenCV로 먼저 그림
        boxes_px = []
        for box, text, score in results:
            pts = np.array(
                [[int(p[0] * scale_x), int(p[1] * scale_y)] for p in box],
                dtype=np.int32,
            )
            cv2.polylines(image_bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            boxes_px.append((pts, text, score))

        # 텍스트는 PIL로 그려서 한글 깨짐 방지
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(pil_img)
        font = self._get_korean_font(16)

        for pts, text, score in boxes_px:
            x, y = pts[0][0], max(pts[0][1] - 18, 0)
            label = f"{text} ({score:.2f})"
            draw.text((x, y), label, font=font, fill=(0, 255, 0))

        result_rgb = np.array(pil_img)
        return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    # -----------------------------
    def _stream_loop(self):
        while not self.stop_event.is_set():
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=2000)
            except Exception:
                continue

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())

            if self.ocr_enabled:
                with self.ocr_lock:
                    self.latest_color_frame = color_image.copy()

            depth_image_colored = None
            if self.show_depth_var.get():
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth_colored = self.depth_colorizer.colorize(depth_frame)
                    depth_image_colored = np.asanyarray(depth_colored.get_data())

            # 녹화
            with self.record_lock:
                if self.recording and self.video_writer is not None:
                    self.video_writer.write(color_image)
                    self.frame_count += 1

            # GUI 업데이트는 메인 스레드에서 처리
            self.root.after(0, self._update_frames, color_image, depth_image_colored)

        # 루프 종료

    def _update_frames(self, color_bgr, depth_bgr):
        display_w, display_h = 480, 360

        color_resized = cv2.resize(color_bgr, (display_w, display_h))

        if self.ocr_enabled:
            orig_h, orig_w = color_bgr.shape[:2]
            scale_x = display_w / orig_w
            scale_y = display_h / orig_h
            color_resized = self._draw_ocr_overlay(color_resized, scale_x, scale_y)

        color_rgb = cv2.cvtColor(color_resized, cv2.COLOR_BGR2RGB)
        color_img = ImageTk.PhotoImage(Image.fromarray(color_rgb))
        self.color_label.imgtk = color_img
        self.color_label.config(image=color_img, text="")

        if depth_bgr is not None:
            depth_resized = cv2.resize(depth_bgr, (display_w, display_h))
            depth_rgb = cv2.cvtColor(depth_resized, cv2.COLOR_BGR2RGB)
            depth_img = ImageTk.PhotoImage(Image.fromarray(depth_rgb))
            self.depth_label.imgtk = depth_img
            self.depth_label.config(image=depth_img, text="")
        else:
            self.depth_label.config(image="", text="Depth stream disabled")

    def on_close(self):
        if self.ocr_enabled:
            self.toggle_ocr()
        if self.streaming:
            self.stop_stream()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = RealSenseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()