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
import json
import time
import queue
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
# ZED 레코더와 동일하게, 실제 장치가 지원하지 않는 조합이라도 우선 선택은
# 가능하게 해두고, 스트림 시작 시점에 연결된 장치가 실제로 지원하는 조합 중
# 가장 가까운 값으로 자동 조정한다 (아래 _list_stream_profiles / 참고).
# -----------------------------
RESOLUTION_OPTIONS = [
    "1920x1080",
    "1280x720",
    "960x540",
    "848x480",
    "640x480",
    "640x360",
    "480x270",
    "424x240",
    "320x240",
    "320x180",
]
FPS_OPTIONS = ["90", "60", "30", "15", "6"]


class RealSenseApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RealSense 실시간 가시화 & 녹화")
        self.root.geometry("1500x820")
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

        # 노출(Exposure) 제어 상태
        self.color_sensor = None
        self.auto_exposure_var = tk.BooleanVar(value=True)
        self.exposure_var = tk.DoubleVar(value=166)
        self._updating_exposure_ui = False

        # 녹화 config 저장 상태 (논문 데이터 재현성을 위해 녹화 설정을 json으로 기록)
        self.recording_config = None
        self.recording_config_path = None

        # OCR 관련 상태 (버튼 클릭 시점의 프레임 1장만 캡처해서 처리)
        self.ocr_engine = None
        self.ocr_busy = False
        self.latest_color_frame = None  # 스트림 루프가 갱신하는 최신 컬러 프레임
        self.frame_lock = threading.Lock()
        # OCR 모델 생성/추론은 반드시 "같은 스레드"에서만 수행해야 하므로
        # 전용 워커 스레드 하나가 큐를 통해 요청을 순차 처리한다.
        self.ocr_request_queue = queue.Queue()
        self.ocr_worker_thread = threading.Thread(target=self._ocr_worker_loop, daemon=True)
        self.ocr_worker_thread.start()

        self._build_ui()

        if rs is None:
            messagebox.showerror(
                "오류",
                "pyrealsense2 라이브러리를 찾을 수 없습니다.\n"
                "pip install pyrealsense2 로 설치해주세요.",
            )

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # -----------------------------
    # UI 구성
    # -----------------------------
    def _build_ui(self):
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # 해상도 선택
        ttk.Label(control_frame, text="해상도:").grid(row=0, column=0, padx=5, sticky="w")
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
            control_frame, text="Depth 스트림 표시", variable=self.show_depth_var
        )
        self.depth_check.grid(row=0, column=4, padx=15)

        # 스트림 시작/정지 버튼
        self.start_btn = ttk.Button(control_frame, text="스트림 시작", command=self.start_stream)
        self.start_btn.grid(row=0, column=5, padx=5)

        self.stop_btn = ttk.Button(control_frame, text="스트림 정지", command=self.stop_stream, state="disabled")
        self.stop_btn.grid(row=0, column=6, padx=5)

        # 노출 제어 (Auto Exposure on/off + 수동 조절)
        self.auto_exposure_check = ttk.Checkbutton(
            control_frame, text="자동 노출(AE)", variable=self.auto_exposure_var,
            command=self.on_auto_exposure_toggle, state="disabled"
        )
        self.auto_exposure_check.grid(row=1, column=0, padx=5, pady=(8, 0), sticky="w")

        ttk.Label(control_frame, text="수동 노출:").grid(row=1, column=1, padx=5, pady=(8, 0), sticky="w")
        self.exposure_scale = ttk.Scale(
            control_frame, from_=1, to=10000, orient=tk.HORIZONTAL,
            variable=self.exposure_var, command=self.on_exposure_change,
            length=220, state="disabled"
        )
        self.exposure_scale.grid(row=1, column=2, columnspan=3, padx=5, pady=(8, 0), sticky="ew")

        self.exposure_value_label = ttk.Label(control_frame, text="-")
        self.exposure_value_label.grid(row=1, column=5, padx=5, pady=(8, 0), sticky="w")

        exposure_btn_frame = ttk.Frame(control_frame)
        exposure_btn_frame.grid(row=1, column=6, padx=5, pady=(8, 0), sticky="w")
        self.exposure_nudge_buttons = []
        for label, delta in [("-10", -10), ("-1", -1), ("+1", 1), ("+10", 10)]:
            btn = ttk.Button(
                exposure_btn_frame, text=label, width=4, state="disabled",
                command=lambda d=delta: self.nudge_exposure(d)
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.exposure_nudge_buttons.append(btn)

        # 두번째 줄: 저장 경로 + 녹화 버튼
        save_frame = ttk.Frame(self.root, padding=(10, 0))
        save_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(save_frame, text="저장 폴더:").grid(row=0, column=0, padx=5, sticky="w")
        self.save_dir_var = tk.StringVar(value=os.path.join(os.getcwd(), "recordings"))
        self.save_dir_entry = ttk.Entry(save_frame, textvariable=self.save_dir_var, width=50)
        self.save_dir_entry.grid(row=0, column=1, padx=5)

        self.browse_btn = ttk.Button(save_frame, text="폴더 선택", command=self.browse_folder)
        self.browse_btn.grid(row=0, column=2, padx=5)

        self.record_btn = ttk.Button(
            save_frame, text="● 녹화 시작", command=self.toggle_recording, state="disabled"
        )
        self.record_btn.grid(row=0, column=3, padx=15)

        self.ocr_btn = ttk.Button(
            save_frame, text="OCR 캡처", command=self.capture_ocr, state="disabled"
        )
        self.ocr_btn.grid(row=0, column=4, padx=5)

        # 상태 표시줄
        self.status_var = tk.StringVar(value="대기 중")
        self.status_label = ttk.Label(self.root, textvariable=self.status_var, foreground="blue")
        self.status_label.pack(side=tk.TOP, anchor="w", padx=12, pady=(5, 0))

        # 영상 표시 영역 (컬러 + 뎁스 좌우 배치)
        video_frame = ttk.Frame(self.root, padding=10)
        video_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.color_label = ttk.Label(video_frame, text="컬러 스트림", anchor="center")
        self.color_label.grid(row=0, column=0, padx=5)

        self.depth_label = ttk.Label(video_frame, text="Depth 스트림", anchor="center")
        self.depth_label.grid(row=0, column=1, padx=5)

        # OCR 결과 패널 (캡처한 스냅샷 이미지 + 인식된 텍스트 목록)
        ocr_frame = ttk.Frame(video_frame)
        ocr_frame.grid(row=0, column=2, padx=5)

        self.ocr_image_label = ttk.Label(ocr_frame, text="OCR 결과 (캡처 대기 중)", anchor="center")
        self.ocr_image_label.pack(side=tk.TOP)

        ocr_text_frame = ttk.Frame(ocr_frame)
        ocr_text_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(5, 0))

        ocr_scrollbar = ttk.Scrollbar(ocr_text_frame, orient=tk.VERTICAL)
        self.ocr_text = tk.Text(
            ocr_text_frame, width=48, height=12, wrap=tk.WORD,
            yscrollcommand=ocr_scrollbar.set, state="disabled",
        )
        ocr_scrollbar.config(command=self.ocr_text.yview)
        self.ocr_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ocr_scrollbar.pack(side=tk.LEFT, fill=tk.Y)

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.save_dir_var.set(folder)

    # -----------------------------
    # 지원 해상도/FPS 조회 & 자동 조정
    # -----------------------------
    @staticmethod
    def _list_stream_profiles(device, stream_type, fmt):
        """연결된 장치가 실제로 지원하는 (width, height, fps) 조합 목록을 반환한다."""
        profiles = set()
        for sensor in device.query_sensors():
            for sp in sensor.get_stream_profiles():
                if sp.stream_type() != stream_type or sp.format() != fmt:
                    continue
                try:
                    vsp = sp.as_video_stream_profile()
                except Exception:
                    continue
                profiles.add((vsp.width(), vsp.height(), int(round(sp.fps()))))
        return sorted(profiles)

    @staticmethod
    def _closest_stream_profile(profiles, width, height, fps):
        """요청한 조합이 없으면 해상도(우선) -> FPS(차선) 순으로 가장 가까운 조합을 찾는다."""
        if not profiles:
            return None
        if (width, height, fps) in profiles:
            return (width, height, fps)

        def score(p):
            w, h, f = p
            return (abs(w - width) + abs(h - height), abs(f - fps))

        return min(profiles, key=score)

    # -----------------------------
    # 스트림 시작 / 정지
    # -----------------------------
    def start_stream(self):
        if rs is None:
            messagebox.showerror("오류", "pyrealsense2 라이브러리가 설치되지 않았습니다.")
            return

        if self.streaming:
            return

        res_str = self.resolution_var.get()
        try:
            req_width, req_height = map(int, res_str.split("x"))
            req_fps = int(self.fps_var.get())
        except ValueError:
            messagebox.showerror("오류", "해상도/FPS 값이 올바르지 않습니다.")
            return

        try:
            devices = rs.context().query_devices()
            if len(devices) == 0:
                raise RuntimeError("연결된 RealSense 장치를 찾을 수 없습니다.")
            device = devices[0]

            # 요청한 해상도/FPS 조합이 실제로 지원되지 않으면, ZED 레코더와 동일하게
            # 장치가 지원하는 조합 중 가장 가까운 값으로 자동 조정해서 연다.
            color_profiles = self._list_stream_profiles(device, rs.stream.color, rs.format.bgr8)
            color_choice = self._closest_stream_profile(color_profiles, req_width, req_height, req_fps)
            if color_choice is None:
                raise RuntimeError("지원되는 컬러 스트림 조합을 찾을 수 없습니다.")
            width, height, fps = color_choice

            depth_choice = None
            if self.show_depth_var.get():
                depth_profiles = self._list_stream_profiles(device, rs.stream.depth, rs.format.z16)
                depth_choice = self._closest_stream_profile(depth_profiles, width, height, fps)

            self.pipeline = rs.pipeline()
            self.config = rs.config()
            self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            if depth_choice is not None:
                d_width, d_height, d_fps = depth_choice
                self.config.enable_stream(rs.stream.depth, d_width, d_height, rs.format.z16, d_fps)

            profile = self.pipeline.start(self.config)
        except Exception as e:
            messagebox.showerror(
                "스트림 시작 실패",
                f"해당 해상도/FPS 조합이 카메라에서 지원되지 않을 수 있습니다.\n\n오류: {e}",
            )
            if self.pipeline is not None:
                try:
                    self.pipeline.stop()
                except Exception:
                    pass
            self.pipeline = None
            return

        self.streaming = True
        self.stop_event.clear()
        self.requested_width, self.requested_height, self.requested_fps = req_width, req_height, req_fps
        self.width, self.height, self.fps = width, height, fps

        self._init_exposure_control(profile)

        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.record_btn.config(state="normal")
        self.ocr_btn.config(state="normal")
        self.resolution_combo.config(state="disabled")
        self.fps_combo.config(state="disabled")
        self.depth_check.config(state="disabled")
        note = (
            ""
            if (width, height, fps) == (req_width, req_height, req_fps)
            else f" (요청 {req_width}x{req_height}@{req_fps}fps 미지원 -> 자동 조정됨)"
        )
        self.status_var.set(f"스트리밍 중... ({width}x{height} @ {fps}fps){note}")

    # -----------------------------
    # 노출(Exposure) 제어
    # -----------------------------
    def _set_exposure_controls_state(self, enabled):
        state = "normal" if enabled else "disabled"
        self.exposure_scale.config(state=state)
        for btn in self.exposure_nudge_buttons:
            btn.config(state=state)

    def nudge_exposure(self, delta):
        if self.color_sensor is None or self.auto_exposure_var.get():
            return
        new_value = self.exposure_var.get() + delta
        new_value = min(max(new_value, float(self.exposure_scale.cget("from"))), float(self.exposure_scale.cget("to")))
        self.exposure_var.set(new_value)
        self.on_exposure_change(new_value)

    def _init_exposure_control(self, profile):
        self.color_sensor = None
        try:
            self.color_sensor = profile.get_device().first_color_sensor()
        except Exception:
            self.color_sensor = None

        if self.color_sensor is None:
            self.auto_exposure_check.config(state="disabled")
            self._set_exposure_controls_state(False)
            self.exposure_value_label.config(text="지원 안됨")
            return

        try:
            is_auto = bool(self.color_sensor.get_option(rs.option.enable_auto_exposure))
        except Exception:
            is_auto = True
        self._updating_exposure_ui = True
        self.auto_exposure_var.set(is_auto)
        self._updating_exposure_ui = False

        try:
            exp_range = self.color_sensor.get_option_range(rs.option.exposure)
            self.exposure_scale.config(from_=exp_range.min, to=exp_range.max)
        except Exception:
            pass

        try:
            current_exposure = self.color_sensor.get_option(rs.option.exposure)
            self._updating_exposure_ui = True
            self.exposure_var.set(current_exposure)
            self._updating_exposure_ui = False
            self.exposure_value_label.config(text=f"{int(current_exposure)}")
        except Exception:
            pass

        self.auto_exposure_check.config(state="normal")
        self._set_exposure_controls_state(not is_auto)

    def on_auto_exposure_toggle(self):
        if self.color_sensor is None:
            return
        is_auto = self.auto_exposure_var.get()
        try:
            self.color_sensor.set_option(rs.option.enable_auto_exposure, 1.0 if is_auto else 0.0)
        except Exception as e:
            messagebox.showerror("오류", f"자동 노출 설정에 실패했습니다.\n\n오류: {e}")
            return

        if is_auto:
            self._set_exposure_controls_state(False)
        else:
            self._set_exposure_controls_state(True)
            try:
                current_exposure = self.color_sensor.get_option(rs.option.exposure)
                self._updating_exposure_ui = True
                self.exposure_var.set(current_exposure)
                self._updating_exposure_ui = False
                self.exposure_value_label.config(text=f"{int(current_exposure)}")
            except Exception:
                pass

        self._log_exposure_change()

    def on_exposure_change(self, value):
        if self._updating_exposure_ui or self.color_sensor is None:
            return
        if self.auto_exposure_var.get():
            return
        exposure_value = float(value)
        self.exposure_value_label.config(text=f"{int(exposure_value)}")
        try:
            self.color_sensor.set_option(rs.option.exposure, exposure_value)
        except Exception:
            pass
        self._log_exposure_change()

    def stop_stream(self):
        if not self.streaming:
            return

        if self.recording:
            self.toggle_recording()  # 녹화 중이면 먼저 정지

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
        self.status_var.set("정지됨")

        self.color_sensor = None
        self.auto_exposure_check.config(state="disabled")
        self._set_exposure_controls_state(False)
        self.exposure_value_label.config(text="-")

        self.color_label.config(image="", text="컬러 스트림")
        self.depth_label.config(image="", text="Depth 스트림")

        with self.frame_lock:
            self.latest_color_frame = None

    # -----------------------------
    # 녹화 시작 / 정지
    # -----------------------------
    def toggle_recording(self):
        if not self.recording:
            save_dir = self.save_dir_var.get().strip()
            if not save_dir:
                messagebox.showerror("오류", "저장 폴더를 지정해주세요.")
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
                    messagebox.showerror("오류", "비디오 파일을 생성할 수 없습니다.")
                    self.video_writer = None
                    return
                self.recording = True
                self.frame_count = 0
                self.start_time = time.time()

            self.record_btn.config(text="■ 녹화 정지")
            self.status_var.set(f"녹화 중... -> {filename}")
            self.current_filename = filename

            self.recording_config_path = os.path.splitext(filename)[0] + "_config.json"
            self.recording_config = self._build_recording_config()
            self._save_recording_config()
        else:
            with self.record_lock:
                self.recording = False
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None

            elapsed = time.time() - self.start_time if self.start_time else 0
            self.record_btn.config(text="● 녹화 시작")
            self.status_var.set(
                f"녹화 완료: {getattr(self, 'current_filename', '')} "
                f"({self.frame_count} 프레임, {elapsed:.1f}초)"
            )

            if self.recording_config is not None:
                self.recording_config["end_time"] = datetime.datetime.now().isoformat()
                self.recording_config["duration_sec"] = round(elapsed, 3)
                self.recording_config["frame_count"] = self.frame_count
                self.recording_config["measured_fps"] = (
                    round(self.frame_count / elapsed, 3) if elapsed > 0 else None
                )
                self._save_recording_config()
                self.recording_config = None
                self.recording_config_path = None

    # -----------------------------
    # 녹화 config 저장 (논문 데이터 재현성용)
    # -----------------------------
    def _get_exposure_snapshot(self):
        """현재 카메라의 노출/게인 설정값을 읽어온다 (AE 상태에서도 현재 적용값을 반환)."""
        snapshot = {
            "auto_exposure": self.auto_exposure_var.get(),
            "exposure": None,
            "gain": None,
        }
        if self.color_sensor is None:
            return snapshot
        try:
            snapshot["exposure"] = self.color_sensor.get_option(rs.option.exposure)
        except Exception:
            pass
        try:
            snapshot["gain"] = self.color_sensor.get_option(rs.option.gain)
        except Exception:
            pass
        return snapshot

    def _build_recording_config(self):
        config = {
            "device": "RealSense",
            "video_file": os.path.basename(self.current_filename),
            "start_time": datetime.datetime.now().isoformat(),
            "requested_resolution": f"{self.requested_width}x{self.requested_height}",
            "requested_fps": self.requested_fps,
            "resolution": f"{self.width}x{self.height}",
            "width": self.width,
            "height": self.height,
            "camera_fps": self.fps,
            "depth_stream_enabled": self.show_depth_var.get(),
            "exposure_changes": [],
        }
        config.update(self._get_exposure_snapshot())
        return config

    def _save_recording_config(self):
        if self.recording_config is None or self.recording_config_path is None:
            return
        try:
            with open(self.recording_config_path, "w", encoding="utf-8") as f:
                json.dump(self.recording_config, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _log_exposure_change(self):
        """녹화 중 노출/AE 설정이 바뀌면 타임스탬프와 함께 이력을 기록한다."""
        if not self.recording or self.recording_config is None:
            return
        snapshot = self._get_exposure_snapshot()
        snapshot["time"] = datetime.datetime.now().isoformat()
        snapshot["elapsed_sec"] = round(time.time() - self.start_time, 3) if self.start_time else None
        self.recording_config["exposure_changes"].append(snapshot)
        self.recording_config["auto_exposure"] = snapshot["auto_exposure"]
        self.recording_config["exposure"] = snapshot["exposure"]
        self.recording_config["gain"] = snapshot["gain"]
        self._save_recording_config()

    # -----------------------------
    # OCR 캡처 (버튼 클릭 시점의 프레임 1장만 처리)
    # -----------------------------
    def capture_ocr(self):
        if PaddleOCR is None:
            messagebox.showerror(
                "오류",
                "paddleocr 라이브러리를 찾을 수 없습니다.\n"
                "다음 명령으로 설치해주세요: pip install paddleocr paddlepaddle",
            )
            return

        if not self.streaming or self.ocr_busy:
            return

        with self.frame_lock:
            frame = None if self.latest_color_frame is None else self.latest_color_frame.copy()

        if frame is None:
            messagebox.showerror("오류", "캡처할 프레임이 없습니다.")
            return

        self.ocr_busy = True
        self.ocr_btn.config(state="disabled")
        self.status_var.set("OCR 처리 중...")
        self.ocr_request_queue.put(frame)

    def _ocr_worker_loop(self):
        """OCR 모델 생성 + 추론을 전용 스레드 하나에서만 수행한다.
        PaddlePaddle의 C++ predictor는 thread-safe하지 않아서,
        생성한 스레드와 다른 스레드에서 호출하면 세그폴트가 날 수 있다."""
        while True:
            frame = self.ocr_request_queue.get()

            if self.ocr_engine is None:
                self.root.after(0, lambda: self.status_var.set(
                    "OCR 모델 로딩 중... (최초 실행 시 시간이 걸릴 수 있습니다)"
                ))
                try:
                    self.ocr_engine = PaddleOCR(use_textline_orientation=True, lang="korean")
                except Exception as e:
                    self.root.after(0, self._on_ocr_error, str(e))
                    continue

            try:
                result = self.ocr_engine.predict(frame)
            except Exception as e:
                self.root.after(0, self._on_ocr_error, str(e))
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

            annotated = self._render_ocr_snapshot(frame, parsed)
            self.root.after(0, self._display_ocr_result, annotated, parsed)

    def _on_ocr_error(self, message):
        messagebox.showerror("OCR 오류", message)
        self.ocr_busy = False
        if self.streaming:
            self.ocr_btn.config(state="normal")
        self.status_var.set("OCR 실패")

    def _display_ocr_result(self, annotated_bgr, parsed):
        display_w, display_h = 480, 360
        resized = cv2.resize(annotated_bgr, (display_w, display_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.ocr_image_label.imgtk = img
        self.ocr_image_label.config(image=img, text="")

        self.ocr_text.config(state="normal")
        self.ocr_text.delete("1.0", tk.END)
        if parsed:
            for _, text, score in parsed:
                self.ocr_text.insert(tk.END, f"[{score:.2f}] {text}\n")
        else:
            self.ocr_text.insert(tk.END, "인식된 텍스트가 없습니다.")
        self.ocr_text.config(state="disabled")

        self.ocr_busy = False
        if self.streaming:
            self.ocr_btn.config(state="normal")
        self.status_var.set(f"OCR 완료: {len(parsed)}개 텍스트 인식")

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

    def _render_ocr_snapshot(self, image_bgr, results):
        """캡처한 원본 해상도 프레임 위에 OCR box/텍스트를 그린다.
        한글 텍스트는 cv2.putText가 지원하지 않으므로 PIL로 그린다."""
        image_bgr = image_bgr.copy()
        if not results:
            return image_bgr

        # 박스(사각형)는 OpenCV로 먼저 그림
        boxes_px = []
        for box, text, score in results:
            pts = np.array([[int(p[0]), int(p[1])] for p in box], dtype=np.int32)
            cv2.polylines(image_bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
            boxes_px.append((pts, text, score))

        # 텍스트는 PIL로 그려서 한글 깨짐 방지
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(pil_img)
        font = self._get_korean_font(28)

        for pts, text, score in boxes_px:
            x, y = pts[0][0], max(pts[0][1] - 34, 0)
            label = f"{text} ({score:.2f})"
            draw.text((x, y), label, font=font, fill=(0, 255, 0))

        result_rgb = np.array(pil_img)
        return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)

    # -----------------------------
    # 스트리밍 루프 (백그라운드 스레드)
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

            with self.frame_lock:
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
            self.depth_label.config(image="", text="Depth 스트림 비활성화")

    def on_close(self):
        if self.streaming:
            self.stop_stream()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = RealSenseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()