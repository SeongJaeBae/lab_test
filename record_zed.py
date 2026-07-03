"""
ZED2i GUI Recorder
- pyzed(sl) 를 이용해 Left(RGB)(+Depth) 스트림을 실시간으로 가시화
- 해상도/FPS를 GUI에서 선택 가능
- 녹화 시작/정지 버튼으로 컬러 영상을 mp4 파일로 저장

필요 패키지:
    ZED SDK 설치 후 pip install pyzed opencv-python pillow numpy
    (pyzed는 ZED SDK 설치 시 함께 제공되는 get_python_api.py 로 설치)

실행:
    python record_zed.py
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
    import pyzed.sl as sl
except ImportError:
    sl = None

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None


# -----------------------------
# 지원 해상도 / FPS 옵션
# (ZED2i 모델 기준, 해상도별 지원 FPS가 다를 수 있습니다)
#   HD2K : 15
#   HD1080: 15, 30
#   HD720 : 15, 30, 60
#   VGA   : 15, 30, 60, 100
# -----------------------------
RESOLUTION_OPTIONS = [
    "HD2K (2208x1242)",
    "HD1080 (1920x1080)",
    "HD720 (1280x720)",
    "VGA (672x376)",
]
FPS_OPTIONS = ["100", "60", "30", "15"]

RESOLUTION_MAP = {}
DEPTH_MODE_MAP = {}
if sl is not None:
    RESOLUTION_MAP = {
        "HD2K (2208x1242)": (sl.RESOLUTION.HD2K, 2208, 1242),
        "HD1080 (1920x1080)": (sl.RESOLUTION.HD1080, 1920, 1080),
        "HD720 (1280x720)": (sl.RESOLUTION.HD720, 1280, 720),
        "VGA (672x376)": (sl.RESOLUTION.VGA, 672, 376),
    }


class ZedApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ZED2i 실시간 가시화 & 녹화")
        self.root.geometry("1500x820")
        self.root.resizable(False, False)

        # 상태 변수
        self.zed = None
        self.runtime_params = None
        self.streaming = False
        self.recording = False
        self.video_writer = None
        self.stream_thread = None
        self.stop_event = threading.Event()
        self.record_lock = threading.Lock()
        self.frame_count = 0
        self.start_time = None

        # 노출(Exposure) 제어 상태
        self.exposure_supported = False
        self.auto_exposure_var = tk.BooleanVar(value=True)
        self.exposure_var = tk.DoubleVar(value=50)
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

        if sl is None:
            messagebox.showerror(
                "오류",
                "pyzed 라이브러리를 찾을 수 없습니다.\n"
                "ZED SDK를 설치한 뒤 get_python_api.py 로 pyzed를 설치해주세요.",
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
        self.resolution_var = tk.StringVar(value="HD720 (1280x720)")
        self.resolution_combo = ttk.Combobox(
            control_frame, textvariable=self.resolution_var,
            values=RESOLUTION_OPTIONS, state="readonly", width=18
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

        # 노출 제어 (Auto Exposure/Gain on/off + 수동 조절)
        self.auto_exposure_check = ttk.Checkbutton(
            control_frame, text="자동 노출/게인(AEC/AGC)", variable=self.auto_exposure_var,
            command=self.on_auto_exposure_toggle, state="disabled"
        )
        self.auto_exposure_check.grid(row=1, column=0, columnspan=2, padx=5, pady=(8, 0), sticky="w")

        ttk.Label(control_frame, text="수동 노출:").grid(row=1, column=2, padx=5, pady=(8, 0), sticky="w")
        self.exposure_scale = ttk.Scale(
            control_frame, from_=0, to=100, orient=tk.HORIZONTAL,
            variable=self.exposure_var, command=self.on_exposure_change,
            length=220, state="disabled"
        )
        self.exposure_scale.grid(row=1, column=3, columnspan=3, padx=5, pady=(8, 0), sticky="ew")

        self.exposure_value_label = ttk.Label(control_frame, text="-")
        self.exposure_value_label.grid(row=1, column=6, padx=5, pady=(8, 0), sticky="w")

        exposure_btn_frame = ttk.Frame(control_frame)
        exposure_btn_frame.grid(row=1, column=7, padx=5, pady=(8, 0), sticky="w")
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

        self.color_label = ttk.Label(video_frame, text="컬러(Left) 스트림", anchor="center")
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
    # 스트림 시작 / 정지
    # -----------------------------
    def start_stream(self):
        if sl is None:
            messagebox.showerror("오류", "pyzed 라이브러리가 설치되지 않았습니다.")
            return

        if self.streaming:
            return

        res_str = self.resolution_var.get()
        if res_str not in RESOLUTION_MAP:
            messagebox.showerror("오류", "해상도 값이 올바르지 않습니다.")
            return

        resolution, width, height = RESOLUTION_MAP[res_str]
        try:
            fps = int(self.fps_var.get())
        except ValueError:
            messagebox.showerror("오류", "FPS 값이 올바르지 않습니다.")
            return

        try:
            self.zed = sl.Camera()
            init_params = sl.InitParameters()
            init_params.camera_resolution = resolution
            init_params.camera_fps = fps
            init_params.depth_mode = (
                sl.DEPTH_MODE.ULTRA if self.show_depth_var.get() else sl.DEPTH_MODE.NONE
            )
            init_params.coordinate_units = sl.UNIT.MILLIMETER

            status = self.zed.open(init_params)
            if status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(str(status))

            self.runtime_params = sl.RuntimeParameters()
        except Exception as e:
            messagebox.showerror(
                "스트림 시작 실패",
                f"해당 해상도/FPS 조합이 카메라에서 지원되지 않을 수 있습니다.\n\n오류: {e}",
            )
            if self.zed is not None:
                self.zed.close()
            self.zed = None
            return

        # 실제 열린 해상도/FPS 사용 (요청값이 카메라 미지원 조합이면
        # ZED SDK가 자동으로 가까운 값으로 낮춰서 여는 경우가 있음)
        cam_info = self.zed.get_camera_information()
        actual_res = cam_info.camera_configuration.resolution
        self.width, self.height = actual_res.width, actual_res.height
        self.fps = int(round(cam_info.camera_configuration.fps))

        self.image_mat = sl.Mat()
        self.depth_mat = sl.Mat()

        self.streaming = True
        self.stop_event.clear()

        self._init_exposure_control()

        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.record_btn.config(state="normal")
        self.ocr_btn.config(state="normal")
        self.resolution_combo.config(state="disabled")
        self.fps_combo.config(state="disabled")
        self.depth_check.config(state="disabled")
        note = "" if self.fps == fps else f" (요청 {fps}fps 미지원 -> 자동 조정됨)"
        self.status_var.set(f"스트리밍 중... ({self.width}x{self.height} @ {self.fps}fps){note}")

    # -----------------------------
    # 노출(Exposure) 제어
    # -----------------------------
    def _get_camera_setting(self, settings):
        """ZED SDK 버전에 따라 get_camera_settings()가 int 또는
        (ERROR_CODE, int) 튜플을 반환하므로 두 경우 모두 처리한다."""
        result = self.zed.get_camera_settings(settings)
        if isinstance(result, tuple):
            err, value = result
            if err != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(str(err))
            return value
        return result

    def _set_exposure_controls_state(self, enabled):
        state = "normal" if enabled else "disabled"
        self.exposure_scale.config(state=state)
        for btn in self.exposure_nudge_buttons:
            btn.config(state=state)

    def nudge_exposure(self, delta):
        if not self.exposure_supported or self.zed is None or self.auto_exposure_var.get():
            return
        new_value = self.exposure_var.get() + delta
        new_value = min(max(new_value, float(self.exposure_scale.cget("from"))), float(self.exposure_scale.cget("to")))
        self.exposure_var.set(new_value)
        self.on_exposure_change(new_value)

    def _init_exposure_control(self):
        self.exposure_supported = False
        try:
            is_auto = bool(self._get_camera_setting(sl.VIDEO_SETTINGS.AEC_AGC))
            current_exposure = self._get_camera_setting(sl.VIDEO_SETTINGS.EXPOSURE)
        except Exception:
            self.auto_exposure_check.config(state="disabled")
            self._set_exposure_controls_state(False)
            self.exposure_value_label.config(text="지원 안됨")
            return

        self.exposure_supported = True

        self._updating_exposure_ui = True
        self.auto_exposure_var.set(is_auto)
        self.exposure_var.set(current_exposure)
        self._updating_exposure_ui = False
        self.exposure_value_label.config(text=f"{int(current_exposure)}")

        self.auto_exposure_check.config(state="normal")
        self._set_exposure_controls_state(not is_auto)

    def on_auto_exposure_toggle(self):
        if not self.exposure_supported or self.zed is None:
            return
        is_auto = self.auto_exposure_var.get()
        try:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.AEC_AGC, 1 if is_auto else 0)
        except Exception as e:
            messagebox.showerror("오류", f"자동 노출/게인 설정에 실패했습니다.\n\n오류: {e}")
            return

        if is_auto:
            self._set_exposure_controls_state(False)
        else:
            self._set_exposure_controls_state(True)
            try:
                current_exposure = self._get_camera_setting(sl.VIDEO_SETTINGS.EXPOSURE)
                self._updating_exposure_ui = True
                self.exposure_var.set(current_exposure)
                self._updating_exposure_ui = False
                self.exposure_value_label.config(text=f"{int(current_exposure)}")
            except Exception:
                pass

        self._log_exposure_change()

    def on_exposure_change(self, value):
        if self._updating_exposure_ui or not self.exposure_supported or self.zed is None:
            return
        if self.auto_exposure_var.get():
            return
        exposure_value = int(float(value))
        self.exposure_value_label.config(text=f"{exposure_value}")
        try:
            self.zed.set_camera_settings(sl.VIDEO_SETTINGS.EXPOSURE, exposure_value)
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

        if self.zed is not None:
            try:
                self.zed.close()
            except Exception:
                pass
            self.zed = None

        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.record_btn.config(state="disabled")
        self.ocr_btn.config(state="disabled")
        self.resolution_combo.config(state="readonly")
        self.fps_combo.config(state="readonly")
        self.depth_check.config(state="normal")
        self.status_var.set("정지됨")

        self.exposure_supported = False
        self.auto_exposure_check.config(state="disabled")
        self._set_exposure_controls_state(False)
        self.exposure_value_label.config(text="-")

        self.color_label.config(image="", text="컬러(Left) 스트림")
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
            filename = os.path.join(save_dir, f"zed_{timestamp}.mp4")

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
        """현재 카메라의 노출/게인 설정값을 읽어온다 (AEC/AGC 상태에서도 현재 적용값을 반환)."""
        snapshot = {
            "auto_exposure_gain": self.auto_exposure_var.get(),
            "exposure": None,
            "gain": None,
        }
        if not self.exposure_supported or self.zed is None:
            return snapshot
        try:
            snapshot["exposure"] = self._get_camera_setting(sl.VIDEO_SETTINGS.EXPOSURE)
        except Exception:
            pass
        try:
            snapshot["gain"] = self._get_camera_setting(sl.VIDEO_SETTINGS.GAIN)
        except Exception:
            pass
        return snapshot

    def _build_recording_config(self):
        config = {
            "device": "ZED2i",
            "video_file": os.path.basename(self.current_filename),
            "start_time": datetime.datetime.now().isoformat(),
            "resolution_label": self.resolution_var.get(),
            "resolution": f"{self.width}x{self.height}",
            "width": self.width,
            "height": self.height,
            "requested_fps": int(self.fps_var.get()),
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
        """녹화 중 노출/AEC-AGC 설정이 바뀌면 타임스탬프와 함께 이력을 기록한다."""
        if not self.recording or self.recording_config is None:
            return
        snapshot = self._get_exposure_snapshot()
        snapshot["time"] = datetime.datetime.now().isoformat()
        snapshot["elapsed_sec"] = round(time.time() - self.start_time, 3) if self.start_time else None
        self.recording_config["exposure_changes"].append(snapshot)
        self.recording_config["auto_exposure_gain"] = snapshot["auto_exposure_gain"]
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
            if self.zed.grab(self.runtime_params) != sl.ERROR_CODE.SUCCESS:
                continue

            self.zed.retrieve_image(self.image_mat, sl.VIEW.LEFT)
            color_bgra = self.image_mat.get_data()
            color_image = cv2.cvtColor(color_bgra, cv2.COLOR_BGRA2BGR)

            with self.frame_lock:
                self.latest_color_frame = color_image.copy()

            depth_image_colored = None
            if self.show_depth_var.get():
                self.zed.retrieve_image(self.depth_mat, sl.VIEW.DEPTH)
                depth_bgra = self.depth_mat.get_data()
                depth_image_colored = cv2.cvtColor(depth_bgra, cv2.COLOR_BGRA2BGR)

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
    app = ZedApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
