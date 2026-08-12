"""
Orbbec Astra 2 GUI Recorder

기능
- pyorbbecsdk를 이용한 Color + Depth 실시간 가시화
- 해상도 / FPS GUI 선택
- Color Auto Exposure ON/OFF
- 수동 Exposure 조절
- Color 영상 MP4 녹화
- 녹화 설정 및 Exposure 변경 이력을 JSON으로 저장
- PaddleOCR 캡처(선택 기능)

필요 패키지
    pip install opencv-python pillow numpy
    # pyorbbecsdk는 사용하는 Orbbec SDK 버전에 맞게 설치
    # 최신 SDK v2:
    # pip install pyorbbecsdk2

OCR 사용 시
    pip install paddleocr paddlepaddle

실행
    python record_orbbec.py

주의
- Astra 2 펌웨어/SDK 버전에 따라 지원 해상도, FPS, Pixel Format이 다를 수 있음
- 요청한 해상도/FPS와 정확히 일치하는 조합이 없으면 SDK의 기본(default) 프로파일을 자동 선택
- 수동 Exposure는 Auto Exposure를 끈 상태에서만 적용

변경 사항 (세그폴트 수정)
- 기존에는 get_stream_profile_list()로 받은 프로파일을 인덱스로 하나씩 순회하며
  as_video_stream_profile() / get_width() / get_height() / get_format() 등을
  직접 캐스팅/호출했는데, 이 과정에서 pyorbbecsdk 바인딩과 SDK 코어(v1.10.12) 간
  세그멘테이션 폴트가 발생했음 (파이썬 try/except로 잡히지 않는 네이티브 크래시).
- Orbbec 공식 예제 방식대로 profile_list.get_video_stream_profile(w, h, fmt, fps)로
  원하는 조합을 직접 요청하고, 실패(OBError) 시 get_default_video_stream_profile()로
  폴백하는 방식으로 교체. 수동 인덱스 순회/캐스팅 코드는 전부 제거.
"""

import os
import json
import time
import queue
import threading
import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    from pyorbbecsdk import *
    ORBBEC_AVAILABLE = True
except ImportError:
    ORBBEC_AVAILABLE = False

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None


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

FPS_OPTIONS = ["60", "30", "15", "10", "5"]

MIN_DEPTH_MM = 20
MAX_DEPTH_MM = 10000

# 컬러 스트림 포맷 우선순위 (OpenCV 변환이 쉬운 순서)
# 실제 pyorbbecsdk의 OBFormat에는 "RGB"가 아니라 "RGB888"로 존재함에 주의
COLOR_FORMAT_PRIORITY = ["MJPG", "RGB888", "BGR", "YUYV", "UYVY", "BGRA"]


class OrbbecApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Orbbec Astra 2 실시간 가시화 & 녹화")
        self.root.geometry("1500x820")
        self.root.resizable(False, False)

        # -----------------------------
        # 카메라 / 스트리밍 상태
        # -----------------------------
        self.pipeline = None
        self.device = None
        self.config = None
        self.streaming = False
        self.recording = False
        self.stream_thread = None
        self.stop_event = threading.Event()

        self.video_writer = None
        self.record_lock = threading.Lock()
        self.frame_count = 0
        self.start_time = None
        self.current_filename = None

        self.requested_width = None
        self.requested_height = None
        self.requested_fps = None
        self.width = None
        self.height = None
        self.fps = None
        # enable_stream()에 사용한 컬러 스트림의 OBFormat을 저장해둔다.
        # frame.get_format()을 매 프레임마다 호출하면 이 SDK 버전(v1.10.12)에서
        # 네이티브 세그폴트가 발생하므로, 대신 프로파일에서 미리 알아낸 포맷을
        # 재사용한다 (StreamProfile.get_format()은 안정적으로 동작함).
        self.color_stream_format = None

        # -----------------------------
        # Exposure 상태
        # -----------------------------
        self.auto_exposure_var = tk.BooleanVar(value=True)
        self.exposure_var = tk.DoubleVar(value=1000)
        self._updating_exposure_ui = False
        self.exposure_min = 1
        self.exposure_max = 10000
        self.exposure_step = 1
        self.exposure_supported = False
        self.auto_exposure_supported = False

        # -----------------------------
        # 녹화 설정 JSON
        # -----------------------------
        self.recording_config = None
        self.recording_config_path = None

        # -----------------------------
        # 최신 프레임 / OCR
        # -----------------------------
        self.latest_color_frame = None
        self.frame_lock = threading.Lock()

        self.ocr_engine = None
        self.ocr_busy = False
        self.ocr_request_queue = queue.Queue()
        self.ocr_worker_thread = threading.Thread(
            target=self._ocr_worker_loop,
            daemon=True
        )
        self.ocr_worker_thread.start()

        self._build_ui()

        if not ORBBEC_AVAILABLE:
            messagebox.showerror(
                "오류",
                "pyorbbecsdk를 찾을 수 없습니다.\n\n"
                "사용 중인 Orbbec SDK 환경을 확인해주세요."
            )

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # =========================================================
    # UI
    # =========================================================
    def _build_ui(self):
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(control_frame, text="해상도:").grid(
            row=0, column=0, padx=5, sticky="w"
        )
        self.resolution_var = tk.StringVar(value="640x480")
        self.resolution_combo = ttk.Combobox(
            control_frame,
            textvariable=self.resolution_var,
            values=RESOLUTION_OPTIONS,
            state="readonly",
            width=12,
        )
        self.resolution_combo.grid(row=0, column=1, padx=5)

        ttk.Label(control_frame, text="FPS:").grid(
            row=0, column=2, padx=5, sticky="w"
        )
        self.fps_var = tk.StringVar(value="30")
        self.fps_combo = ttk.Combobox(
            control_frame,
            textvariable=self.fps_var,
            values=FPS_OPTIONS,
            state="readonly",
            width=6,
        )
        self.fps_combo.grid(row=0, column=3, padx=5)

        self.show_depth_var = tk.BooleanVar(value=True)
        self.depth_check = ttk.Checkbutton(
            control_frame,
            text="Depth 스트림 표시",
            variable=self.show_depth_var,
        )
        self.depth_check.grid(row=0, column=4, padx=15)

        self.start_btn = ttk.Button(
            control_frame,
            text="스트림 시작",
            command=self.start_stream,
        )
        self.start_btn.grid(row=0, column=5, padx=5)

        self.stop_btn = ttk.Button(
            control_frame,
            text="스트림 정지",
            command=self.stop_stream,
            state="disabled",
        )
        self.stop_btn.grid(row=0, column=6, padx=5)

        # Exposure
        self.auto_exposure_check = ttk.Checkbutton(
            control_frame,
            text="자동 노출(AE)",
            variable=self.auto_exposure_var,
            command=self.on_auto_exposure_toggle,
            state="disabled",
        )
        self.auto_exposure_check.grid(
            row=1, column=0, padx=5, pady=(8, 0), sticky="w"
        )

        ttk.Label(control_frame, text="수동 노출:").grid(
            row=1, column=1, padx=5, pady=(8, 0), sticky="w"
        )

        self.exposure_scale = ttk.Scale(
            control_frame,
            from_=self.exposure_min,
            to=self.exposure_max,
            orient=tk.HORIZONTAL,
            variable=self.exposure_var,
            command=self.on_exposure_change,
            length=220,
            state="disabled",
        )
        self.exposure_scale.grid(
            row=1,
            column=2,
            columnspan=3,
            padx=5,
            pady=(8, 0),
            sticky="ew",
        )

        self.exposure_value_label = ttk.Label(
            control_frame,
            text="-"
        )
        self.exposure_value_label.grid(
            row=1, column=5, padx=5, pady=(8, 0), sticky="w"
        )

        exposure_btn_frame = ttk.Frame(control_frame)
        exposure_btn_frame.grid(
            row=1, column=6, padx=5, pady=(8, 0), sticky="w"
        )

        self.exposure_nudge_buttons = []
        for label, delta in [
            ("-100", -100),
            ("-10", -10),
            ("+10", 10),
            ("+100", 100),
        ]:
            btn = ttk.Button(
                exposure_btn_frame,
                text=label,
                width=5,
                state="disabled",
                command=lambda d=delta: self.nudge_exposure(d),
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.exposure_nudge_buttons.append(btn)

        # Save / record
        save_frame = ttk.Frame(self.root, padding=(10, 0))
        save_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(save_frame, text="저장 폴더:").grid(
            row=0, column=0, padx=5, sticky="w"
        )

        self.save_dir_var = tk.StringVar(
            value=os.path.join(os.getcwd(), "recordings_orbbec")
        )
        self.save_dir_entry = ttk.Entry(
            save_frame,
            textvariable=self.save_dir_var,
            width=50,
        )
        self.save_dir_entry.grid(row=0, column=1, padx=5)

        self.browse_btn = ttk.Button(
            save_frame,
            text="폴더 선택",
            command=self.browse_folder,
        )
        self.browse_btn.grid(row=0, column=2, padx=5)

        self.record_btn = ttk.Button(
            save_frame,
            text="● 녹화 시작",
            command=self.toggle_recording,
            state="disabled",
        )
        self.record_btn.grid(row=0, column=3, padx=15)

        self.ocr_btn = ttk.Button(
            save_frame,
            text="OCR 캡처",
            command=self.capture_ocr,
            state="disabled",
        )
        self.ocr_btn.grid(row=0, column=4, padx=5)

        # Status
        self.status_var = tk.StringVar(value="대기 중")
        self.status_label = ttk.Label(
            self.root,
            textvariable=self.status_var,
            foreground="blue",
        )
        self.status_label.pack(
            side=tk.TOP,
            anchor="w",
            padx=12,
            pady=(5, 0),
        )

        # Video area
        video_frame = ttk.Frame(self.root, padding=10)
        video_frame.pack(
            side=tk.TOP,
            fill=tk.BOTH,
            expand=True,
        )

        self.color_label = ttk.Label(
            video_frame,
            text="Color 스트림",
            anchor="center",
        )
        self.color_label.grid(row=0, column=0, padx=5)

        self.depth_label = ttk.Label(
            video_frame,
            text="Depth 스트림",
            anchor="center",
        )
        self.depth_label.grid(row=0, column=1, padx=5)

        # OCR
        ocr_frame = ttk.Frame(video_frame)
        ocr_frame.grid(row=0, column=2, padx=5)

        self.ocr_image_label = ttk.Label(
            ocr_frame,
            text="OCR 결과 (캡처 대기 중)",
            anchor="center",
        )
        self.ocr_image_label.pack(side=tk.TOP)

        ocr_text_frame = ttk.Frame(ocr_frame)
        ocr_text_frame.pack(
            side=tk.TOP,
            fill=tk.BOTH,
            expand=True,
            pady=(5, 0),
        )

        ocr_scrollbar = ttk.Scrollbar(
            ocr_text_frame,
            orient=tk.VERTICAL,
        )

        self.ocr_text = tk.Text(
            ocr_text_frame,
            width=48,
            height=12,
            wrap=tk.WORD,
            yscrollcommand=ocr_scrollbar.set,
            state="disabled",
        )

        ocr_scrollbar.config(command=self.ocr_text.yview)
        self.ocr_text.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True,
        )
        ocr_scrollbar.pack(
            side=tk.LEFT,
            fill=tk.Y,
        )

    def browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.save_dir_var.set(folder)

    # =========================================================
    # Stream profile 선택
    #
    # 예전 방식(get_stream_profile_by_index로 전 프로파일을 순회하며
    # as_video_stream_profile()/get_width() 등을 직접 캐스팅/호출)은
    # pyorbbecsdk 바인딩에서 세그폴트를 유발했기 때문에 제거함.
    # 대신 Orbbec 공식 예제 방식인 get_video_stream_profile(w, h, fmt, fps)
    # 로 원하는 조합을 직접 요청하고, 실패하면 get_default_video_stream_profile()
    # 로 폴백한다.
    # =========================================================
    def _get_color_profile(self, profile_list, req_width, req_height, req_fps):
        for fmt_name in COLOR_FORMAT_PRIORITY:
            fmt = getattr(OBFormat, fmt_name, None)
            if fmt is None:
                continue
            try:
                return profile_list.get_video_stream_profile(
                    req_width, req_height, fmt, req_fps
                )
            except OBError:
                continue

        # 정확히 맞는 (해상도, 포맷, fps) 조합이 없으면 SDK 기본 프로파일 사용
        return profile_list.get_default_video_stream_profile()

    def _get_depth_profile(self, profile_list, width, height, fps):
        y16 = getattr(OBFormat, "Y16", None)

        if y16 is not None:
            try:
                return profile_list.get_video_stream_profile(
                    width, height, y16, fps
                )
            except OBError:
                pass

        try:
            return profile_list.get_default_video_stream_profile()
        except OBError:
            return None

    # =========================================================
    # Start / stop stream
    # =========================================================
    def start_stream(self):
        if not ORBBEC_AVAILABLE:
            messagebox.showerror(
                "오류",
                "pyorbbecsdk가 설치되지 않았습니다."
            )
            return

        if self.streaming:
            return

        try:
            req_width, req_height = map(
                int,
                self.resolution_var.get().split("x"),
            )
            req_fps = int(self.fps_var.get())
        except ValueError:
            messagebox.showerror(
                "오류",
                "해상도/FPS 값이 올바르지 않습니다."
            )
            return

        try:
            self.pipeline = Pipeline()
            self.device = self.pipeline.get_device()
            self.config = Config()

            color_profile_list = self.pipeline.get_stream_profile_list(
                OBSensorType.COLOR_SENSOR
            )

            color_profile = self._get_color_profile(
                color_profile_list,
                req_width,
                req_height,
                req_fps,
            )

            if color_profile is None:
                raise RuntimeError(
                    "Color stream profile을 찾을 수 없습니다."
                )

            self.config.enable_stream(color_profile)

            width = color_profile.get_width()
            height = color_profile.get_height()
            fps = color_profile.get_fps()

            # StreamProfile.get_format()은 안정적이므로 여기서 미리 얻어
            # 저장해둔다. 이후 프레임 콜백에서는 Frame.get_format()을
            # 호출하지 않고 이 값을 그대로 사용한다.
            try:
                color_stream_format = color_profile.get_format()
            except Exception:
                color_stream_format = None

            depth_profile = None

            if self.show_depth_var.get():
                depth_profile_list = self.pipeline.get_stream_profile_list(
                    OBSensorType.DEPTH_SENSOR
                )

                if depth_profile_list is not None:
                    depth_profile = self._get_depth_profile(
                        depth_profile_list,
                        width,
                        height,
                        fps,
                    )

                    if depth_profile is not None:
                        self.config.enable_stream(depth_profile)

            # Color + Depth 동시 사용 시 가능한 경우 frame sync 사용
            if depth_profile is not None:
                try:
                    self.pipeline.enable_frame_sync()
                except Exception:
                    pass

            self.pipeline.start(self.config)

        except Exception as e:
            messagebox.showerror(
                "스트림 시작 실패",
                "Astra 2에서 요청한 Stream Profile을 열 수 없습니다.\n\n"
                f"오류: {e}"
            )

            try:
                if self.pipeline is not None:
                    self.pipeline.stop()
            except Exception:
                pass

            self.pipeline = None
            self.device = None
            return

        self.streaming = True
        self.stop_event.clear()

        self.requested_width = req_width
        self.requested_height = req_height
        self.requested_fps = req_fps

        self.width = width
        self.height = height
        self.fps = fps
        self.color_stream_format = color_stream_format

        self._init_exposure_control()

        self.stream_thread = threading.Thread(
            target=self._stream_loop,
            daemon=True,
        )
        self.stream_thread.start()

        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.record_btn.config(state="normal")
        self.ocr_btn.config(state="normal")
        self.resolution_combo.config(state="disabled")
        self.fps_combo.config(state="disabled")
        self.depth_check.config(state="disabled")

        note = ""
        if (
            width,
            height,
            fps,
        ) != (
            req_width,
            req_height,
            req_fps,
        ):
            note = (
                f" | 요청 {req_width}x{req_height}@{req_fps}fps"
                " -> 가장 가까운 profile 사용"
            )

        self.status_var.set(
            f"스트리밍 중... "
            f"({width}x{height} @ {fps}fps){note}"
        )

    def stop_stream(self):
        if not self.streaming:
            return

        if self.recording:
            self.toggle_recording()

        self.stop_event.set()
        self.streaming = False

        if self.stream_thread is not None:
            self.stream_thread.join(timeout=2)
            self.stream_thread = None

        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass

        self.pipeline = None
        self.device = None

        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.record_btn.config(state="disabled")
        self.ocr_btn.config(state="disabled")
        self.resolution_combo.config(state="readonly")
        self.fps_combo.config(state="readonly")
        self.depth_check.config(state="normal")

        self.auto_exposure_check.config(state="disabled")
        self._set_exposure_controls_state(False)
        self.exposure_value_label.config(text="-")

        self.color_label.config(
            image="",
            text="Color 스트림",
        )
        self.depth_label.config(
            image="",
            text="Depth 스트림",
        )

        with self.frame_lock:
            self.latest_color_frame = None

        self.status_var.set("정지됨")

    # =========================================================
    # Exposure
    # =========================================================
    def _property_read_supported(self, prop):
        if self.device is None:
            return False

        try:
            return self.device.is_property_supported(
                prop,
                OBPermissionType.PERMISSION_READ,
            )
        except Exception:
            try:
                return self.device.is_property_supported(
                    prop,
                    OBPermissionType.PERMISSION_READ_WRITE,
                )
            except Exception:
                return False

    def _property_write_supported(self, prop):
        if self.device is None:
            return False

        for permission_name in [
            "PERMISSION_WRITE",
            "PERMISSION_READ_WRITE",
        ]:
            permission = getattr(
                OBPermissionType,
                permission_name,
                None,
            )
            if permission is None:
                continue

            try:
                if self.device.is_property_supported(
                    prop,
                    permission,
                ):
                    return True
            except Exception:
                pass

        return False

    def _get_int_property_range_safe(self, prop):
        """
        SDK 버전에 따라 property range API 이름이 다를 수 있으므로
        존재할 때만 사용. 실패하면 기본 1~10000 사용.
        """
        default = (1, 10000, 1)

        if self.device is None:
            return default

        possible_methods = [
            "get_int_property_range",
            "get_int_property_range_data",
        ]

        for method_name in possible_methods:
            method = getattr(
                self.device,
                method_name,
                None,
            )

            if method is None:
                continue

            try:
                r = method(prop)

                min_value = getattr(
                    r,
                    "min",
                    getattr(r, "minimum", 1),
                )
                max_value = getattr(
                    r,
                    "max",
                    getattr(r, "maximum", 10000),
                )
                step_value = getattr(
                    r,
                    "step",
                    1,
                )

                # 어떤 binding에서는 attribute가 callable일 수 있음
                if callable(min_value):
                    min_value = min_value()
                if callable(max_value):
                    max_value = max_value()
                if callable(step_value):
                    step_value = step_value()

                return (
                    int(min_value),
                    int(max_value),
                    max(int(step_value), 1),
                )

            except Exception:
                continue

        return default

    def _set_exposure_controls_state(self, enabled):
        state = "normal" if enabled else "disabled"
        self.exposure_scale.config(state=state)

        for btn in self.exposure_nudge_buttons:
            btn.config(state=state)

    def _init_exposure_control(self):
        self.exposure_supported = False
        self.auto_exposure_supported = False

        if self.device is None:
            return

        auto_prop = OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL
        exposure_prop = OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT

        self.auto_exposure_supported = (
            self._property_read_supported(auto_prop)
            or self._property_write_supported(auto_prop)
        )

        self.exposure_supported = (
            self._property_read_supported(exposure_prop)
            or self._property_write_supported(exposure_prop)
        )

        if not self.auto_exposure_supported:
            self.auto_exposure_check.config(
                state="disabled"
            )
        else:
            self.auto_exposure_check.config(
                state="normal"
            )

        # 현재 AE 상태
        is_auto = True

        if self.auto_exposure_supported:
            try:
                is_auto = bool(
                    self.device.get_bool_property(
                        auto_prop
                    )
                )
            except Exception:
                is_auto = True

        self._updating_exposure_ui = True
        self.auto_exposure_var.set(is_auto)
        self._updating_exposure_ui = False

        # Exposure range
        if self.exposure_supported:
            (
                self.exposure_min,
                self.exposure_max,
                self.exposure_step,
            ) = self._get_int_property_range_safe(
                exposure_prop
            )

            self.exposure_scale.config(
                from_=self.exposure_min,
                to=self.exposure_max,
            )

            try:
                current_exposure = (
                    self.device.get_int_property(
                        exposure_prop
                    )
                )

                self._updating_exposure_ui = True
                self.exposure_var.set(
                    current_exposure
                )
                self._updating_exposure_ui = False

                self.exposure_value_label.config(
                    text=f"{int(current_exposure)}"
                )

            except Exception:
                self.exposure_value_label.config(
                    text="읽기 실패"
                )

            self._set_exposure_controls_state(
                not is_auto
            )

        else:
            self._set_exposure_controls_state(False)
            self.exposure_value_label.config(
                text="지원 안됨"
            )

    def nudge_exposure(self, delta):
        if (
            self.device is None
            or not self.exposure_supported
            or self.auto_exposure_var.get()
        ):
            return

        value = self.exposure_var.get() + delta
        value = min(
            max(value, self.exposure_min),
            self.exposure_max,
        )

        self.exposure_var.set(value)
        self.on_exposure_change(value)

    def on_auto_exposure_toggle(self):
        if (
            self.device is None
            or not self.auto_exposure_supported
        ):
            return

        is_auto = self.auto_exposure_var.get()

        try:
            self.device.set_bool_property(
                OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL,
                bool(is_auto),
            )
        except Exception as e:
            messagebox.showerror(
                "오류",
                f"자동 노출 설정 실패\n\n오류: {e}"
            )
            return

        self._set_exposure_controls_state(
            self.exposure_supported and not is_auto
        )

        # AE OFF 직후 현재값을 다시 읽음
        if not is_auto and self.exposure_supported:
            try:
                exposure = self.device.get_int_property(
                    OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT
                )

                self._updating_exposure_ui = True
                self.exposure_var.set(exposure)
                self._updating_exposure_ui = False

                self.exposure_value_label.config(
                    text=f"{int(exposure)}"
                )

            except Exception:
                pass

        self._log_exposure_change()

    def on_exposure_change(self, value):
        if (
            self._updating_exposure_ui
            or self.device is None
            or not self.exposure_supported
            or self.auto_exposure_var.get()
        ):
            return

        try:
            value = int(round(float(value)))
        except Exception:
            return

        value = min(
            max(value, self.exposure_min),
            self.exposure_max,
        )

        self.exposure_value_label.config(
            text=str(value)
        )

        try:
            self.device.set_int_property(
                OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT,
                value,
            )
        except Exception:
            # slider callback은 자주 호출되므로 popup 대신 상태줄만 갱신
            self.status_var.set(
                f"Exposure 설정 실패: {value}"
            )
            return

        self._log_exposure_change()

    # =========================================================
    # Recording
    # =========================================================
    def toggle_recording(self):
        if not self.recording:
            save_dir = self.save_dir_var.get().strip()

            if not save_dir:
                messagebox.showerror(
                    "오류",
                    "저장 폴더를 지정해주세요."
                )
                return

            os.makedirs(
                save_dir,
                exist_ok=True,
            )

            timestamp = datetime.datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = os.path.join(
                save_dir,
                f"orbbec_astra2_{timestamp}.mp4"
            )

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            with self.record_lock:
                self.video_writer = cv2.VideoWriter(
                    filename,
                    fourcc,
                    self.fps,
                    (
                        self.width,
                        self.height,
                    ),
                )

                if not self.video_writer.isOpened():
                    messagebox.showerror(
                        "오류",
                        "비디오 파일을 생성할 수 없습니다."
                    )
                    self.video_writer = None
                    return

                self.recording = True
                self.frame_count = 0
                self.start_time = time.time()

            self.current_filename = filename
            self.record_btn.config(
                text="■ 녹화 정지"
            )
            self.status_var.set(
                f"녹화 중... -> {filename}"
            )

            self.recording_config_path = (
                os.path.splitext(filename)[0]
                + "_config.json"
            )

            self.recording_config = (
                self._build_recording_config()
            )
            self._save_recording_config()

        else:
            with self.record_lock:
                self.recording = False

                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None

            elapsed = (
                time.time() - self.start_time
                if self.start_time
                else 0
            )

            self.record_btn.config(
                text="● 녹화 시작"
            )

            self.status_var.set(
                f"녹화 완료: {self.current_filename} "
                f"({self.frame_count} 프레임, {elapsed:.1f}초)"
            )

            if self.recording_config is not None:
                self.recording_config["end_time"] = (
                    datetime.datetime.now().isoformat()
                )
                self.recording_config["duration_sec"] = round(
                    elapsed,
                    3,
                )
                self.recording_config["frame_count"] = (
                    self.frame_count
                )
                self.recording_config["measured_fps"] = (
                    round(
                        self.frame_count / elapsed,
                        3,
                    )
                    if elapsed > 0
                    else None
                )

                self._save_recording_config()

                self.recording_config = None
                self.recording_config_path = None

    def _get_exposure_snapshot(self):
        snapshot = {
            "auto_exposure": (
                self.auto_exposure_var.get()
            ),
            "exposure": None,
            "gain": None,
        }

        if self.device is None:
            return snapshot

        try:
            snapshot["auto_exposure"] = bool(
                self.device.get_bool_property(
                    OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL
                )
            )
        except Exception:
            pass

        try:
            snapshot["exposure"] = int(
                self.device.get_int_property(
                    OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT
                )
            )
        except Exception:
            pass

        try:
            snapshot["gain"] = int(
                self.device.get_int_property(
                    OBPropertyID.OB_PROP_COLOR_GAIN_INT
                )
            )
        except Exception:
            pass

        return snapshot

    def _get_device_info_safe(self):
        info_dict = {}

        if self.device is None:
            return info_dict

        try:
            info = self.device.get_device_info()
        except Exception:
            return info_dict

        getters = {
            "name": [
                "get_name",
                "name",
            ],
            "serial_number": [
                "get_serial_number",
                "serial_number",
            ],
            "firmware_version": [
                "get_firmware_version",
                "firmware_version",
            ],
            "hardware_version": [
                "get_hardware_version",
                "hardware_version",
            ],
        }

        for key, names in getters.items():
            for name in names:
                fn = getattr(
                    info,
                    name,
                    None,
                )

                if fn is None:
                    continue

                try:
                    value = (
                        fn()
                        if callable(fn)
                        else fn
                    )
                    info_dict[key] = str(value)
                    break
                except Exception:
                    pass

        return info_dict

    def _build_recording_config(self):
        config = {
            "device": "Orbbec Astra 2",
            "device_info": self._get_device_info_safe(),
            "video_file": os.path.basename(
                self.current_filename
            ),
            "start_time": (
                datetime.datetime.now().isoformat()
            ),
            "requested_resolution": (
                f"{self.requested_width}x"
                f"{self.requested_height}"
            ),
            "requested_fps": self.requested_fps,
            "resolution": (
                f"{self.width}x{self.height}"
            ),
            "width": self.width,
            "height": self.height,
            "camera_fps": self.fps,
            "depth_stream_enabled": (
                self.show_depth_var.get()
            ),
            "exposure_unit_note": (
                "Orbbec SDK exposure property raw value; "
                "interpret unit according to device/SDK metadata."
            ),
            "exposure_changes": [],
        }

        config.update(
            self._get_exposure_snapshot()
        )

        return config

    def _save_recording_config(self):
        if (
            self.recording_config is None
            or self.recording_config_path is None
        ):
            return

        try:
            with open(
                self.recording_config_path,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    self.recording_config,
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception:
            pass

    def _log_exposure_change(self):
        if (
            not self.recording
            or self.recording_config is None
        ):
            return

        snapshot = self._get_exposure_snapshot()
        snapshot["time"] = (
            datetime.datetime.now().isoformat()
        )
        snapshot["elapsed_sec"] = (
            round(
                time.time() - self.start_time,
                3,
            )
            if self.start_time
            else None
        )

        self.recording_config[
            "exposure_changes"
        ].append(snapshot)

        self.recording_config["auto_exposure"] = (
            snapshot["auto_exposure"]
        )
        self.recording_config["exposure"] = (
            snapshot["exposure"]
        )
        self.recording_config["gain"] = (
            snapshot["gain"]
        )

        self._save_recording_config()

    # =========================================================
    # Orbbec frame conversion
    # =========================================================
    def _color_frame_to_bgr(self, frame):
        if frame is None:
            return None

        # Orbbec 공식 예제(utils.frame_to_bgr_image)를 그대로 이식.
        # 핵심: frame.as_video_frame() 변환을 절대 거치지 않고, 원본 frame
        # 객체에서 width/height/format/data를 직접 얻는다. as_video_frame()
        # 호출 자체가 이 SDK 빌드(pyorbbecsdk 2.0.15, 코어 v1.10.12)에서
        # frame 객체를 불안정하게 만들어 이후의 모든 호출이 연쇄적으로
        # 세그폴트를 일으켰던 것으로 확인됨.
        try:
            width = frame.get_width()
            height = frame.get_height()
            color_format = frame.get_format()
            data = np.asanyarray(frame.get_data())
        except Exception:
            return None

        rgb_fmt = getattr(OBFormat, "RGB", None)
        rgb888_fmt = getattr(OBFormat, "RGB888", None)
        bgr_fmt = getattr(OBFormat, "BGR", None)
        yuyv_fmt = getattr(OBFormat, "YUYV", None)
        mjpg_fmt = getattr(OBFormat, "MJPG", None)
        i420_fmt = getattr(OBFormat, "I420", None)
        nv12_fmt = getattr(OBFormat, "NV12", None)
        nv21_fmt = getattr(OBFormat, "NV21", None)
        uyvy_fmt = getattr(OBFormat, "UYVY", None)
        bgra_fmt = getattr(OBFormat, "BGRA", None)

        try:
            if color_format in (rgb_fmt, rgb888_fmt) and color_format is not None:
                image = np.resize(data, (height, width, 3))
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif color_format == bgr_fmt and bgr_fmt is not None:
                # 이미 BGR이므로 별도 변환 불필요
                image = np.resize(data, (height, width, 3)).copy()
            elif color_format == yuyv_fmt and yuyv_fmt is not None:
                image = np.resize(data, (height, width, 2))
                image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUYV)
            elif color_format == mjpg_fmt and mjpg_fmt is not None:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            elif color_format == i420_fmt and i420_fmt is not None:
                yuv = np.resize(data, (height * 3 // 2, width))
                image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            elif color_format == nv12_fmt and nv12_fmt is not None:
                yuv = np.resize(data, (height * 3 // 2, width))
                image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
            elif color_format == nv21_fmt and nv21_fmt is not None:
                yuv = np.resize(data, (height * 3 // 2, width))
                image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV21)
            elif color_format == uyvy_fmt and uyvy_fmt is not None:
                image = np.resize(data, (height, width, 2))
                image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
            elif color_format == bgra_fmt and bgra_fmt is not None:
                image = np.resize(data, (height, width, 4))
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            else:
                self.status_var.set(
                    f"지원하지 않는 컬러 포맷: {color_format}"
                )
                return None
        except Exception:
            return None

        return image

    def _depth_frame_to_colormap(self, frame):
        if frame is None:
            return None

        # 컬러 프레임과 동일한 이유로 as_video_frame() 변환 없이
        # 원본 depth frame 객체에서 바로 width/height/data를 얻는다.
        try:
            width = frame.get_width()
            height = frame.get_height()
        except Exception:
            return None

        try:
            scale = frame.get_depth_scale()
        except Exception:
            scale = 1.0

        try:
            raw = np.frombuffer(
                frame.get_data(),
                dtype=np.uint16,
            )
        except Exception:
            return None

        expected = width * height

        if raw.size < expected:
            return None

        depth = raw[:expected].reshape(
            height,
            width,
        ).astype(np.float32)

        depth_mm = depth * float(scale)

        valid = (
            (depth_mm >= MIN_DEPTH_MM)
            & (depth_mm <= MAX_DEPTH_MM)
        )

        if not np.any(valid):
            normalized = np.zeros(
                (height, width),
                dtype=np.uint8,
            )
        else:
            clipped = np.where(
                valid,
                depth_mm,
                0,
            )

            normalized = cv2.normalize(
                clipped,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
                dtype=cv2.CV_8U,
            )

        return cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET,
        )

    # =========================================================
    # Streaming loop
    # =========================================================
    def _stream_loop(self):
        while not self.stop_event.is_set():
            try:
                frames = self.pipeline.wait_for_frames(
                    2000
                )
            except Exception:
                continue

            if frames is None:
                continue

            try:
                color_frame = (
                    frames.get_color_frame()
                )
            except Exception:
                color_frame = None

            if color_frame is None:
                continue

            color_image = self._color_frame_to_bgr(
                color_frame
            )

            if color_image is None:
                continue

            # 실제 frame size가 profile 정보와 다른 경우 방어
            if (
                color_image.shape[1] != self.width
                or color_image.shape[0] != self.height
            ):
                color_image = cv2.resize(
                    color_image,
                    (
                        self.width,
                        self.height,
                    ),
                )

            with self.frame_lock:
                self.latest_color_frame = (
                    color_image.copy()
                )

            depth_image_colored = None

            if self.show_depth_var.get():
                try:
                    depth_frame = (
                        frames.get_depth_frame()
                    )
                except Exception:
                    depth_frame = None

                if depth_frame is not None:
                    depth_image_colored = (
                        self._depth_frame_to_colormap(
                            depth_frame
                        )
                    )

            with self.record_lock:
                if (
                    self.recording
                    and self.video_writer is not None
                ):
                    self.video_writer.write(
                        color_image
                    )
                    self.frame_count += 1

            self.root.after(
                0,
                self._update_frames,
                color_image,
                depth_image_colored,
            )

    def _update_frames(
        self,
        color_bgr,
        depth_bgr,
    ):
        display_w = 480
        display_h = 360

        color_resized = cv2.resize(
            color_bgr,
            (
                display_w,
                display_h,
            ),
        )

        color_rgb = cv2.cvtColor(
            color_resized,
            cv2.COLOR_BGR2RGB,
        )

        color_img = ImageTk.PhotoImage(
            Image.fromarray(color_rgb)
        )

        self.color_label.imgtk = color_img
        self.color_label.config(
            image=color_img,
            text="",
        )

        if depth_bgr is not None:
            depth_resized = cv2.resize(
                depth_bgr,
                (
                    display_w,
                    display_h,
                ),
            )

            depth_rgb = cv2.cvtColor(
                depth_resized,
                cv2.COLOR_BGR2RGB,
            )

            depth_img = ImageTk.PhotoImage(
                Image.fromarray(depth_rgb)
            )

            self.depth_label.imgtk = depth_img
            self.depth_label.config(
                image=depth_img,
                text="",
            )

        else:
            self.depth_label.config(
                image="",
                text="Depth 스트림 비활성화 / 프레임 없음",
            )

    # =========================================================
    # OCR
    # =========================================================
    def capture_ocr(self):
        if PaddleOCR is None:
            messagebox.showerror(
                "오류",
                "paddleocr를 찾을 수 없습니다.\n\n"
                "pip install paddleocr paddlepaddle"
            )
            return

        if (
            not self.streaming
            or self.ocr_busy
        ):
            return

        with self.frame_lock:
            frame = (
                None
                if self.latest_color_frame is None
                else self.latest_color_frame.copy()
            )

        if frame is None:
            messagebox.showerror(
                "오류",
                "캡처할 프레임이 없습니다."
            )
            return

        self.ocr_busy = True
        self.ocr_btn.config(
            state="disabled"
        )
        self.status_var.set(
            "OCR 처리 중..."
        )
        self.ocr_request_queue.put(
            frame
        )

    def _ocr_worker_loop(self):
        while True:
            frame = self.ocr_request_queue.get()

            if self.ocr_engine is None:
                self.root.after(
                    0,
                    lambda: self.status_var.set(
                        "OCR 모델 로딩 중..."
                    ),
                )

                try:
                    self.ocr_engine = PaddleOCR(
                        use_textline_orientation=True,
                        lang="korean",
                    )
                except Exception as e:
                    self.root.after(
                        0,
                        self._on_ocr_error,
                        str(e),
                    )
                    continue

            try:
                result = self.ocr_engine.predict(
                    frame
                )
            except Exception as e:
                self.root.after(
                    0,
                    self._on_ocr_error,
                    str(e),
                )
                continue

            parsed = []

            if result:
                for res in result:
                    try:
                        texts = res["rec_texts"]
                        scores = res["rec_scores"]
                        polys = res["rec_polys"]
                    except (
                        KeyError,
                        TypeError,
                    ):
                        continue

                    for box, text, score in zip(
                        polys,
                        texts,
                        scores,
                    ):
                        parsed.append(
                            (
                                box,
                                text,
                                float(score),
                            )
                        )

            annotated = self._render_ocr_snapshot(
                frame,
                parsed,
            )

            self.root.after(
                0,
                self._display_ocr_result,
                annotated,
                parsed,
            )

    def _on_ocr_error(self, message):
        messagebox.showerror(
            "OCR 오류",
            message,
        )

        self.ocr_busy = False

        if self.streaming:
            self.ocr_btn.config(
                state="normal"
            )

        self.status_var.set(
            "OCR 실패"
        )

    def _display_ocr_result(
        self,
        annotated_bgr,
        parsed,
    ):
        display_w = 480
        display_h = 360

        resized = cv2.resize(
            annotated_bgr,
            (
                display_w,
                display_h,
            ),
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB,
        )

        img = ImageTk.PhotoImage(
            Image.fromarray(rgb)
        )

        self.ocr_image_label.imgtk = img
        self.ocr_image_label.config(
            image=img,
            text="",
        )

        self.ocr_text.config(
            state="normal"
        )
        self.ocr_text.delete(
            "1.0",
            tk.END,
        )

        if parsed:
            for _, text, score in parsed:
                self.ocr_text.insert(
                    tk.END,
                    f"[{score:.2f}] {text}\n"
                )
        else:
            self.ocr_text.insert(
                tk.END,
                "인식된 텍스트가 없습니다."
            )

        self.ocr_text.config(
            state="disabled"
        )

        self.ocr_busy = False

        if self.streaming:
            self.ocr_btn.config(
                state="normal"
            )

        self.status_var.set(
            f"OCR 완료: {len(parsed)}개 텍스트 인식"
        )

    def _get_korean_font(self, size=28):
        from PIL import ImageFont

        cache_key = f"_korean_font_{size}"

        if hasattr(self, cache_key):
            return getattr(
                self,
                cache_key,
            )

        candidates = [
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        ]

        font = None

        for path in candidates:
            if not os.path.exists(path):
                continue

            try:
                font = ImageFont.truetype(
                    path,
                    size,
                )
                break
            except Exception:
                pass

        if font is None:
            font = ImageFont.load_default()

        setattr(
            self,
            cache_key,
            font,
        )

        return font

    def _render_ocr_snapshot(
        self,
        image_bgr,
        results,
    ):
        from PIL import ImageDraw

        image_bgr = image_bgr.copy()

        if not results:
            return image_bgr

        boxes_px = []

        for box, text, score in results:
            pts = np.array(
                [
                    [
                        int(p[0]),
                        int(p[1]),
                    ]
                    for p in box
                ],
                dtype=np.int32,
            )

            cv2.polylines(
                image_bgr,
                [pts],
                isClosed=True,
                color=(0, 255, 0),
                thickness=3,
            )

            boxes_px.append(
                (
                    pts,
                    text,
                    score,
                )
            )

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB,
        )

        pil_img = Image.fromarray(
            image_rgb
        )

        draw = ImageDraw.Draw(
            pil_img
        )

        font = self._get_korean_font(
            28
        )

        for pts, text, score in boxes_px:
            x = int(pts[0][0])
            y = max(
                int(pts[0][1]) - 34,
                0,
            )

            label = (
                f"{text} ({score:.2f})"
            )

            draw.text(
                (
                    x,
                    y,
                ),
                label,
                font=font,
                fill=(0, 255, 0),
            )

        result_rgb = np.array(
            pil_img
        )

        return cv2.cvtColor(
            result_rgb,
            cv2.COLOR_RGB2BGR,
        )

    # =========================================================
    # Close
    # =========================================================
    def on_close(self):
        if self.streaming:
            self.stop_stream()

        self.root.destroy()


def main():
    root = tk.Tk()
    app = OrbbecApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()