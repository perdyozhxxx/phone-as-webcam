import io
import threading
import time
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None


class VirtualCameraManager:
    """Manages virtual webcam output (OBS Virtual Camera / Unity Capture) and frame transforms."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps

        self.mirror = False
        self.flip_v = False
        self.rotation = 0  # 0, 90, 180, 270
        self.fit_mode = "contain"  # "contain" (no crop) or "cover" (fill 16:9)

        self._lock = threading.Lock()
        self._cam = None
        self.device_name: Optional[str] = None
        self.backend_name: Optional[str] = None
        self.error: Optional[str] = None

        self._standby_rgb = self._make_standby_frame()
        self._standby_jpeg = self._rgb_to_jpeg(self._standby_rgb)
        self._current_rgb: np.ndarray = self._standby_rgb
        self._latest_jpeg: bytes = self._standby_jpeg
        self._last_frame_time: float = 0.0
        self._last_preview_encode: float = 0.0
        self.preview_clients: int = 0

        self._stop_event = threading.Event()
        self._pump_thread: Optional[threading.Thread] = None

        self.start_camera()
        self._pump_thread = threading.Thread(target=self._pump_loop, daemon=True)
        self._pump_thread.start()

    def _make_standby_frame(self) -> np.ndarray:
        img = Image.new("RGB", (self.width, self.height), (15, 23, 42))
        draw = ImageDraw.Draw(img)

        # Subtle accent card in center
        cx, cy = self.width // 2, self.height // 2
        box_w, box_h = 560, 180
        draw.rectangle(
            [cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2],
            fill=(30, 41, 59),
            outline=(56, 189, 248),
            width=2,
        )

        # Use default or Windows Arial font if available
        font_title = None
        font_sub = None
        for font_path in (
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ):
            try:
                font_title = ImageFont.truetype(font_path, 42)
                font_sub = ImageFont.truetype(font_path, 22)
                break
            except OSError:
                continue
        if font_title is None:
            font_title = ImageFont.load_default()
            font_sub = ImageFont.load_default()

        title = "PhoneCam"
        subtitle = "Waiting for phone camera connection..."
        tw, th = draw.textsize(title, font=font_title)
        sw, sh = draw.textsize(subtitle, font=font_sub)

        draw.text((cx - tw // 2, cy - 48), title, fill=(248, 250, 252), font=font_title)
        draw.text((cx - sw // 2, cy + 16), subtitle, fill=(148, 163, 184), font=font_sub)

        return np.asarray(img, dtype=np.uint8)

    @staticmethod
    def _rgb_to_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def start_camera(self) -> bool:
        with self._lock:
            self._close_locked()
            if pyvirtualcam is None:
                self.error = "Пакет pyvirtualcam не установлен."
                return False

            try:
                cam = pyvirtualcam.Camera(
                    width=self.width,
                    height=self.height,
                    fps=self.fps,
                    fmt=pyvirtualcam.PixelFormat.RGB,
                )
                self._cam = cam
                self.device_name = getattr(cam, "device", "Virtual Camera")
                self.backend_name = getattr(cam, "backend", "unknown")
                self.error = None
                self._cam.send(self._standby_rgb)
                return True
            except Exception as exc:
                self._cam = None
                self.device_name = None
                self.backend_name = None
                self.error = str(exc)
                return False

    def _close_locked(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None

    def close(self) -> None:
        self._stop_event.set()
        if self._pump_thread is not None and self._pump_thread.is_alive():
            self._pump_thread.join(timeout=1.5)
        with self._lock:
            self._close_locked()

    def _pump_loop(self) -> None:
        """Continuously feed OBS Virtual Camera at target FPS so DirectShow never times out."""
        interval = 1.0 / max(1, self.fps)
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            with self._lock:
                if self._cam is not None and self._current_rgb is not None:
                    try:
                        self._cam.send(self._current_rgb)
                    except Exception as exc:
                        self.error = str(exc)
            elapsed = time.monotonic() - t0
            sleep_for = interval - elapsed
            if sleep_for > 0:
                self._stop_event.wait(sleep_for)

    def show_standby(self) -> None:
        with self._lock:
            self._current_rgb = self._standby_rgb
            self._latest_jpeg = self._standby_jpeg
            self._last_frame_time = 0.0

    def _fit_image(self, img: Image.Image) -> Image.Image:
        src_w, src_h = img.size
        dst_w, dst_h = self.width, self.height

        if src_w == dst_w and src_h == dst_h:
            return img

        if self.fit_mode == "cover":
            return ImageOps.fit(img, (dst_w, dst_h), method=Image.BILINEAR)

        # Contain mode with black bars (preserves full portrait/landscape frame)
        scale = min(dst_w / float(src_w), dst_h / float(src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = img.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (dst_w, dst_h), (0, 0, 0))
        offset_x = (dst_w - new_w) // 2
        offset_y = (dst_h - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas

    def push_jpeg_frame(self, jpeg_bytes: bytes) -> Tuple[int, int]:
        """Decode incoming JPEG, apply transforms, send to virtual cam, update preview."""
        img = Image.open(io.BytesIO(jpeg_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")

        src_size = img.size

        rotation = self.rotation % 360
        if rotation == 90:
            img = img.transpose(Image.ROTATE_270)
        elif rotation == 180:
            img = img.transpose(Image.ROTATE_180)
        elif rotation == 270:
            img = img.transpose(Image.ROTATE_90)

        if self.mirror:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if self.flip_v:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

        fitted = self._fit_image(img)
        rgb = np.asarray(fitted, dtype=np.uint8)

        now = time.monotonic()
        preview_bytes = None
        if self.preview_clients > 0 and (now - self._last_preview_encode) >= 0.065:
            self._last_preview_encode = now
            preview_img = fitted.resize((640, 360), Image.BILINEAR)
            preview_buf = io.BytesIO()
            preview_img.save(preview_buf, format="JPEG", quality=65)
            preview_bytes = preview_buf.getvalue()

        with self._lock:
            self._current_rgb = rgb
            if preview_bytes is not None:
                self._latest_jpeg = preview_bytes
            self._last_frame_time = time.time()

        return src_size

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def get_status(self) -> dict:
        with self._lock:
            return {
                "active": self._cam is not None,
                "device": self.device_name,
                "backend": self.backend_name,
                "error": self.error,
                "width": self.width,
                "height": self.height,
                "fps": self.fps,
                "mirror": self.mirror,
                "flip_v": self.flip_v,
                "rotation": self.rotation,
                "fit_mode": self.fit_mode,
            }
