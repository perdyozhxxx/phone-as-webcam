import argparse
import asyncio
import io
import json
import os
import ssl
import time
import webbrowser
from typing import Optional, Set

import qrcode
from aiohttp import WSMsgType, web

from certs import ensure_self_signed_cert, get_local_ips
from vcam import VirtualCameraManager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CERTS_DIR = os.path.join(BASE_DIR, "certs")


class PhoneCamServer:
    def __init__(
        self,
        https_port: int = 8443,
        http_port: int = 8080,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ):
        self.https_port = https_port
        self.http_port = http_port
        self.ips = get_local_ips()
        self.selected_ip = self.ips[0]

        self.vcam = VirtualCameraManager(width=width, height=height, fps=fps)

        self.phone_ws: Optional[web.WebSocketResponse] = None
        self.phone_ip: Optional[str] = None
        self.pc_clients: Set[web.WebSocketResponse] = set()

        # Frame pipeline (latest-frame-wins to prevent latency buildup)
        self._pending_jpeg: Optional[bytes] = None
        self._frame_event: Optional[asyncio.Event] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._stats_task: Optional[asyncio.Task] = None

        # Telemetry
        self.source_width = 0
        self.source_height = 0
        self.frames_total = 0
        self._window_frames = 0
        self._window_bytes = 0
        self._window_start = time.monotonic()
        self.current_fps = 0.0
        self.current_kbps = 0.0

    @property
    def phone_url(self) -> str:
        return "https://{}:{}/phone".format(self.selected_ip, self.https_port)

    def get_state_payload(self) -> dict:
        return {
            "type": "state",
            "ips": self.ips,
            "selected_ip": self.selected_ip,
            "https_port": self.https_port,
            "http_port": self.http_port,
            "phone_url": self.phone_url,
            "stream": {
                "connected": self.phone_ws is not None and not self.phone_ws.closed,
                "phone_ip": self.phone_ip,
                "fps": round(self.current_fps, 1),
                "kbps": round(self.current_kbps, 1),
                "source_width": self.source_width,
                "source_height": self.source_height,
                "frames_total": self.frames_total,
            },
            "vcam": self.vcam.get_status(),
        }

    async def broadcast_state(self) -> None:
        if not self.pc_clients:
            return
        payload = json.dumps(self.get_state_payload())
        dead = []
        for ws in list(self.pc_clients):
            if ws.closed:
                dead.append(ws)
                continue
            try:
                await ws.send_str(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.pc_clients.discard(ws)

    async def _frame_worker(self) -> None:
        loop = asyncio.get_event_loop()
        while True:
            await self._frame_event.wait()
            self._frame_event.clear()

            jpeg_bytes = self._pending_jpeg
            self._pending_jpeg = None
            if not jpeg_bytes:
                continue

            try:
                src_w, src_h = await loop.run_in_executor(
                    None, self.vcam.push_jpeg_frame, jpeg_bytes
                )
                self.source_width = src_w
                self.source_height = src_h
                self.frames_total += 1
                self._window_frames += 1
                self._window_bytes += len(jpeg_bytes)
            except Exception:
                # Ignore malformed frame
                pass
            finally:
                ws = self.phone_ws
                if ws is not None and not ws.closed:
                    try:
                        await ws.send_str("1")
                    except Exception:
                        pass

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            now = time.monotonic()
            dt = now - self._window_start
            if dt >= 0.5:
                self.current_fps = self._window_frames / dt
                self.current_kbps = (self._window_bytes / 1024.0) / dt
                self._window_frames = 0
                self._window_bytes = 0
                self._window_start = now
                await self.broadcast_state()

    async def on_startup(self, app: web.Application) -> None:
        self._frame_event = asyncio.Event()
        self._worker_task = asyncio.ensure_future(self._frame_worker())
        self._stats_task = asyncio.ensure_future(self._stats_loop())

    async def on_cleanup(self, app: web.Application) -> None:
        for task in (self._worker_task, self._stats_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        for ws in list(self.pc_clients):
            await ws.close()
        if self.phone_ws is not None and not self.phone_ws.closed:
            await self.phone_ws.close()
        self.vcam.close()

    # ---------------- HTTP Handlers ----------------

    async def handle_pc_index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(os.path.join(STATIC_DIR, "pc.html"))

    async def handle_phone_index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(os.path.join(STATIC_DIR, "phone.html"))

    async def handle_info(self, request: web.Request) -> web.Response:
        return web.json_response(self.get_state_payload())

    async def handle_qr(self, request: web.Request) -> web.Response:
        ip = request.query.get("ip", self.selected_ip)
        if ip not in self.ips:
            ip = self.selected_ip
        url = "https://{}:{}/phone".format(ip, self.https_port)

        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=2,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return web.Response(
            body=buf.getvalue(),
            content_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    async def handle_mjpeg(self, request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
            },
        )
        await response.prepare(request)
        self.vcam.preview_clients += 1
        try:
            while True:
                jpeg = self.vcam.get_latest_jpeg()
                part = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(jpeg)).encode("ascii")
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
                await response.write(part)
                await asyncio.sleep(0.066)  # ~15 FPS for dashboard preview
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            self.vcam.preview_clients = max(0, self.vcam.preview_clients - 1)
        return response

    # ---------------- WebSocket Handlers ----------------

    async def handle_ws_phone(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=10.0)
        await ws.prepare(request)

        # Replace previous phone connection if any
        if self.phone_ws is not None and not self.phone_ws.closed:
            try:
                await self.phone_ws.close(code=1000, message=b"Replaced by new device")
            except Exception:
                pass

        self.phone_ws = ws
        self.phone_ip = request.remote
        await self.broadcast_state()

        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if self._pending_jpeg is not None:
                        # Dropped overwritten frame: still ACK so phone in-flight counter stays synced
                        try:
                            await ws.send_str("1")
                        except Exception:
                            pass
                    self._pending_jpeg = msg.data
                    self._frame_event.set()
                elif msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        if data.get("type") == "ping":
                            await ws.send_str(
                                json.dumps({"type": "pong", "ts": data.get("ts")})
                            )
                    except ValueError:
                        pass
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            if self.phone_ws is ws:
                self.phone_ws = None
                self.phone_ip = None
                self.source_width = 0
                self.source_height = 0
                self.current_fps = 0.0
                self.current_kbps = 0.0
                self.vcam.show_standby()
                await self.broadcast_state()

        return ws

    async def handle_ws_pc(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.pc_clients.add(ws)

        await ws.send_str(json.dumps(self.get_state_payload()))

        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue

                action = data.get("action")
                if action == "set_transform":
                    if "mirror" in data:
                        self.vcam.mirror = bool(data["mirror"])
                    if "flip_v" in data:
                        self.vcam.flip_v = bool(data["flip_v"])
                    if "rotation" in data:
                        rot = int(data["rotation"])
                        if rot in (0, 90, 180, 270):
                            self.vcam.rotation = rot
                    if "fit_mode" in data and data["fit_mode"] in ("contain", "cover"):
                        self.vcam.fit_mode = data["fit_mode"]
                    await self.broadcast_state()
                elif action == "retry_vcam":
                    self.vcam.start_camera()
                    await self.broadcast_state()
                elif action == "set_ip":
                    ip = data.get("ip")
                    if ip in self.ips:
                        self.selected_ip = ip
                        await self.broadcast_state()
        finally:
            self.pc_clients.discard(ws)

        return ws

    def create_app(self) -> web.Application:
        app = web.Application()
        app.on_startup.append(self.on_startup)
        app.on_cleanup.append(self.on_cleanup)

        app.router.add_get("/", self.handle_pc_index)
        app.router.add_get("/phone", self.handle_phone_index)
        app.router.add_get("/api/info", self.handle_info)
        app.router.add_get("/api/qr", self.handle_qr)
        app.router.add_get("/preview.mjpg", self.handle_mjpeg)
        app.router.add_get("/ws/phone", self.handle_ws_phone)
        app.router.add_get("/ws/pc", self.handle_ws_pc)
        app.router.add_static("/static", STATIC_DIR)
        return app


async def run_server(args: argparse.Namespace) -> None:
    server = PhoneCamServer(
        https_port=args.https_port,
        http_port=args.http_port,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    cert_path, key_path = ensure_self_signed_cert(CERTS_DIR, server.ips)
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)

    app = server.create_app()
    runner = web.AppRunner(app)
    await runner.setup()

    # Local HTTP listener for PC Control Panel (no SSL warning on PC)
    http_site = web.TCPSite(runner, "127.0.0.1", args.http_port)
    await http_site.start()

    # LAN HTTPS listener for Phone browser camera access
    https_site = web.TCPSite(runner, "0.0.0.0", args.https_port, ssl_context=ssl_ctx)
    await https_site.start()

    pc_url = "http://127.0.0.1:{}".format(args.http_port)
    print("=" * 60)
    print("  PhoneCam запущен!")
    print("  Панель на ПК:        {}".format(pc_url))
    print("  Ссылка для телефона: {}".format(server.phone_url))
    vcam_info = server.vcam.get_status()
    if vcam_info["active"]:
        print(
            "  Виртуальная камера:  {} ({}x{} @ {}fps)".format(
                vcam_info["device"],
                vcam_info["width"],
                vcam_info["height"],
                vcam_info["fps"],
            )
        )
    else:
        print("  Виртуальная камера:  НЕ ПОДКЛЮЧЕНА ({})".format(vcam_info["error"]))
    print("=" * 60)
    print("  Нажмите Ctrl+C для остановки.")

    if not args.no_browser:
        webbrowser.open(pc_url)

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await runner.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="PhoneCam - Phone as PC Virtual Webcam")
    parser.add_argument("--https-port", type=int, default=8443, help="HTTPS port for phone")
    parser.add_argument("--http-port", type=int, default=8080, help="HTTP port for PC UI")
    parser.add_argument("--width", type=int, default=1280, help="Virtual webcam width")
    parser.add_argument("--height", type=int, default=720, help="Virtual webcam height")
    parser.add_argument("--fps", type=int, default=30, help="Virtual webcam FPS")
    parser.add_argument("--no-browser", action="store_true", help="Do not open PC browser")
    args = parser.parse_args()

    loop = asyncio.get_event_loop()
    try:
        loop.run_until_complete(run_server(args))
    except KeyboardInterrupt:
        print("\nОстановка PhoneCam...")
    finally:
        pending = [t for t in asyncio.Task.all_tasks(loop) if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()


if __name__ == "__main__":
    main()
