#!/usr/bin/env python3
"""Loopback HTTP wrapper for the vkllm FlashHead animate CLI."""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import io
import json
import math
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Callable, Iterator

if __package__:
    from . import video_service
else:
    import video_service

MAX_BODY = 32 * 1024 * 1024
MAX_IMAGE = 12 * 1024 * 1024
MAX_WAV = 8 * 1024 * 1024
REQUEST_TIMEOUT = 30.0
WRITE_TIMEOUT = 30.0
MAX_CONNECTIONS = 8
DEFAULT_SEED = 42
MAX_SEED = 2_147_483_647
TOKEN_ENV = "VKLLM_FLASHHEAD_TOKEN"
SEED_RE = re.compile(r"[0-9]{1,10}\Z")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


class RequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class RenderError(RequestError):
    pass


class ClientDisconnected(ConnectionError):
    pass


@dataclass(frozen=True)
class Config:
    exe: Path
    model: Path
    gpu: str
    gpu_device: int | None
    threads: int | None
    timeout: float
    authorization: bytes | None
    ffmpeg: Path | None
    persistent: bool = False
    compute_options: tuple[str, ...] = ()
    auto: bool = False
    ram_limit_mib: int | None = None
    first_clip_timeout: float | None = None


@dataclass(frozen=True)
class RenderRequest:
    portrait: bytes
    audio: bytes
    seed: int
    frames: int
    fallback_audio: bool


class DeadlineReader(io.RawIOBase):
    """Apply a single deadline across all socket reads for a request."""

    def __init__(self, connection: socket.socket) -> None:
        super().__init__()
        self.connection = connection
        self.deadline = time.monotonic() + REQUEST_TIMEOUT

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray) -> int:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request read timed out")
        self.connection.settimeout(remaining)
        return self.connection.recv_into(buffer)


def decode_field(value: object, limit: int) -> bytes:
    if not isinstance(value, str) or len(value) > ((limit + 2) // 3) * 4:
        raise ValueError("invalid or oversized base64 field")
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 field") from exc
    if not data or len(data) > limit:
        raise ValueError("empty or oversized input")
    return data


def validate_wav(data: bytes) -> int:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("wav must be RIFF/WAVE")
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            channels = audio.getnchannels()
            rate = audio.getframerate()
            frames = audio.getnframes()
            if (
                channels not in (1, 2)
                or audio.getsampwidth() != 2
                or not 8000 <= rate <= 48000
                or not 0 < frames <= video_service.MAX_AUDIO_SECONDS * rate
                or audio.getcomptype() != "NONE"
            ):
                raise ValueError("wav must be PCM16 mono/stereo, 8-48 kHz, and at most 35 seconds")
            audio.setpos(frames - 1)
            if len(audio.readframes(1)) != channels * 2:
                raise ValueError("incomplete PCM wav")
            return (frames * video_service.FRAME_RATE + rate - 1) // rate
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid PCM wav") from exc


def parse_json_integer(value: str) -> int:
    if len(value) > 11:
        raise ValueError("JSON integer too large")
    return int(value)


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError("duplicate JSON field")
        obj[name] = value
    return obj


def parse_inputs(raw: bytes) -> RenderRequest:
    try:
        obj = json.loads(raw, parse_int=parse_json_integer, object_pairs_hook=unique_json_object)
    except (ValueError, RecursionError) as exc:
        raise RequestError(400, "invalid JSON body") from exc
    if not isinstance(obj, dict) or set(obj) - {"portrait", "wav", "seed", "fallback"}:
        raise RequestError(400, "expected portrait, wav, optional seed and optional fallback")
    try:
        portrait = decode_field(obj.get("portrait"), MAX_IMAGE)
        if not portrait.startswith((PNG_MAGIC, JPEG_MAGIC)):
            raise ValueError("portrait must be PNG or JPEG")
        wav_data = decode_field(obj.get("wav"), MAX_WAV)
        frames = validate_wav(wav_data)
        if "fallback" in obj and obj["fallback"] != "audio":
            raise ValueError('fallback must be "audio" when supplied')

        seed = obj.get("seed", DEFAULT_SEED)
        if isinstance(seed, str) and SEED_RE.fullmatch(seed):
            seed = int(seed)
        if type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise ValueError("seed must be an integer from 0 to 2147483647")
    except ValueError as exc:
        raise RequestError(400, str(exc)) from exc
    return RenderRequest(portrait, wav_data, seed, frames, "fallback" in obj)


class RenderWorker:
    """One native model session used by whichever request has admission."""

    def __init__(self) -> None:
        self.temp: tempfile.TemporaryDirectory | None = None
        self.child: subprocess.Popen[bytes] | None = None
        self.command: tuple[str, ...] = ()

    def stop(self) -> None:
        child = self.child
        if child is None:
            return
        child.kill()
        child.wait()
        child.stdin.close()
        child.stdout.close()
        self.child = None
        self.command = ()

    @contextmanager
    def files(self) -> Iterator[Path]:
        if self.temp is None:
            self.temp = tempfile.TemporaryDirectory(prefix="vkfh-worker-")
        temp = self.temp
        directory = Path(temp.name)
        try:
            yield directory
        finally:
            try:
                for path in directory.iterdir():
                    path.unlink()
            except OSError:
                # A failed deletion must never expose one request's clip to
                # another. Start the next worker with fresh fixed paths.
                self.temp = None
                self.stop()
                temp.cleanup()
                raise

    @contextmanager
    def start(
        self, command: list[str], env: dict[str, str], seed: int, stderr: int | None
    ) -> Iterator[Callable[[], bool]]:
        if self.child is not None and (self.child.poll() is not None or self.command != tuple(command)):
            self.stop()
        if self.child is None:
            try:
                self.child = subprocess.Popen(
                    [*command, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=stderr, env=env,
                )
            except OSError as exc:
                raise RenderError(500, "could not launch generation") from exc
            self.command = tuple(command)

        child = self.child
        reply = b""

        # Windows pipes do not support select(). Only one tiny command and
        # one bounded acknowledgement can be outstanding in this server.
        def exchange() -> None:
            nonlocal reply
            try:
                child.stdin.write(f"RUN {seed}\n".encode("ascii"))
                child.stdin.flush()
                reply = child.stdout.readline(5)
            except (OSError, ValueError):
                pass

        thread = threading.Thread(target=exchange)

        def finished() -> bool:
            if thread.is_alive():
                return False
            if reply not in (b"OK\n", b"OK\r\n"):
                raise RenderError(500, "generation failed")
            return True

        thread.start()
        try:
            yield finished
        except BaseException:
            self.stop()
            raise
        finally:
            thread.join()

    def close(self) -> None:
        try:
            if self.child is not None:
                # Server shutdown runs between jobs. EOF lets the native
                # session release the mapped model and device normally.
                self.child.stdin.close()
                try:
                    self.child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            self.stop()
            if self.temp is not None:
                self.temp.cleanup()


class FlashHeadServer(ThreadingMixIn, HTTPServer):
    def __init__(self, port: int, config: Config) -> None:
        self.config = config
        self.worker: RenderWorker | None = None
        self.admission = threading.Lock()
        self.connections = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.stopping = threading.Event()
        self.child_env = dict(os.environ)
        self.child_env.pop(TOKEN_ENV, None)
        self.allowed_hosts = {
            "127.0.0.1",
            "localhost",
            f"127.0.0.1:{port}",
            f"localhost:{port}",
        }
        super().__init__(("127.0.0.1", port), Handler)
        if config.persistent:
            self.worker = RenderWorker()

    def process_request(self, request: socket.socket, client_address) -> None:
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request: socket.socket, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def ready(self) -> bool:
        config = self.config
        return (
            not self.stopping.is_set()
            and not self.admission.locked()
            and config.exe.is_file()
            and config.model.is_file()
            and (config.ffmpeg is None or config.ffmpeg.is_file())
        )

    def server_close(self) -> None:
        self.stopping.set()
        try:
            super().server_close()
        finally:
            if self.worker is not None:
                self.worker.close()


class Handler(BaseHTTPRequestHandler):
    server: FlashHeadServer
    server_version = "FlashHeadLocal/1"
    protocol_version = "HTTP/1.1"
    response_started = False

    def setup(self) -> None:
        super().setup()
        self.rfile.close()
        self.rfile = io.BufferedReader(DeadlineReader(self.connection))

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def handle_expect_100(self) -> bool:
        # Send the interim response only after checking the request headers.
        return True

    def send_content_headers(
        self,
        status: int,
        content_type: str,
        size: int | None,
        *,
        timeout: float = WRITE_TIMEOUT,
        fallback_audio: bool = False,
    ) -> None:
        self.close_connection = True
        self.response_started = True
        self.connection.settimeout(timeout)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if size is not None:
            self.send_header("Content-Length", str(size))
        if fallback_audio:
            self.send_header("X-FlashHead-Fallback", "audio")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def reply_error(self, status: int, message: str) -> None:
        if self.response_started:
            return
        body = json.dumps({"error": message}).encode("utf-8")
        try:
            self.send_content_headers(status, "application/json", len(body))
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            pass

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # BaseHTTPRequestHandler can include the untrusted request line in its message.
        self.reply_error(code, self.responses.get(code, ("request failed", ""))[0])

    def authenticate(self) -> None:
        if self.headers.defects or any(
            "\r" in value or "\n" in value for _, value in self.headers.raw_items()
        ):
            raise RequestError(400, "invalid headers")

        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.allowed_hosts:
            raise RequestError(400, "invalid host")

        expected = self.server.config.authorization
        if expected is not None:
            auth = self.headers.get_all("Authorization", [])
            if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("latin-1"), expected):
                raise RequestError(401, "unauthorized")

    def request_size(self) -> int:
        if self.headers.get_all("Transfer-Encoding") is not None:
            raise RequestError(400, "transfer encoding is unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) > 1:
            raise RequestError(400, "duplicate content length")
        if not lengths or not lengths[0].isascii() or not lengths[0].isdigit():
            raise RequestError(411, "content length required")
        length = lengths[0].lstrip("0")
        if not length or len(length) > len(str(MAX_BODY)) or int(length) > MAX_BODY:
            raise RequestError(413, "request too large")

        content_types = self.headers.get_all("Content-Type", [])
        if len(content_types) != 1 or self.headers.get_content_type() != "application/json":
            raise RequestError(415, "expected application/json")
        expect = self.headers.get_all("Expect", [])
        if expect and (len(expect) != 1 or expect[0].lower() != "100-continue"):
            raise RequestError(417, "unsupported expectation")
        return int(length)

    def before_deadline(self, deadline: float, label: str) -> float:
        # A reset is observable during rendering. A clean EOF can also
        # come from a client half-closing its request socket.
        if self.server.stopping.is_set() or self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
            raise ClientDisconnected()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RenderError(504, f"{label} timed out")
        return remaining

    @contextmanager
    def start_process(
        self, command: list[str], label: str, stderr: int | None = subprocess.DEVNULL
    ) -> Iterator[Callable[[], bool]]:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                env=self.server.child_env,
            )
        except OSError as exc:
            raise RenderError(500, f"could not launch {label}") from exc

        def finished() -> bool:
            status = process.poll()
            if status is None:
                return False
            if status != 0:
                raise RenderError(500, f"{label} failed")
            return True

        try:
            yield finished
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()

    def wait_for(self, finished: Callable[[], bool], deadline: float, label: str) -> None:
        while True:
            remaining = self.before_deadline(deadline, label)
            if finished():
                return
            time.sleep(min(video_service.POLL_INTERVAL, remaining))

    def render(self, directory: Path, request: RenderRequest, streaming: bool) -> None:
        config = self.server.config
        worker = self.server.worker
        suffix = ".png" if request.portrait.startswith(PNG_MAGIC) else ".jpg"
        portrait_path = directory / ("portrait.image" if worker else "portrait" + suffix)
        wav_path = directory / "audio.wav"
        avi_path = directory / "result.avi"
        portrait_path.write_bytes(request.portrait)
        wav_path.write_bytes(request.audio)

        command = [
            str(config.exe), "--animate", "-m", str(config.model),
            "--portrait", str(portrait_path), "--audio", str(wav_path),
            "--video", str(avi_path), "--gpu", config.gpu, *config.compute_options,
        ]
        if config.threads is not None:
            command.extend(("-t", str(config.threads)))
        if config.gpu_device is not None:
            command.extend(("--gpu-device", str(config.gpu_device)))
        command.extend(planning_flags(config.auto, config.ram_limit_mib))
        if streaming:
            command.append("--segments")

        started = time.monotonic()
        deadline = started + config.timeout
        self.before_deadline(deadline, "generation")
        stderr = None if "--progress" in config.compute_options else subprocess.DEVNULL
        if worker is None:
            generation = self.start_process([*command, "--seed", str(request.seed)], "generation", stderr)
        else:
            generation = worker.start(command, self.server.child_env, request.seed, stderr)
        with generation as finished:
            if streaming:
                first_deadline = deadline
                if config.first_clip_timeout is not None:
                    first_deadline = min(deadline, started + config.first_clip_timeout)
                self.send_segments(avi_path, finished, request.frames, deadline, first_deadline)
                return
            self.wait_for(finished, deadline, "generation")

        path, content_type = self.encode_video(avi_path, directory / "result.mp4", deadline)
        self.before_deadline(deadline, "generation")
        self.send_video(path, content_type)

    def encode_video(self, avi_path: Path, mp4_path: Path, deadline: float) -> tuple[Path, str]:
        config = self.server.config
        if not avi_path.is_file() or avi_path.stat().st_size == 0:
            raise RenderError(500, "generation produced no video")
        if config.ffmpeg is None:
            return avi_path, "video/x-msvideo"

        self.before_deadline(deadline, "MP4 encoding")
        with self.start_process(
            [
                str(config.ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-xerror",
                "-protocol_whitelist", "file", "-f", "avi", "-i", str(avi_path),
                "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264",
                "-preset", "veryfast", "-pix_fmt", "yuv420p", "-threads", "2",
                "-c:a", "aac", "-movflags", "+faststart", str(mp4_path),
            ],
            "MP4 encoding",
        ) as finished:
            self.wait_for(finished, deadline, "MP4 encoding")
        return mp4_path, "video/mp4"

    def write_body(self, data: bytes, deadline: float) -> None:
        try:
            self.connection.settimeout(self.before_deadline(deadline, "response write"))
            self.wfile.write(data)
        except OSError as exc:
            raise ClientDisconnected() from exc

    def send_video(self, path: Path, content_type: str) -> None:
        try:
            with path.open("rb") as video:
                size = os.fstat(video.fileno()).st_size
                if size <= 0:
                    raise RenderError(500, "generation produced no video")
                deadline = time.monotonic() + WRITE_TIMEOUT
                self.send_content_headers(200, content_type, size)
                video_service.copy_media(lambda data: self.write_body(data, deadline), video, size)
        except OSError as exc:
            if self.response_started:
                raise ClientDisconnected() from exc
            raise RenderError(500, "could not read generated video") from exc

    def send_segments(
        self,
        avi_path: Path,
        finished: Callable[[], bool],
        frames: int,
        deadline: float,
        first_deadline: float,
    ) -> None:
        boundary = video_service.multipart_boundary()
        mp4_path = avi_path.with_name("segment.mp4")

        def check_generation() -> float:
            if not self.response_started:
                return self.before_deadline(first_deadline, "first clip")
            return self.before_deadline(deadline, "generation")

        segments = video_service.iter_segments(avi_path, frames, finished, check_generation)
        try:
            for piece in segments:
                clip_deadline = deadline if self.response_started else first_deadline
                path, content_type = self.encode_video(piece.path, mp4_path, clip_deadline)
                finished()
                with path.open("rb") as video:
                    size = os.fstat(video.fileno()).st_size
                    if not 0 < size <= video_service.MAX_SEGMENT_BYTES:
                        raise RenderError(500, "invalid generated clip size")
                    write_deadline = min(deadline, time.monotonic() + WRITE_TIMEOUT)
                    if not self.response_started:
                        check_generation()
                        self.send_content_headers(
                            200, f"multipart/mixed; boundary={boundary}", None,
                            timeout=self.before_deadline(write_deadline, "response write"),
                        )
                    self.write_body(
                        video_service.multipart_part_header(boundary, piece, content_type, size),
                        write_deadline,
                    )
                    video_service.copy_media(lambda data: self.write_body(data, write_deadline), video, size)
                    self.write_body(b"\r\n", write_deadline)
                mp4_path.unlink(missing_ok=True)
        except ClientDisconnected:
            raise
        except (OSError, video_service.SegmentError) as exc:
            message = str(exc) if isinstance(exc, video_service.SegmentError) else "could not read generated clip"
            raise RenderError(500, message) from exc

        write_deadline = min(deadline, time.monotonic() + WRITE_TIMEOUT)
        self.write_body(f"--{boundary}--\r\n".encode("ascii"), write_deadline)

    def do_GET(self) -> None:
        try:
            if self.path not in ("/healthz", "/readyz"):
                raise RequestError(404, "not found")
            self.authenticate()
            ready = self.path == "/healthz" or self.server.ready()
            body = b'{"status":"ok"}' if ready else b'{"status":"unavailable"}'
            self.send_content_headers(200 if ready else 503, "application/json", len(body))
            if self.command != "HEAD":
                self.wfile.write(body)
        except RequestError as exc:
            self.reply_error(exc.status, str(exc))
        except OSError:
            self.close_connection = True

    do_HEAD = do_GET

    def do_POST(self) -> None:
        try:
            streaming = self.path == "/v1/animate/stream"
            if not streaming and self.path != "/v1/animate":
                raise RequestError(404, "not found")
            self.authenticate()
            size = self.request_size()
            if self.server.stopping.is_set() or not self.server.admission.acquire(blocking=False):
                raise RequestError(503, "generation service busy")
            try:
                if self.headers.get("Expect"):
                    self.send_response_only(100)
                    self.end_headers()
                try:
                    raw = self.rfile.read(size)
                except TimeoutError as exc:
                    raise RequestError(408, "request read timed out") from exc
                if len(raw) != size:
                    raise RequestError(400, "incomplete request body")
                request = parse_inputs(raw)
                del raw
                worker = self.server.worker
                files = worker.files() if worker is not None else tempfile.TemporaryDirectory(prefix="vkfh-")
                try:
                    with files as temp:
                        self.render(Path(temp), request, streaming)
                except RenderError:
                    if self.response_started or not request.fallback_audio:
                        raise
                    deadline = time.monotonic() + WRITE_TIMEOUT
                    self.send_content_headers(200, "audio/wav", len(request.audio), fallback_audio=True)
                    self.write_body(request.audio, deadline)
            finally:
                self.server.admission.release()
        except RequestError as exc:
            self.reply_error(exc.status, str(exc))
        except ConnectionError:
            self.close_connection = True
        except OSError:
            self.reply_error(500, "could not process render files")


def planning_flags(automatic: bool, limit: int | None) -> list[str]:
    flags = ["--auto"] if automatic else []
    if limit is not None:
        flags.extend(("--ram-limit-mib", str(limit)))
    return flags


def memory_limit(value: str) -> int:
    limit = int(value)
    if not 1 <= limit <= MAX_SEED:
        raise argparse.ArgumentTypeError("expected a positive 32-bit MiB limit")
    return limit


def add_compute_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--auto", action="store_true", help="enable native automatic FlashHead planning")
    parser.add_argument("--ram-limit-mib", type=memory_limit, help="cap mapping plus live tensor bytes in MiB")
    parser.set_defaults(compute_options=[])
    for option, help_text in (
        ("--fast", "enable all three optimized Vulkan operations"),
        ("--gpu-attention", "enable Vulkan attention"),
        ("--gpu-conv", "enable Vulkan convolutions"),
        ("--gpu-ffn", "enable Vulkan feed-forward layers"),
        ("--fp16", "request FP16 compute on a supported device"),
    ):
        parser.add_argument(option, action="append_const", dest="compute_options", const=option, help=help_text)
    progress = parser.add_mutually_exclusive_group()
    for option in ("--progress", "--no-progress"):
        progress.add_argument(option, action="append_const", dest="compute_options", const=option)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--gpu", choices=("auto", "0", "-1"), default="auto")
    parser.add_argument("--gpu-device", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--persistent", action="store_true", help="reuse one native model and portrait")
    parser.add_argument("--supervise", action="store_true", help="watch the HTTP listener and restart it on failure")
    add_compute_options(parser)
    parser.add_argument(
        "--timeout", type=float, default=600, help="combined render and encode deadline in seconds"
    )
    parser.add_argument(
        "--first-clip-timeout", type=float,
        help="optional shorter deadline in seconds to render and encode the first streaming clip",
    )
    parser.add_argument("--ffmpeg", type=Path, help="optional FFmpeg executable for MP4 output")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    if args.gpu == "0" and args.gpu_device is not None:
        parser.error("--gpu-device requires Vulkan")
    if args.first_clip_timeout is not None and (
        not math.isfinite(args.first_clip_timeout) or args.first_clip_timeout <= 0
    ):
        parser.error("--first-clip-timeout must be positive and finite")
    if (
        not math.isfinite(args.timeout)
        or args.timeout <= 0
        or (args.threads is not None and args.threads < 1)
        or (args.gpu_device is not None and args.gpu_device < 0)
    ):
        parser.error("expected a positive finite timeout, positive threads and RAM limit, and a nonnegative GPU device")

    exe = args.exe.resolve()
    model = args.model.resolve()
    ffmpeg = args.ffmpeg.resolve() if args.ffmpeg is not None else None
    if not exe.is_file() or not model.is_file():
        parser.error("--exe and --model must name existing files")
    if ffmpeg is not None and not ffmpeg.is_file():
        parser.error("--ffmpeg must name an existing file")
    token = os.environ.get(TOKEN_ENV)
    authorization = b"Bearer " + token.encode("utf-8", "surrogateescape") if token else None
    config = Config(
        exe=exe,
        model=model,
        gpu=args.gpu,
        gpu_device=args.gpu_device,
        threads=args.threads,
        timeout=args.timeout,
        authorization=authorization,
        ffmpeg=ffmpeg,
        persistent=args.persistent,
        compute_options=tuple(args.compute_options),
        auto=args.auto,
        ram_limit_mib=args.ram_limit_mib,
        first_clip_timeout=args.first_clip_timeout,
    )
    if args.supervise:
        if __package__:
            from .video_supervisor import supervise
        else:
            from video_supervisor import supervise
        supervise(serve, args.port, config)
    else:
        serve(args.port, config)


def serve(port: int, config: Config, pulse=None) -> None:
    # Unwind the request context on service-manager shutdown as on Ctrl+C.
    old_handler = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with FlashHeadServer(port, config) as server:
            if pulse is not None:
                def heartbeat():
                    pulse.value = time.monotonic()
                server.service_actions = heartbeat
            print(f"FlashHead API listening at http://127.0.0.1:{port}/v1/animate", flush=True)
            server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, old_handler)


if __name__ == "__main__":
    main()
