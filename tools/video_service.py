"""Read and frame finalized FlashHead AVI clips for streaming responses."""

from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator

FRAME_RATE = 25
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
MAX_SEGMENT_FRAMES = 24
MAX_SEGMENT_BYTES = 64 * 1024 * 1024
MAX_AUDIO_SECONDS = 35
MAX_SEGMENTS = MAX_AUDIO_SECONDS * FRAME_RATE
POLL_INTERVAL = 0.1


class SegmentError(Exception):
    """The native renderer produced incomplete or invalid segment output."""


@dataclass(frozen=True)
class Segment:
    path: Path
    index: int
    frame_offset: int
    frames: int


def multipart_boundary() -> str:
    return "vkfh_" + os.urandom(24).hex()


def avi_frames(path: Path) -> int:
    # The native AVI writer puts avih first in LIST hdrl. The declared
    # RIFF size covers the entire atomically published file, including idx1.
    with path.open("rb") as avi:
        size = os.fstat(avi.fileno()).st_size
        header = avi.read(88)
        if (
            not 88 <= size <= MAX_SEGMENT_BYTES
            or len(header) != 88
            or header[:4] != b"RIFF"
            or header[8:16] != b"AVI LIST"
            or header[20:28] != b"hdrlavih"
        ):
            raise SegmentError("invalid AVI segment header")
        riff_size = struct.unpack_from("<I", header, 4)[0]
        header_list_size = struct.unpack_from("<I", header, 16)[0]
        main_size, frame_us = struct.unpack_from("<II", header, 28)
        frames = struct.unpack_from("<I", header, 48)[0]
        streams = struct.unpack_from("<I", header, 56)[0]
        movie_offset = 20 + header_list_size
        if (
            riff_size + 8 != size
            or main_size != 56
            or frame_us != 1_000_000 // FRAME_RATE
            or streams != 2
            or not 1 <= frames <= MAX_SEGMENT_FRAMES
            or not len(header) <= movie_offset <= size - 12
        ):
            raise SegmentError("invalid AVI segment size or duration")
        avi.seek(movie_offset)
        movie = avi.read(12)
        if len(movie) != 12:
            raise SegmentError("incomplete AVI segment movie list")
        movie_kind, movie_size, movie_type = struct.unpack("<4sI4s", movie)
        index_offset = movie_offset + 8 + movie_size
        if (
            movie_kind != b"LIST"
            or movie_type != b"movi"
            or movie_size <= 4
            or index_offset + 8 + 32 * frames != size
        ):
            raise SegmentError("invalid AVI segment movie list")
        avi.seek(index_offset)
        if avi.read(8) != struct.pack("<4sI", b"idx1", 32 * frames):
            raise SegmentError("invalid AVI segment index")
        return frames


def iter_segments(
    video_path: Path,
    expected_frames: int,
    finished: Callable[[], bool],
    check_deadline: Callable[[], float],
) -> Iterator[Segment]:
    """Yield adjacent files and require the expected duration and native success."""
    index = frame_offset = 0
    while True:
        remaining = check_deadline()
        # Poll completion first so a final publication cannot race the last
        # lookup. A failed exit or worker reply raises from finished().
        complete = finished()
        piece = video_path.with_name(f"{video_path.name}.{index:06d}.avi")
        if piece.is_file():
            if index >= MAX_SEGMENTS or frame_offset >= expected_frames:
                raise SegmentError("unexpected extra AVI segment")
            frames = avi_frames(piece)
            if frame_offset + frames > expected_frames:
                raise SegmentError("AVI segment exceeds the expected duration")
            yield Segment(piece, index, frame_offset, frames)
            piece.unlink()
            index += 1
            frame_offset += frames
        elif complete:
            if (
                frame_offset != expected_frames
                or video_path.exists()
                or any(video_path.parent.glob(f"{video_path.name}.*"))
            ):
                raise SegmentError("incomplete AVI segment sequence")
            return
        else:
            time.sleep(min(POLL_INTERVAL, remaining))


def multipart_part_header(boundary: str, segment: Segment, content_type: str, size: int) -> bytes:
    extension = ".mp4" if content_type == "video/mp4" else ".avi"
    return (
        f"--{boundary}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {size}\r\n"
        f"Content-Disposition: inline; filename=segment-{segment.index:06d}{extension}\r\n"
        f"X-Sequence: {segment.index}\r\n"
        f"X-Frame-Offset: {segment.frame_offset}\r\n"
        f"X-Frame-Count: {segment.frames}\r\n"
        f"X-Frame-Rate: {FRAME_RATE}\r\n"
        f"X-Sample-Offset: {segment.frame_offset * SAMPLES_PER_FRAME}\r\n"
        f"X-Sample-Count: {segment.frames * SAMPLES_PER_FRAME}\r\n"
        f"X-Sample-Rate: {SAMPLE_RATE}\r\n\r\n"
    ).encode("ascii")


def copy_media(write: Callable[[bytes], None], media: BinaryIO, size: int) -> None:
    remaining = size
    while remaining:
        chunk = media.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise OSError("media output ended early")
        write(chunk)
        remaining -= len(chunk)
