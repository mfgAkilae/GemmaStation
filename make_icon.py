#!/usr/bin/env python3
"""Draw the Gemma Station icon (faceted prism diamond + live speed trace on a petrol tile) as a multi-size .ico."""

import struct
import sys
import zlib

BACKGROUND = (13, 31, 38)
PRISM = (92, 200, 214)
TRACE = (69, 196, 134)

DIAMOND = [(0.50, 0.16), (0.80, 0.50), (0.50, 0.84), (0.20, 0.50), (0.50, 0.16)]
PULSE = [(0.26, 0.52), (0.39, 0.52), (0.46, 0.36), (0.55, 0.65), (0.63, 0.52), (0.74, 0.52)]
SAMPLES = 4


def _distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5


def _inside_tile(x, y, radius=0.22):
    cx = min(max(x, radius), 1 - radius)
    cy = min(max(y, radius), 1 - radius)
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius


def render(size):
    rows = []
    for row in range(size):
        line = bytearray([0])
        for column in range(size):
            tile = prism = pulse = 0
            for sy in range(SAMPLES):
                for sx in range(SAMPLES):
                    x = (column + (sx + 0.5) / SAMPLES) / size
                    y = (row + (sy + 0.5) / SAMPLES) / size
                    if not _inside_tile(x, y):
                        continue
                    tile += 1
                    if any(_distance(x, y, *PULSE[i], *PULSE[i + 1]) <= 0.036 for i in range(len(PULSE) - 1)):
                        pulse += 1
                    elif any(_distance(x, y, *DIAMOND[i], *DIAMOND[i + 1]) <= 0.040 for i in range(len(DIAMOND) - 1)):
                        prism += 1
            total = SAMPLES * SAMPLES
            alpha = round(255 * tile / total)
            if tile:
                w_bg = (tile - prism - pulse) / tile
                w_p = prism / tile
                w_t = pulse / tile
                rgb = [round(BACKGROUND[i] * w_bg + PRISM[i] * w_p + TRACE[i] * w_t) for i in range(3)]
            else:
                rgb = list(BACKGROUND)
            line += bytes(rgb) + bytes([alpha])
        rows.append(bytes(line))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")


def write_ico(path, sizes=(16, 24, 32, 48, 64, 128, 256)):
    images = [render(size) for size in sizes]
    offset = 6 + 16 * len(images)
    directory = b""
    for size, image in zip(sizes, images):
        directory += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(image), offset)
        offset += len(image)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<HHH", 0, 1, len(images)) + directory + b"".join(images))


if __name__ == "__main__":
    write_ico(sys.argv[1] if len(sys.argv) > 1 else "gemma-station.ico")
