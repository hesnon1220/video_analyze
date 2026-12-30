"""Reuse the bundled subtitle fonts in the interface."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

FACES = {"JP": 0, "SC": 2, "TC": 3}
UI_FONTS = (("Sans", "TC"), ("Sans", "JP"), ("Sans", "SC"), ("Serif", "TC"), ("Serif", "JP"))
WEIGHTS = {"Regular": "100 500", "Bold": "600 900"}


def extract_face(collection: bytes, index: int) -> bytes:
    """Copy one face out of a font collection, which browsers cannot load directly."""
    if collection[:4] != b"ttcf":
        return collection
    start = struct.unpack_from(">I", collection, 12 + 4 * index)[0]
    count = struct.unpack_from(">H", collection, start + 4)[0]
    header = bytearray(collection[start:start + 12 + 16 * count])
    body = bytearray()
    offset = len(header)
    for i in range(count):
        entry = 12 + 16 * i
        table, length = struct.unpack_from(">II", header, entry + 8)
        struct.pack_into(">I", header, entry + 8, offset + len(body))
        body += collection[table:table + length]
        body += b"\0" * (-length % 4)
    return bytes(header + body)


def stylesheet(folder: Path) -> str:
    rules = []

    def face(family: str, file: str, weight: str) -> None:
        rules.append(f'@font-face{{font-family:"{family}";src:url("/desktop-fonts/{file}");'
                     f"font-weight:{weight};font-display:swap}}")

    for kind, region in UI_FONTS:
        for weight, span in WEIGHTS.items():
            if (folder / f"Noto{kind}CJK-{weight}.ttc").is_file():
                file = f"{kind}-{region}-{weight}.otf"
                face(f"Noto {kind} CJK {region}", file, span)
                if (kind, region) == ("Sans", "TC"):
                    face("Noto Sans TC", file, span)
    if (folder / "Outfit.ttf").is_file():
        face("Outfit", "Outfit.ttf", "100 900")
    return "\n".join(rules) + "\n"


def load(folder: Path, name: str) -> Optional[bytes]:
    if name == "Outfit.ttf":
        path = folder / name
        return path.read_bytes() if path.is_file() else None
    parts = name[:-4].split("-") if name.endswith(".otf") else []
    if len(parts) != 3 or (parts[0], parts[1]) not in UI_FONTS or parts[2] not in WEIGHTS:
        return None
    path = folder / f"Noto{parts[0]}CJK-{parts[2]}.ttc"
    return extract_face(path.read_bytes(), FACES[parts[1]]) if path.is_file() else None
