"""Regenerate crates/rustyplot-render/src/colormaps.bin from matplotlib.

Rows follow the order of `Colormap::ALL` in rustyplot-core; each is 256 sRGBA
bytes. Development-time only: the .bin is committed, matplotlib is not a
dependency of the library.
"""
import pathlib

import matplotlib

NAMES = ["viridis", "gray", "plasma", "magma", "inferno", "coolwarm"]
out = bytearray()
for name in NAMES:
    cmap = matplotlib.colormaps[name].resampled(256)
    for r, g, b, a in cmap(range(256)):
        out += bytes(round(c * 255) for c in (r, g, b, a))
dest = pathlib.Path(__file__).parent.parent / "crates/rustyplot-render/src/colormaps.bin"
dest.write_bytes(out)
print(f"wrote {len(out)} bytes to {dest}")
