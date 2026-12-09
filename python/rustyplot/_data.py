"""Conversion of user data into the flat float32 buffers the renderer expects.

This module is the single seam through which all array input passes. Only numpy is
supported today; pandas, xarray and scipp support will be added here and nowhere else.
"""

from __future__ import annotations

import numpy as np

from ._colormap_names import COLORMAPS
from ._css_colors import CSS_COLORS

# Libraries we intend to support natively later, detected to give a useful error now.
_PLANNED = {
    "pandas": "pass `series.to_numpy()`",
    "xarray": "pass `array.values`",
    "scipp": "pass `variable.values`",
}


def _as_array(data, name: str) -> np.ndarray:
    module = type(data).__module__.split(".")[0]
    if module in _PLANNED:
        raise TypeError(
            f"rustyplot does not accept {module} objects yet: {_PLANNED[module]} "
            f"for `{name}` instead."
        )
    if isinstance(data, np.ma.MaskedArray):
        # `np.asarray` would silently drop the mask. NaN is how masked entries
        # travel: the renderer hides non-finite values, and range finding
        # already skips them.
        return np.ma.filled(data.astype(np.float64), np.nan)
    return np.asarray(data)


def underlying(data) -> np.ndarray | None:
    """The data under the mask of a numpy masked array, as float32 with NaN
    everywhere else; `None` when nothing is masked.

    A masked entry whose underlying value is not finite has nothing to show,
    so it stays hidden whatever style the mask is given.
    """
    if not isinstance(data, np.ma.MaskedArray):
        return None
    mask = np.ma.getmaskarray(data)
    if not mask.any():
        return None
    raw = np.ma.getdata(data).astype(np.float32)
    return np.ascontiguousarray(np.where(mask & np.isfinite(raw), raw, np.float32(np.nan)))


def to_masked_fields(masked) -> dict:
    """Validate how masked cells or points are drawn: `None` (hidden), or
    `{"color": ...}` for a flat colour, or `{"cmap": ...}` to show the data
    under the mask through another colormap. Returns the wire form."""
    if masked is None:
        return {"color": [], "cmap": ""}
    if not isinstance(masked, dict) or set(masked) - {"color", "cmap"}:
        raise TypeError(
            "`masked` is a dict with either a \"color\" or a \"cmap\" entry, "
            f"e.g. masked={{\"color\": \"#808080\"}}; got {masked!r}."
        )
    if "color" in masked and "cmap" in masked:
        raise ValueError("`masked` takes a \"color\" or a \"cmap\", not both.")
    if "color" in masked:
        return {"color": [float(c) for c in to_colors(masked["color"], 1).ravel()], "cmap": ""}
    if "cmap" in masked:
        return {"color": [], "cmap": check_cmap(masked["cmap"])}
    return {"color": [], "cmap": ""}


def to_masked_line(masked) -> dict:
    """Validate how the masked stretches of a line are drawn, and return the wire form.

    `None` or `{}` leave masked points out. Any key shows them, the line
    running through the underlying values, and restyles that stretch:
    `style` ("solid" or "dashed"), `width`, `color`, and `marker` (the style
    of a marker drawn on masked points, which are otherwise left bare when
    only `color` is given on a line without markers). Whatever is left out
    follows the line itself.
    """
    if masked is None:
        masked = {}
    if not isinstance(masked, dict) or set(masked) - {"style", "width", "color", "marker"}:
        raise TypeError(
            "`masked` is a dict with any of \"style\", \"width\", \"color\" and \"marker\", "
            f"e.g. masked={{\"style\": \"dashed\", \"color\": \"#808080\"}}; got {masked!r}."
        )
    width = masked.get("width")
    if width is not None:
        width = float(width)
        if not (0 < width < float("inf")):
            raise ValueError(f"masked line `width` must be positive, got {width}.")
    color = masked.get("color")
    style = masked.get("style")
    marker = masked.get("marker")
    return {
        "active": bool(masked),
        "style": "" if style is None else check_choice(style, ("solid", "dashed"), "masked line style"),
        "width": width,
        "color": [] if color is None else [float(c) for c in to_colors(color, 1).ravel()],
        "marker": "" if marker is None else check_choice(marker, ("o",), "masked marker style"),
    }


def fill_masked(data: np.ndarray, under: np.ndarray | None) -> np.ndarray:
    """`data` with the entries hidden by a mask filled in from `under`
    (the output of [`underlying`][rustyplot._data.underlying])."""
    if under is None:
        return data
    return np.where(np.isnan(data) & np.isfinite(under), under, data).astype(np.float32)


def to_float32(data, name: str) -> np.ndarray:
    """Return a contiguous 1-D float32 copy of `data`."""
    array = _as_array(data, name)
    if array.ndim != 1:
        raise ValueError(f"`{name}` must be one-dimensional, got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"`{name}` is empty; there is nothing to plot.")
    return np.ascontiguousarray(array, dtype=np.float32)


def to_errors(value, n: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Normalise error sizes to float32 `(lower, upper)` arrays of length `n`.

    A scalar is the same error everywhere; a 1-D array or list gives each
    point its own, symmetric; a tuple `(lower, upper)` is asymmetric. Only a
    tuple counts as a pair, since a list of two could be two points' errors.
    NaN (or a masked entry) draws no bar for that point.
    """
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(
                f"`{name}` as a tuple is (lower, upper), so it needs 2 elements, got {len(value)}; "
                "pass a list or array for one error per point."
            )
        pair = [_error_side(v, n, name) for v in value]
        return pair[0], pair[1]
    side = _error_side(value, n, name)
    return side, side


def _error_side(value, n: int, name: str) -> np.ndarray:
    array = _as_array(value, name)
    if array.ndim == 2 and array.shape[0] == 2:
        raise ValueError(
            f"`{name}` has shape {array.shape}, which is ambiguous; for asymmetric errors "
            f"pass a tuple, `{name}=(lower, upper)`."
        )
    if array.ndim > 1:
        raise ValueError(f"`{name}` must be a scalar or one-dimensional, got shape {array.shape}.")
    array = array.astype(np.float32)
    if array.ndim == 0:
        array = np.full(n, array, dtype=np.float32)
    elif array.size != n:
        raise ValueError(
            f"`{name}` has {array.size} elements but there are {n} points; "
            "pass one error per point, or a single number."
        )
    if np.any(np.isinf(array)) or np.any(array < 0):
        raise ValueError(f"`{name}` must be non-negative and finite (NaN draws no bar).")
    return np.ascontiguousarray(array)


def to_errorbars(errorbars) -> dict:
    """Validate the error bar style and return the wire form."""
    if errorbars is None:
        errorbars = {}
    if not isinstance(errorbars, dict) or set(errorbars) - {"width", "color", "cap"}:
        raise TypeError(
            "`errorbars` is a dict with any of \"width\", \"color\" and \"cap\", "
            f"e.g. errorbars={{\"cap\": 4}}; got {errorbars!r}."
        )
    width = float(errorbars.get("width", 1.0))
    cap = float(errorbars.get("cap", 0.0))
    if not (0 < width < float("inf")):
        raise ValueError(f"error bar `width` must be positive, got {width}.")
    if not (0 <= cap < float("inf")):
        raise ValueError(f"error bar `cap` is a length in pixels and cannot be negative, got {cap}.")
    color = errorbars.get("color")
    return {
        "width": width,
        "cap": cap,
        "color": [] if color is None else [float(c) for c in to_colors(color, 1).ravel()],
    }


STEP_WHERE = ("pre", "post", "mid")


def step_vertices(xs: np.ndarray, ys: np.ndarray, where: str | None) -> tuple[np.ndarray, np.ndarray]:
    """The staircase polyline for a step plot, as float32 `(x, y)`.

    `len(xs) == len(ys) + 1` means `xs` are bin edges: `ys[i]` holds between
    `xs[i]` and `xs[i + 1]`, and there is no choice to make, so `where` must
    be `None`. With `len(xs) == len(ys)`, `where` follows matplotlib:
    `"pre"` holds `ys[i]` back to `xs[i - 1]`, `"post"` on to `xs[i + 1]`,
    and `"mid"` changes halfway between neighbours.
    """
    nx, ny = xs.size, ys.size
    if nx == ny + 1:
        if where is not None:
            raise ValueError(
                f"`x` has {nx} elements and `y` has {ny}, so `x` holds bin edges and the "
                f"steps are fully determined; drop `where={where!r}`. (Pass {ny} x values "
                "to place the steps with `where` instead.)"
            )
        x2 = np.repeat(xs, 2)[1:-1]
        y2 = np.repeat(ys, 2)
    elif nx == ny:
        where = check_choice("pre" if where is None else where, STEP_WHERE, "`where`")
        # A sample with no x has no place to draw; its y must not leak into
        # a neighbouring step as a spike.
        ys = np.where(np.isfinite(xs), ys, np.float32(np.nan))
        x2 = np.repeat(xs, 2)
        y2 = np.repeat(ys, 2)
        if where == "pre":
            x2, y2 = x2[:-1], y2[1:]
        elif where == "post":
            x2, y2 = x2[1:], y2[:-1]
        else:
            mid = np.repeat((xs[:-1].astype(np.float64) + xs[1:]) / 2, 2)
            x2 = np.concatenate(([xs[0]], mid, [xs[-1]]))
    else:
        raise ValueError(
            f"`x` has {nx} elements and `y` has {ny}; a step plot needs {ny} x values "
            f"(step positions, placed with `where`) or {ny + 1} (bin edges)."
        )
    return np.ascontiguousarray(x2, dtype=np.float32), np.ascontiguousarray(y2, dtype=np.float32)


def step_expand(xs, ys, ux, uy, where):
    """`step_vertices` for the data as drawn, plus the same staircase for the
    data under its masks (`None` when nothing is masked), which lets the
    renderer show the masked stretches."""
    x2, y2 = step_vertices(xs, ys, where)
    if ux is None and uy is None:
        return x2, y2, None, None
    under_x, under_y = step_vertices(fill_masked(xs, ux), fill_masked(ys, uy), where)
    return x2, y2, under_x, under_y


ORIGINS = ("lower", "upper")


def to_image(z) -> np.ndarray:
    """Return a contiguous 2-D float32 copy of `z`, shape `(ny, nx)`."""
    array = _as_array(z, "z")
    if array.ndim == 3 and array.shape[2] in (3, 4):
        raise ValueError(
            f"`z` has shape {array.shape}, which looks like an RGB(A) image; only "
            "scalar 2-D data is supported so far. Pass a single channel, "
            "e.g. `z[..., 0]`."
        )
    if array.ndim != 2:
        raise ValueError(f"`z` must be two-dimensional, got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"`z` is empty (shape {array.shape}); there is nothing to plot.")
    return np.ascontiguousarray(array, dtype=np.float32)


def to_extent(extent, nx: int, ny: int) -> tuple[float, float, float, float]:
    """Validate `(left, right, bottom, top)`, defaulting to pixel centres on integers."""
    if extent is None:
        return (-0.5, nx - 0.5, -0.5, ny - 0.5)
    # float32 is what the renderer sees, so check what it will actually get:
    # two edges that differ only beyond float32 precision are equal there.
    with np.errstate(over="ignore"):
        values = np.asarray(extent, dtype=np.float32).reshape(-1)
    if values.size != 4 or not np.all(np.isfinite(values)):
        raise ValueError("`extent` must be four finite numbers: (left, right, bottom, top).")
    left, right, bottom, top = (float(v) for v in values)
    if left >= right or bottom >= top:
        raise ValueError(
            f"`extent` must have left < right and bottom < top, got {(left, right, bottom, top)}. "
            "To put row 0 at the top, pass `origin='upper'` rather than reversing the extent."
        )
    return (left, right, bottom, top)


def to_grid_coords(values, n: int, name: str) -> np.ndarray:
    """Validate `x` or `y` of a heatmap whose `z` has `n` cells along that axis.

    Returns the coordinates unchanged as float32: either `n` cell centres or
    `n + 1` cell edges, each sorted ascending or descending. Core turns them
    into canonical edges; these checks only exist so the error appears at the
    call site rather than in the browser.
    """
    array = _as_array(values, name)
    if array.ndim != 1:
        raise ValueError(f"`{name}` must be one-dimensional, got shape {array.shape}.")
    if array.size not in (n, n + 1):
        raise ValueError(
            f"`{name}` has {array.size} values, but `z` has {n} cells along {name}: "
            f"pass {n} values (cell centres) or {n + 1} values (cell edges)."
        )
    with np.errstate(over="ignore"):
        coords = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"`{name}` must be finite; it contains NaN or infinity.")
    if coords.size == 1:
        raise ValueError(
            f"`{name}` has one centre, which gives no cell width to infer; "
            "pass the 2 cell edges instead."
        )
    steps = np.diff(coords.astype(np.float64))
    if not (np.all(steps >= 0) or np.all(steps <= 0)):
        raise ValueError(
            f"`{name}` must be sorted, either ascending or descending; "
            "it goes up and down, which would draw overlapping cells."
        )
    if coords[0] == coords[-1]:
        raise ValueError(f"`{name}` has no extent: every value is {coords[0]}.")
    if coords.size == n:
        # Centres: the outer edges are extrapolated half a spacing, which can
        # leave the float32 range even though every centre is inside it.
        c = coords.astype(np.float64)
        outer = (c[0] - (c[1] - c[0]) / 2, c[-1] + (c[-1] - c[-2]) / 2)
        with np.errstate(over="ignore"):
            outer32 = np.asarray(outer, dtype=np.float32)
        if not np.all(np.isfinite(outer32)):
            raise ValueError(
                f"`{name}` is too large: the cell edges inferred from these centres "
                "overflow float32. Pass cell edges instead, or smaller values."
            )
    return coords


def _boundaries(c: np.ndarray, axis: int) -> np.ndarray:
    """`n + 1` boundaries along `axis` of `n` centres, as `Corners` does in core."""
    c = np.moveaxis(c, axis, 0)
    inner = (c[:-1] + c[1:]) / 2
    out = np.concatenate([(c[0] - (c[1] - c[0]) / 2)[None], inner, (c[-1] + (c[-1] - c[-2]) / 2)[None]])
    return np.moveaxis(out, 0, axis)


def to_heatmap_coords(x, y, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, tuple[int, int] | None]:
    """Validate the coordinates of a heatmap whose `z` has shape `(ny, nx)`.

    Both 1-D is a rectilinear grid (see `to_grid_coords`); both 2-D is a
    curvilinear one. Returns float32 arrays, flat for 2-D, and the 2-D shape
    or `None`. As elsewhere, the checks mirror core's so errors surface at the
    call site.
    """
    xa, ya = _as_array(x, "x"), _as_array(y, "y")
    if xa.ndim != ya.ndim or xa.ndim not in (1, 2):
        raise ValueError(
            f"`x` and `y` must both be 1-D (a rectilinear grid) or both 2-D (a curvilinear "
            f"grid), got shapes {xa.shape} and {ya.shape}."
        )
    if xa.ndim == 1:
        return to_grid_coords(xa, nx, "x"), to_grid_coords(ya, ny, "y"), None
    if xa.shape != ya.shape:
        raise ValueError(f"`x` and `y` must have the same shape, got {xa.shape} and {ya.shape}.")
    if xa.shape not in ((ny, nx), (ny + 1, nx + 1)):
        raise ValueError(
            f"`x` and `y` have shape {xa.shape}, but `z` has shape ({ny}, {nx}): pass shape "
            f"({ny}, {nx}) (cell centres) or ({ny + 1}, {nx + 1}) (cell corners)."
        )
    with np.errstate(over="ignore"):
        xs = np.ascontiguousarray(xa, dtype=np.float32)
        ys = np.ascontiguousarray(ya, dtype=np.float32)
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError(
            "`x` and `y` must be finite; they contain NaN or infinity. "
            "To leave cells out, set their `z` to NaN."
        )
    if xs.shape == (ny, nx):
        if nx < 2 or ny < 2:
            raise ValueError(
                f"`x` and `y` are cell centres of a ({ny}, {nx}) grid, which has no spacing to "
                f"infer along an axis with a single cell; pass the ({ny + 1}, {nx + 1}) cell "
                "corners instead."
            )
        for a in (xs, ys):
            c = a.astype(np.float64)
            with np.errstate(over="ignore"):
                corners = _boundaries(_boundaries(c, 1), 0).astype(np.float32)
            if not np.all(np.isfinite(corners)):
                raise ValueError(
                    "`x` and `y` are too large: the cell corners inferred from them overflow "
                    "float32. Pass cell corners instead, or smaller values."
                )
    return xs.reshape(-1), ys.reshape(-1), xs.shape


def check_choice(value: str, choices: tuple[str, ...], name: str) -> str:
    if value not in choices:
        raise ValueError(f"unknown {name} {value!r}; available: {', '.join(choices)}.")
    return value


def check_cmap(name, label: str = "colormap") -> str:
    """`name` if it is a known colormap: any of matplotlib's, plus its `_r` reversal."""
    if name not in COLORMAPS:
        base = [c for c in COLORMAPS if not c.endswith("_r")]
        near = [c for c in COLORMAPS if isinstance(name, str) and c.lower() == name.lower()]
        hint = f" Did you mean {near[0]!r}?" if near else ""
        raise ValueError(
            f"unknown {label} {name!r}.{hint} Available: {', '.join(base)}; "
            "append `_r` to any of them to reverse it."
        )
    return name


def check_clim(vmin, vmax) -> tuple[float | None, float | None]:
    with np.errstate(over="ignore"):
        vmin = None if vmin is None else float(np.float32(vmin))
        vmax = None if vmax is None else float(np.float32(vmax))
    for name, v in (("vmin", vmin), ("vmax", vmax)):
        if v is not None and not np.isfinite(v):
            raise ValueError(f"`{name}` must be a finite number (within float32 range), got {v}.")
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError(f"`vmin` ({vmin}) must be less than `vmax` ({vmax}).")
    return vmin, vmax


def to_sizes(size, n: int) -> np.ndarray:
    """Broadcast a scalar or per-point size into a float32 array of length `n`."""
    if np.isscalar(size):
        return np.full(n, float(size), dtype=np.float32)
    sizes = to_float32(size, "size")
    if sizes.size != n:
        raise ValueError(f"`size` has {sizes.size} elements but `x` has {n}.")
    return sizes


def to_xy(value) -> tuple[np.ndarray, np.ndarray]:
    """Split a combined x/y value into two contiguous float32 arrays.

    Which of the two accepted forms is meant is decided by the container,
    not by the shape, so the answer never changes with the number of points:

    - a `tuple` or `list` of exactly two items is a pair, `(x, y)`;
    - anything else must be an `(n, 2)` array of points -- the packed form
      numpy code tends to produce, e.g. `np.random.random((1000, 2))`.

    So a `(2, 2)` ndarray is two points, never a pair; pass the pair as a
    tuple, `(x, y)`, if that is what is meant.
    """
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return to_float32(value[0], "x"), to_float32(value[1], "y")

    array = _as_array(value, "xy")
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(
            f"`xy` must be an (n, 2) array of points or a pair `(x, y)`, got shape "
            f"{array.shape}."
        )
    points = np.ascontiguousarray(array, dtype=np.float32)
    return to_float32(points[:, 0], "x"), to_float32(points[:, 1], "y")


def from_bytes(data: bytes) -> np.ndarray:
    """Read a float32 buffer back out of a trait, as a read-only array.

    Read-only so that `artist.y[0] = 3` fails loudly rather than mutating a
    copy that is never drawn: the buffer the renderer sees is only replaced
    by assigning the property outright (`AGENTS.md`'s "return immutable
    values" rule, applied to arrays).
    """
    array = np.frombuffer(data, dtype=np.float32)
    array.flags.writeable = False
    return array


def _parse_hex(value: str) -> tuple[float, float, float, float]:
    """A colour string: `#rrggbb`, `#rrggbbaa` or an HTML colour name."""
    if not value.startswith("#"):
        named = CSS_COLORS.get(value.strip().lower())
        if named is None:
            raise ValueError(
                f"unknown colour {value!r}: use #rrggbb, #rrggbbaa or an HTML colour name "
                "such as 'magenta' or 'rebeccapurple'."
            )
        value = named
    text = value[1:]
    try:
        if len(text) not in (6, 8):
            raise ValueError
        channels = [int(text[i : i + 2], 16) / 255.0 for i in range(0, len(text), 2)]
    except ValueError:
        raise ValueError(f"`color` must be #rrggbb or #rrggbbaa, got {value!r}.") from None
    if len(channels) == 3:
        channels.append(1.0)
    return tuple(channels)


def to_colors(color, n: int) -> np.ndarray:
    """Return a flat float32 RGBA array of length `4 * n`."""
    if color is None:
        color = "#1f77b4"  # matplotlib's C0, opaque
    if isinstance(color, str):
        color = _parse_hex(color)

    array = _as_array(color, "color").astype(np.float32, copy=False)

    if array.ndim == 1 and array.size in (3, 4):
        rgba = np.ones(4, dtype=np.float32)
        rgba[: array.size] = array
        return np.tile(rgba, n)

    if array.ndim == 2 and array.shape[0] == n and array.shape[1] in (3, 4):
        rgba = np.ones((n, 4), dtype=np.float32)
        rgba[:, : array.shape[1]] = array
        return np.ascontiguousarray(rgba.reshape(-1))

    raise ValueError(
        f"`color` must be a single RGB(A) value or an ({n}, 3)/({n}, 4) array, "
        f"got shape {array.shape}."
    )


def to_point_colors(color, n: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Split a scatter `color` into `(rgba, None)` or `(None, values)`.

    Which is meant is decided by the container, never by `n`, so the answer
    does not change with the number of points:

    - a 1-D numpy array is one scalar per point, to be mapped through a
      colormap, and must have length `n`;
    - a tuple or list of 3 or 4 numbers is a single RGB(A) colour;
    - a longer flat list is per-point values, as an array would be;
    - everything else (a string, an `(n, 3|4)` array) is a colour.
    """
    values = False
    if color is not None and not isinstance(color, str):
        array = _as_array(color, "color")
        numeric = array.ndim == 1 and array.dtype.kind in "fiub"
        if isinstance(color, (tuple, list)):
            values = numeric and array.size not in (3, 4)
        else:
            values = numeric
    if not values:
        return to_colors(color, n), None
    data = to_float32(color, "color")
    if data.size != n:
        raise ValueError(
            f"`color` has {data.size} elements but `x` has {n}. Pass one value per point "
            "to colour by value, or a tuple such as (1, 0, 0) for a single colour."
        )
    return None, data


COLORBAR_SIDES = ("right", "left", "top", "bottom")


def to_size(value, name: str) -> tuple[float, bool]:
    """Parse a length into `(amount, is_fraction)`.

    A number is pixels; `"14px"` is the same; `"3%"` is a fraction of the plot
    area (returned as 0.03).
    """
    text = value.strip() if isinstance(value, str) else None
    is_fraction = text is not None and text.endswith("%")
    if text is not None:
        text = text[:-1] if is_fraction else text.removesuffix("px")
    try:
        amount = float(value if text is None else text)
    except (TypeError, ValueError):
        raise ValueError(
            f"`{name}` must be a number of pixels such as 14, or a percentage such as "
            f'"3%", got {value!r}.'
        ) from None
    if is_fraction:
        amount /= 100.0
    if not (np.isfinite(amount) and amount > 0):
        raise ValueError(f"`{name}` must be positive and finite, got {value!r}.")
    return amount, is_fraction


def format_size(amount: float, is_fraction: bool) -> float | str:
    """The inverse of `to_size`, for reading a size back."""
    return f"{amount * 100:g}%" if is_fraction else amount


def to_colorbar_side(loc, orientation) -> str:
    """The side a colorbar sits on, given `loc` and an optional `orientation`."""
    if loc not in COLORBAR_SIDES:
        raise ValueError(
            f"unsupported colorbar loc {loc!r}; colorbars can sit outside the axes at "
            f"{', '.join(repr(s) for s in COLORBAR_SIDES)}. Positions inside the axes "
            "are not supported yet."
        )
    if orientation is not None:
        if orientation not in ("vertical", "horizontal"):
            raise ValueError(
                f"unknown orientation {orientation!r}; use 'vertical' or 'horizontal'."
            )
        wanted = "vertical" if loc in ("right", "left") else "horizontal"
        if orientation != wanted:
            other = ("right" if wanted == "horizontal" else "bottom")
            raise ValueError(
                f"loc={loc!r} places a {wanted} colorbar, so orientation={orientation!r} "
                f"does not apply; use loc={other!r} for a {orientation} one."
            )
    return loc
