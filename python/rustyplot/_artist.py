"""Handles returned by the plotting methods, kept mutable after creation.

An artist owns no drawing state of its own: it holds an id and forwards every
write to the figure's `_artists` trait (`AGENTS.md`'s "the Python objects hold
ids and forward mutations").

Data updates deliberately do *not* reframe the axes, unlike the `scatter()`
or `plot()` call that created the artist. Updating data is the animation
path -- a slider driving a redraw -- where autoscaling on every frame would
make the view jitter as the data moves; matplotlib draws the same
distinction between `plot()` and `set_data()`.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np

from ._data import (
    ORIGINS,
    check_choice,
    check_clim,
    check_cmap,
    from_bytes,
    to_colors,
    to_extent,
    to_float32,
    format_size,
    STEP_WHERE,
    step_expand,
    to_errorbars,
    to_errors,
    to_masked_fields,
    to_masked_line,
    underlying,
    to_heatmap_coords,
    to_point_colors,
    to_image,
    to_size,
    to_sizes,
    to_xy,
)


# Distinguishes "not passed" from an explicit `None` in `set()`.
_UNSET = object()


def point_colour_buffers(colors, values) -> dict:
    """The one buffer a scatter carries for its colouring, so an unused kind
    is not sent at all."""
    if values is not None:
        return {"values": values.tobytes()}
    return {"color": colors.tobytes()}


def scatter_mapping(props: dict, passed: dict, mapped: bool) -> dict:
    """The validated `cmap`/`vmin`/`vmax` props of a scatter.

    `passed` holds what the caller just supplied. Limits only mean something
    for points coloured by value, so passing one with plain colours is an
    error rather than being silently ignored; limits left over from an earlier
    colour-by-value are dropped.
    """
    merged = {**props, **passed}
    cmap = check_cmap(merged["cmap"])
    vmin, vmax = check_clim(merged["vmin"], merged["vmax"])
    if not mapped:
        if passed.get("vmin") is not None or passed.get("vmax") is not None:
            raise ValueError(
                "`vmin` and `vmax` apply only when `color` is an array with one value per "
                "point; with a plain colour there is nothing to map."
            )
        vmin = vmax = None
    return {"cmap": cmap, "vmin": vmin, "vmax": vmax}


NO_STROKE_FOR_MASKED_STYLE = (
    "`masked` restyles the stroke of a line, but this plot has no line (`line=None`). "
    "Keep the default solid line, or restyle the markers of masked points with "
    "`masked={\"color\": ...}` or `masked={\"marker\": \"o\"}`."
)


def under_of(x, y, xy) -> tuple:
    """The data under the masks of newly assigned coordinates, one entry each
    for `x` and `y`: an array, `None` (nothing masked), or `_UNSET` for a
    coordinate that was not assigned and so keeps what it had."""
    if xy is not None:
        if isinstance(xy, np.ma.MaskedArray) and xy.ndim == 2 and xy.shape[1] == 2:
            pair = (xy[:, 0], xy[:, 1])
        elif isinstance(xy, (tuple, list)) and len(xy) == 2:
            pair = xy
        else:
            pair = (None, None)
        return underlying(pair[0]), underlying(pair[1])
    return (underlying(x) if x is not None else _UNSET, underlying(y) if y is not None else _UNSET)


def masked_view(wire: dict) -> dict | None:
    """The user-facing form of a stored `masked` style."""
    if wire["cmap"]:
        return {"cmap": wire["cmap"]}
    if wire["color"]:
        return {"color": tuple(wire["color"])}
    return None


def scatter_masked(old: dict, passed, mapped: bool) -> dict:
    """The `masked` prop of a scatter. A mask style only restyles points
    coloured by value, so asking for one with plain colours is an error;
    a style left over from an earlier colour-by-value is dropped."""
    if passed is _UNSET:
        return old if mapped else to_masked_fields(None)
    wire = to_masked_fields(passed)
    if not mapped and (wire["color"] or wire["cmap"]):
        raise ValueError(
            "`masked` restyles points whose colour comes from values; with a plain colour "
            "there is nothing to restyle. Pass one number per point as `color=`."
        )
    return wire


def to_picker(value) -> dict | None:
    """Wire form of a `picker`: `None` (not pickable) or `{"radius": r | None}`."""
    if value is None or value is False:
        return None
    if value is True:
        return {"radius": None}
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return {"radius": float(value)}
    raise ValueError(
        f"`picker` must be None, True, or a tolerance in pixels (>= 0), got {value!r}."
    )


class Artist:
    """Base of every handle: an id into the figure's artist list."""

    def __init__(self, figure, artist_id: int) -> None:
        self._figure = figure
        self._id = artist_id
        figure._handles[artist_id] = self

    def _pin(self, pickable: bool) -> None:
        # A pickable artist must stay reachable for events to name it, even
        # if the caller never kept the handle (`ax.scatter(..., picker=True)`).
        if pickable:
            self._figure._pinned[self._id] = self
        else:
            self._figure._pinned.pop(self._id, None)

    def _spec(self) -> dict:
        return self._figure._artist_spec(self._id)

    def remove(self) -> None:
        """Take this artist off its axes. The handle cannot be used afterwards."""
        self._figure._remove_artist(self._id)


class PointsArtist(Artist):
    """Shared `x`/`y` data API of the point-based artists (scatter and line)."""

    _STYLE_KEYS: tuple[str, ...] = ()
    # Whether the data under the masks of `x` and `y` travels with the points.
    _TRACKS_UNDER = False

    def _write(self, xs: np.ndarray, ys: np.ndarray, **style) -> None:
        raise NotImplementedError

    @property
    def picker(self):
        """Whether mouse events report this artist among their `hits`.

        `None` (the default) is not pickable, `True` hits a point when the
        pointer is within its marker radius plus 3 px, and a number is that
        tolerance in pixels. Only points with a visible marker can be hit. For a
        scatter with several sizes, `True` uses the largest marker's radius.
        """
        p = self._spec()["props"].get("picker")
        if p is None:
            return None
        return True if p["radius"] is None else p["radius"]

    @picker.setter
    def picker(self, value) -> None:
        wire = to_picker(value)
        self._figure._update_artist(self._id, props={"picker": wire})
        self._pin(wire is not None or bool(self._spec()["props"].get("draggable")))

    def _read_xy(self) -> tuple[np.ndarray, np.ndarray]:
        buffers = self._spec()["buffers"]
        return from_bytes(buffers["x"]), from_bytes(buffers["y"])

    @property
    def x(self) -> np.ndarray:
        """This artist's x data, as a read-only float32 array."""
        return self._read_xy()[0]

    @x.setter
    def x(self, value) -> None:
        self.set(x=value)

    @property
    def y(self) -> np.ndarray:
        """This artist's y data, as a read-only float32 array."""
        return self._read_xy()[1]

    @y.setter
    def y(self, value) -> None:
        self.set(y=value)

    @property
    def xy(self) -> np.ndarray:
        """Both coordinates as one read-only `(n, 2)` array of points."""
        xs, ys = self._read_xy()
        # Backed by `bytes` rather than just flagged read-only: numpy will
        # let a caller flip `writeable` back on an array that owns its
        # memory, and the silent mutation that follows would never reach the
        # plot. An immutable buffer refuses outright.
        return np.frombuffer(np.column_stack((xs, ys)).tobytes(), dtype=np.float32).reshape(-1, 2)

    @xy.setter
    def xy(self, value) -> None:
        self.set(xy=value)

    def set(self, **kwargs) -> "PointsArtist":
        """Change several properties in one update, and so one redraw.

        Assigning `x` and `y` separately is two updates, each drawn on its
        own; in between, the two are inconsistent, and if the new data has a
        different length the first assignment fails outright. Passing both
        here (or using `xy`) applies them together:

        >>> line.set(x=new_x, y=new_y)
        >>> pts.set(xy=np.random.random((1000, 2)), size=4)
        """
        xy = kwargs.pop("xy", None)
        x = kwargs.pop("x", None)
        y = kwargs.pop("y", None)
        if xy is not None and (x is not None or y is not None):
            raise ValueError(
                "pass either `xy` or `x`/`y`, not both; `xy` already carries "
                "both coordinates."
            )

        unknown = set(kwargs) - set(self._STYLE_KEYS)
        if unknown:
            supported = ", ".join(("x", "y", "xy", *self._STYLE_KEYS))
            raise TypeError(
                f"unexpected keyword argument(s) {', '.join(sorted(unknown))} for a "
                f"{type(self).__name__.removesuffix('Artist').lower()} artist; "
                f"supported: {supported}."
            )

        if xy is not None:
            xs, ys = to_xy(xy)
        else:
            old_x, old_y = self._read_xy()
            xs = to_float32(x, "x") if x is not None else old_x
            ys = to_float32(y, "y") if y is not None else old_y

        if xs.size != ys.size:
            # Naming which of the two was just written makes the common
            # mistake -- resizing one coordinate alone -- self-explanatory.
            changed = "x" if x is not None else "y" if y is not None else "xy"
            raise ValueError(
                f"`x` has {xs.size} elements but `y` has {ys.size}. Assigning "
                f"`{changed}` alone cannot change the number of points; pass both "
                f"at once, with `.xy = ...` or `.set(x=..., y=...)`."
            )

        if self._TRACKS_UNDER:
            kwargs["under"] = under_of(x, y, xy)
        self._write(xs, ys, **kwargs)
        return self


class ColorMapped:
    """`cmap`, `vmin` and `vmax` of an artist whose colours come from values.

    Changing them is a cheap uniform write on the GPU; the values are only
    re-uploaded when they change. A colorbar can follow any such artist.
    """

    def _props(self) -> dict:
        return self._spec()["props"]

    @property
    def masked(self) -> dict | None:
        """How masked cells or points are drawn: `None` (hidden), `{"color":
        ...}` or `{"cmap": ...}`. Assign the same to change it."""
        return masked_view(self._props()["masked"])

    @masked.setter
    def masked(self, value) -> None:
        self.set(masked=value)

    def _mask_update(self, old: dict, masked, z, buffers: dict) -> tuple[dict, tuple]:
        """The `masked` prop and the buffer changes for an update that sets
        `masked` (unless unset) and, if `z` was passed, new data."""
        wire = old["masked"] if masked is _UNSET else to_masked_fields(masked)
        drop = ()
        if z is not _UNSET:
            under = underlying(z)
            if under is None:
                drop = ("masked",)
            else:
                buffers["masked"] = under.tobytes()
        return wire, drop

    @property
    def cmap(self) -> str:
        return self._props()["cmap"]

    @cmap.setter
    def cmap(self, value: str) -> None:
        self.set(cmap=value)

    @property
    def vmin(self) -> float | None:
        """Lower colour limit, or `None` when it follows the data."""
        return self._props()["vmin"]

    @vmin.setter
    def vmin(self, value) -> None:
        self.set(vmin=value)

    @property
    def vmax(self) -> float | None:
        """Upper colour limit, or `None` when it follows the data."""
        return self._props()["vmax"]

    @vmax.setter
    def vmax(self, value) -> None:
        self.set(vmax=value)


class ScatterArtist(ColorMapped, PointsArtist):
    """One set of scatter points, returned by [`Axes.scatter`][rustyplot.Axes.scatter]."""

    _STYLE_KEYS = ("size", "color", "cmap", "vmin", "vmax", "masked")

    def __init__(self, figure, artist_id: int, size, color) -> None:
        super().__init__(figure, artist_id)
        # `size`/`color` as the user last passed them, so a change of point
        # count can re-broadcast the same scalar style to the new length.
        self._size_arg = size
        self._color_arg = color

    @property
    def draggable(self) -> bool:
        """Whether the left button drags this artist's points.

        The point follows the pointer inside the plot, with no round trip to
        Python, and `xy` is updated where it is let go (or, if a ``"drag"``
        callback is connected, as it moves). A press that does not move stays
        a click. The events are ``"drag_start"``, ``"drag"`` and ``"drag_end"``
        (see [`Figure.connect`][rustyplot.Figure.connect]); each carries one hit, the
        dragged point at its new position. Dragging belongs to the left
        button, so it is off while a toolbar tool is on. A draggable artist
        is pickable too.
        """
        return bool(self._spec()["props"].get("draggable"))

    @draggable.setter
    def draggable(self, value: bool) -> None:
        self._figure._update_artist(self._id, props={"draggable": bool(value)})
        self._pin(bool(value) or self._spec()["props"].get("picker") is not None)
        self._figure._sync_events()

    def _write(self, xs: np.ndarray, ys: np.ndarray, size=None, color=None, masked=_UNSET, **mapping) -> None:
        n = xs.size
        buffers = self._spec()["buffers"]
        old_n = len(buffers["x"]) // 4
        new_size = self._size_arg if size is None else size
        new_color = self._color_arg if color is None else color
        under = underlying(new_color) if color is not None else None
        if color is None and n == old_n:
            under = from_bytes(buffers["masked"]) if "masked" in buffers else None
            # Colours unchanged: reuse what was sent, not the caller's array,
            # which they may since have modified in place.
            new_color = (
                from_bytes(buffers["values"])
                if "values" in buffers
                else from_bytes(buffers["color"]).reshape(-1, 4)
            )
        # Converted before anything is committed, so a rejected style leaves
        # the artist exactly as it was rather than poisoning later updates.
        sizes = self._broadcast(to_sizes, new_size, n, old_n, "size")
        colors, values = self._broadcast(to_point_colors, new_color, n, old_n, "color")
        props = scatter_mapping(self._props(), mapping, values is not None)
        props["masked"] = scatter_masked(self._props()["masked"], masked, values is not None)

        self._size_arg, self._color_arg = new_size, new_color
        self._figure._update_artist(
            self._id,
            props=props,
            drop_buffers=("color", "values", "masked"),
            buffers={
                "x": xs.tobytes(),
                "y": ys.tobytes(),
                "size": sizes.tobytes(),
                **point_colour_buffers(colors, values),
                **({} if under is None else {"masked": under.tobytes()}),
            },
        )

    def _broadcast(self, convert, value, n: int, old_n: int, name: str):
        """Re-derive a per-point `size`/`color` array for `n` points.

        A scalar re-broadcasts silently, which is what makes changing the
        point count work without restating style. A per-point array of the
        old length cannot, so say how to fix it -- but only when the length
        really is the problem, established by re-converting at the old
        length: any other complaint (an unsupported colour spelling, say)
        is the accurate one and is left alone.
        """
        try:
            return convert(value, n)
        except ValueError as err:
            if n != old_n:
                try:
                    convert(value, old_n)
                except ValueError:
                    raise err from None
                raise ValueError(
                    f"the new data has {n} points, but this artist's `{name}` is a "
                    f"per-point array of the old length ({old_n}). Pass a new one in "
                    f"the same update, e.g. `.set(xy=..., {name}=...)`, or use a "
                    f"single {name} for every point."
                ) from None
            raise

    @property
    def size(self) -> np.ndarray:
        """Per-point marker size in pixels, as a read-only float32 array."""
        return from_bytes(self._spec()["buffers"]["size"])

    @size.setter
    def size(self, value) -> None:
        self.set(size=value)

    @property
    def color(self) -> np.ndarray:
        """Per-point RGBA as a read-only `(n, 4)` float32 array, or, when the
        points are coloured by value, the `(n,)` values."""
        buffers = self._spec()["buffers"]
        if "values" in buffers:
            return from_bytes(buffers["values"])
        return from_bytes(buffers["color"]).reshape(-1, 4)

    @color.setter
    def color(self, value) -> None:
        self.set(color=value)


class LineArtist(PointsArtist):
    """One line, returned by [`Axes.plot`][rustyplot.Axes.plot]."""

    _STYLE_KEYS = ("masked", "xerr", "yerr", "errorbars")
    _TRACKS_UNDER = True

    def _write(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        masked=_UNSET,
        under=(_UNSET, _UNSET),
        xerr=_UNSET,
        yerr=_UNSET,
        errorbars=_UNSET,
    ) -> None:
        props = {}
        if masked is not _UNSET:
            props["masked"] = to_masked_line(masked)
            if (props["masked"]["style"] or props["masked"]["width"]) and not self._spec()["props"]["style"]:
                raise ValueError(NO_STROKE_FOR_MASKED_STYLE)
        if errorbars is not _UNSET:
            props["errorbars"] = to_errorbars(errorbars)
        buffers = {"x": xs.tobytes(), "y": ys.tobytes()}
        drop = []
        stored = self._spec()["buffers"]
        for axis, new in (("x", xerr), ("y", yerr)):
            names = (f"{axis}err_lower", f"{axis}err_upper")
            if new is None:
                drop.extend(names)
            elif new is not _UNSET:
                for name, side in zip(names, to_errors(new, xs.size, f"{axis}err")):
                    buffers[name] = side.tobytes()
            elif names[0] in stored and len(stored[names[0]]) != 4 * xs.size:
                raise ValueError(
                    f"`{axis}err` has {len(stored[names[0]]) // 4} elements but the line now has "
                    f"{xs.size} points; pass the new `{axis}err` in the same `set()` call."
                )
        for name, data in zip(("under_x", "under_y"), under):
            if data is None:
                drop.append(name)
            elif data is not _UNSET:
                buffers[name] = data.tobytes()
        self._figure._update_artist(self._id, props=props or None, buffers=buffers, drop_buffers=tuple(drop))

    def _errors(self, axis: str):
        buffers = self._spec()["buffers"]
        if f"{axis}err_lower" not in buffers:
            return None
        lower, upper = (from_bytes(buffers[f"{axis}err_{side}"]) for side in ("lower", "upper"))
        return lower if np.array_equal(lower, upper, equal_nan=True) else (lower, upper)

    @property
    def xerr(self):
        """Horizontal error bar sizes, or `None`: a read-only array when
        symmetric, a `(lower, upper)` tuple of arrays otherwise. Assign a
        number, an array, or a tuple to change them, `None` to remove them."""
        return self._errors("x")

    @xerr.setter
    def xerr(self, value) -> None:
        self.set(xerr=value)

    @property
    def yerr(self):
        """Vertical error bar sizes; see [`xerr`][rustyplot.LineArtist.xerr]."""
        return self._errors("y")

    @yerr.setter
    def yerr(self, value) -> None:
        self.set(yerr=value)

    @property
    def errorbars(self) -> dict:
        """Error bar style, read-only: `width`, `cap` (in pixels) and `color`,
        which is `None` while the bars follow the line. Assign a dict to
        change it."""
        wire = self._spec()["props"]["errorbars"]
        return MappingProxyType(
            {"width": wire["width"], "cap": wire["cap"], "color": tuple(wire["color"]) or None}
        )

    @errorbars.setter
    def errorbars(self, value) -> None:
        self.set(errorbars=value)

    @property
    def masked(self) -> dict | None:
        """How masked points are drawn, as a dict with `style`, `width`,
        `color` and `marker` (each `None` where it follows the line); `None`
        leaves them out. Assign a dict to show them, `None` or `{}` to hide."""
        wire = self._spec()["props"]["masked"]
        if not wire["active"]:
            return None
        return {
            "style": wire["style"] or None,
            "width": wire["width"],
            "color": tuple(wire["color"]) or None,
            "marker": wire["marker"] or None,
        }

    @masked.setter
    def masked(self, value) -> None:
        self.set(masked=value)


class StepArtist(LineArtist):
    """A step line, returned by [`Axes.step`][rustyplot.Axes.step].

    `x` and `y` are the data as given; the staircase drawn from them is
    rebuilt on every write, so assigning `s.y = new_y` just works.
    """

    _STYLE_KEYS = ("masked", "where")  # no error bars on staircases

    def __init__(self, figure, artist_id: int, xs, ys, under: tuple, where: str | None) -> None:
        super().__init__(figure, artist_id)
        # Copies: `to_float32` may hand back the caller's own array.
        self._xs, self._ys, self._where = xs.copy(), ys.copy(), where
        self._under = under

    def _read_xy(self) -> tuple[np.ndarray, np.ndarray]:
        frozen = [np.frombuffer(a.tobytes(), dtype=np.float32) for a in (self._xs, self._ys)]
        return frozen[0], frozen[1]

    @property
    def xy(self) -> np.ndarray:
        """Both coordinates as one read-only `(n, 2)` array; not available
        while `x` holds bin edges, which has one more value than `y`."""
        if self._xs.size != self._ys.size:
            raise ValueError(
                f"`x` has {self._xs.size} elements (bin edges) and `y` has {self._ys.size}, "
                "so they do not pair up into points; read `x` and `y` instead."
            )
        return super().xy

    @xy.setter
    def xy(self, value) -> None:
        self.set(xy=value)

    @property
    def where(self) -> str | None:
        """`"pre"`, `"post"` or `"mid"`; `None` while `x` holds bin edges."""
        return None if self._xs.size == self._ys.size + 1 else self._where or "pre"

    @where.setter
    def where(self, value) -> None:
        self.set(where=value)

    def set(self, **kwargs) -> "StepArtist":
        """Change several properties in one update, and so one redraw.

        >>> s.set(x=new_x, y=new_y, where="post")
        """
        xy = kwargs.pop("xy", None)
        x = kwargs.pop("x", None)
        y = kwargs.pop("y", None)
        where = kwargs.pop("where", _UNSET)
        if xy is not None and (x is not None or y is not None):
            raise ValueError("pass either `xy` or `x`/`y`, not both; `xy` already carries both coordinates.")
        unknown = set(kwargs) - {"masked"}
        if unknown:
            raise TypeError(
                f"unexpected keyword argument(s) {', '.join(sorted(unknown))} for a step artist; "
                "supported: x, y, xy, where, masked."
            )
        under = list(self._under)
        for i, new in enumerate(under_of(x, y, xy)):
            if new is not _UNSET:
                under[i] = new
        if xy is not None:
            x, y = to_xy(xy)
        xs = to_float32(x, "x") if x is not None else self._xs
        ys = to_float32(y, "y") if y is not None else self._ys
        new_where = self._where if where is _UNSET else where
        if new_where is not None:
            check_choice(new_where, STEP_WHERE, "`where`")
        # Assigning `where` is only meaningful with centres; edges get None.
        effective = None if xs.size == ys.size + 1 else new_where
        if xs.size == ys.size + 1 and where is not _UNSET and where is not None:
            effective = where  # let step_vertices explain why this is rejected
        x2, y2, under_x, under_y = step_expand(xs, ys, *under, effective)
        LineArtist._write(self, x2, y2, under=(under_x, under_y), **kwargs)
        self._xs, self._ys, self._where = xs.copy(), ys.copy(), new_where
        self._under = tuple(under)
        return self


class ScalarFieldArtist(ColorMapped, Artist):
    """Shared `z` of the grid artists (image and heatmap); colour mapping
    comes from [`ColorMapped`][rustyplot._artist.ColorMapped]."""

    @property
    def z(self) -> np.ndarray:
        """The values, as a read-only `(ny, nx)` float32 array."""
        p = self._props()
        return from_bytes(self._spec()["buffers"]["z"]).reshape(p["ny"], p["nx"])

    @z.setter
    def z(self, value) -> None:
        self.set(z=value)

    def set(self, **kwargs):
        raise NotImplementedError


class ImageArtist(ScalarFieldArtist):
    """A scalar image on a regular grid, returned by [`Axes.image`][rustyplot.Axes.image]."""

    def __init__(self, figure, artist_id: int, extent_arg) -> None:
        super().__init__(figure, artist_id)
        # As passed, so a `z` of a new shape without an explicit extent gets
        # the default extent for that shape.
        self._extent_arg = extent_arg

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """`(left, right, bottom, top)` in data coordinates."""
        return tuple(self._props()["extent"])

    @extent.setter
    def extent(self, value) -> None:
        self.set(extent=value)

    @property
    def origin(self) -> str:
        return self._props()["origin"]

    @origin.setter
    def origin(self, value: str) -> None:
        self.set(origin=value)

    def set(self, *, z=_UNSET, extent=_UNSET, origin=_UNSET, cmap=_UNSET, vmin=_UNSET, vmax=_UNSET, masked=_UNSET):
        """Change several properties in one update, and so one redraw.

        >>> img.set(z=new_frame, vmin=0, vmax=1)
        """
        unset = _UNSET
        old = self._props()
        buffers = {}
        if z is not unset:
            data = to_image(z)
            buffers["z"] = data.tobytes()
            ny, nx = data.shape
        else:
            ny, nx = old["ny"], old["nx"]
        # A new shape reuses the default extent unless one was given. Only
        # committed to `self` once everything below has validated.
        extent_arg = self._extent_arg if extent is unset else (
            None if extent is None else to_extent(extent, nx, ny)
        )
        new_extent = to_extent(extent_arg, nx, ny)
        new_origin = old["origin"] if origin is unset else check_choice(origin, ORIGINS, "origin")
        new_cmap = old["cmap"] if cmap is unset else check_cmap(cmap, "cmap")
        new_vmin, new_vmax = check_clim(
            old["vmin"] if vmin is unset else vmin,
            old["vmax"] if vmax is unset else vmax,
        )
        new_masked, drop = self._mask_update(old, masked, z, buffers)
        self._figure._update_artist(
            self._id,
            props={
                "nx": nx,
                "ny": ny,
                "extent": list(new_extent),
                "origin": new_origin,
                "cmap": new_cmap,
                "vmin": new_vmin,
                "vmax": new_vmax,
                "masked": new_masked,
            },
            buffers=buffers,
            drop_buffers=drop,
        )
        self._extent_arg = extent_arg
        return self


class HeatmapArtist(ScalarFieldArtist):
    """A scalar field on a non-uniform grid, returned by [`Axes.heatmap`][rustyplot.Axes.heatmap].

    `x` and `y` are kept as given: 1-D for a rectilinear grid, 2-D for a
    curvilinear one, as centres or edges/corners. Assigning the other kind
    switches the grid in place; the artist stays the same.
    """

    @property
    def path(self) -> str:
        """`"rectilinear"` or `"curvilinear"`: how the grid is looked up when drawing."""
        return "rectilinear" if self._props()["coord_shape"] is None else "curvilinear"

    def _coord(self, name: str) -> np.ndarray:
        values = from_bytes(self._spec()["buffers"][name])
        shape = self._props()["coord_shape"]
        return values if shape is None else values.reshape(shape)

    @property
    def x(self) -> np.ndarray:
        """The x coordinates as given (float32, read-only), 1-D or 2-D."""
        return self._coord("x")

    @x.setter
    def x(self, value) -> None:
        self.set(x=value)

    @property
    def y(self) -> np.ndarray:
        """The y coordinates as given (float32, read-only), 1-D or 2-D."""
        return self._coord("y")

    @y.setter
    def y(self, value) -> None:
        self.set(y=value)

    def set(
        self,
        *,
        z=_UNSET,
        x=_UNSET,
        y=_UNSET,
        cmap=_UNSET,
        vmin=_UNSET,
        vmax=_UNSET,
        masked=_UNSET,
    ):
        """Change several properties in one update, and so one redraw.

        A new `z` of a different shape needs matching `x` and `y` in the same
        call, since the old coordinates would no longer fit; so does switching
        between 1-D and 2-D coordinates:

        >>> hm.set(z=new_z, x=new_x, y=new_y)
        """
        unset = _UNSET
        old = self._props()
        if z is not unset:
            data = to_image(z)
            ny, nx = data.shape
        else:
            ny, nx = old["ny"], old["nx"]
        # The coordinates the heatmap will have, checked together against the
        # shape `z` will have.
        buffers = {}
        shape = old["coord_shape"]
        if x is not unset or y is not unset or (ny, nx) != (old["ny"], old["nx"]):
            xs, ys, shape = to_heatmap_coords(
                self._coord("x") if x is unset else x,
                self._coord("y") if y is unset else y,
                nx,
                ny,
            )
            buffers = {"x": xs.tobytes(), "y": ys.tobytes()}
        new_cmap = old["cmap"] if cmap is unset else check_cmap(cmap, "cmap")
        new_vmin, new_vmax = check_clim(
            old["vmin"] if vmin is unset else vmin,
            old["vmax"] if vmax is unset else vmax,
        )
        if z is not unset:
            buffers["z"] = data.tobytes()
        new_masked, drop = self._mask_update(old, masked, z, buffers)
        self._figure._update_artist(
            self._id,
            props={
                "nx": nx,
                "ny": ny,
                "coord_shape": None if shape is None else list(shape),
                "cmap": new_cmap,
                "vmin": new_vmin,
                "vmax": new_vmax,
                "masked": new_masked,
            },
            buffers=buffers,
            drop_buffers=drop,
        )
        return self


class ColorbarArtist(Artist):
    """A colorbar, returned by [`Axes.colorbar`][rustyplot.Axes.colorbar].

    It follows its source artist: changing the source's `cmap`, `vmin`, `vmax`
    or data changes the bar. It is a decoration of the axes, so `remove()`
    drops the bar and gives its space back to the plot.
    """

    def _props(self) -> dict:
        return self._spec()["props"]

    @property
    def loc(self) -> str:
        """The side of the axes the bar sits on."""
        return self._props()["side"]

    @property
    def orientation(self) -> str:
        return "vertical" if self.loc in ("right", "left") else "horizontal"

    @property
    def label(self) -> str:
        return self._props()["label"]

    @label.setter
    def label(self, value: str) -> None:
        self.set(label=value)

    @property
    def width(self) -> float | str:
        """Thickness: pixels, or a percentage string such as `"3%"`."""
        p = self._props()
        return format_size(p["width"], p["width_fraction"])

    @width.setter
    def width(self, value) -> None:
        self.set(width=value)

    @property
    def length(self) -> float | str:
        """Size along the bar: pixels, or a percentage string of the plot area."""
        p = self._props()
        return format_size(p["length"], p["length_fraction"])

    @length.setter
    def length(self, value) -> None:
        self.set(length=value)

    @property
    def pad(self) -> float:
        """Gap in pixels between the axes' own decorations and the bar."""
        return self._props()["pad"]

    @pad.setter
    def pad(self, value: float) -> None:
        self.set(pad=value)

    def set(self, *, label=_UNSET, width=_UNSET, length=_UNSET, pad=_UNSET):
        """Change several properties in one update, and so one redraw."""
        props = {}
        if label is not _UNSET:
            props["label"] = str(label)
        for name, value in (("width", width), ("length", length)):
            if value is not _UNSET:
                amount, fraction = to_size(value, name)
                props[name] = amount
                props[f"{name}_fraction"] = fraction
        if pad is not _UNSET:
            pad = float(pad)
            if not (np.isfinite(pad) and pad >= 0):
                raise ValueError(f"`pad` must be zero or more pixels, got {pad}.")
            props["pad"] = pad
        self._figure._update_artist(self._id, props=props)
        return self
