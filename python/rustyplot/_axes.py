"""One subplot within a Figure."""

from __future__ import annotations

from ._artist import (
    NO_STROKE_FOR_MASKED_STYLE,
    ColorbarArtist,
    ColorMapped,
    HeatmapArtist,
    ImageArtist,
    LineArtist,
    StepArtist,
    ScatterArtist,
    point_colour_buffers,
    scatter_mapping,
    scatter_masked,
    to_picker,
)
from ._data import (
    ORIGINS,
    step_expand,
    check_choice,
    check_clim,
    check_cmap,
    to_colors,
    to_errorbars,
    to_errors,
    to_extent,
    to_colorbar_side,
    to_float32,
    to_heatmap_coords,
    to_image,
    to_masked_fields,
    to_masked_line,
    to_point_colors,
    to_size,
    to_sizes,
    underlying,
)

_LINE_STYLES = ("solid", "dashed")
_MARKER_STYLES = ("o",)


# matplotlib's default colour cycle (tab10), "C0" to "C9".
COLOR_CYCLE = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
)  # fmt: skip


def _parse_line(line: dict | bool | None) -> tuple[float, str, object]:
    """Returns `(width, style, color)`.

    `True` is a solid line of the default width; `None` or `False` is no line,
    and gives `style == ""`. `color` is `line["color"]` if present, else `None`
    (meaning: fall back to `plot()`'s top-level `color` argument).
    """
    if line is None or line is False:
        return 0.0, "", None
    if line is True:
        line = {}
    style = line.get("style", "solid")
    if style not in _LINE_STYLES:
        raise ValueError(
            f"unsupported line style {style!r}; supported styles are: "
            f"{', '.join(repr(s) for s in _LINE_STYLES)}."
        )
    width = float(line.get("width", 2.0))
    return width, style, line.get("color")


def _parse_marker(marker: dict | None) -> tuple[str, float]:
    """Returns `(style, size)`, where `style` is `""` if `marker` is `None`."""
    if marker is None:
        return "", 0.0
    style = marker.get("style", "o")
    if style not in _MARKER_STYLES:
        raise ValueError(
            f"unsupported marker style {style!r}; supported styles are: "
            f"{', '.join(repr(s) for s in _MARKER_STYLES)}."
        )
    size = float(marker.get("size", 6.0))
    return style, size


class Axes:
    """One subplot within a [`Figure`][rustyplot.Figure].

    Created by [`subplots`][rustyplot.subplots]; there is no public constructor.
    Every property write replaces one entry in one of the figure's list
    traits (matplotlib's "one assignment, one scene delta", `AGENTS.md`);
    wrap several in ``with fig.hold():`` to batch them into a single sync.
    """

    def __init__(self, figure, index: int) -> None:
        self._figure = figure
        self._index = index
        # Lines and scatters drawn with a cycled colour; an explicit colour doesn't count.
        self._cycled = 0

    def _next_color(self) -> str:
        """The next colour of the cycle, shared by lines and scatters as in
        matplotlib. Callers advance `_cycled` once their arguments validate."""
        return COLOR_CYCLE[self._cycled % len(COLOR_CYCLE)]

    def scatter(
        self,
        x,
        y,
        size: float = 6.0,
        color=None,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        masked: dict | None = None,
        picker=None,
        draggable: bool = False,
    ) -> ScatterArtist:
        """Draw points at `x`, `y` with the given pixel `size` and `color`.

        Without `color`, the next of matplotlib's `C0`, `C1`, ... cycle is
        used, shared with [`plot`][rustyplot.Axes.plot] within one axes.

        `color` is a single colour (`"#ff0000"`, an RGB(A) tuple), an
        `(n, 3|4)` array of colours, or a 1-D array of `n` numbers. Numbers
        are mapped through `cmap` between `vmin` and `vmax` (default: the
        range of the values), and an `ax.colorbar` can show the scale. To
        colour just 3 or 4 points by value, pass a numpy array: a tuple of
        3 or 4 numbers is read as one RGB(A) colour.

        `picker` makes the points hittable by mouse events (see
        [`Figure.connect`][rustyplot.Figure.connect]): `True`, or a pixel tolerance.
        `draggable=True` lets the left button drag a point (see
        [`ScatterArtist.draggable`][rustyplot.ScatterArtist.draggable]); it makes
        the points hittable too.

        Each call *adds* a new scatter artist to this axes, as in matplotlib.

        Returns a handle whose data stays mutable:

        >>> pts = ax.scatter(x, y)
        >>> pts.y = new_y
        >>> hot = ax.scatter(x, y, color=temperature, cmap="magma")
        >>> cb = ax.colorbar(hot, label="T [K]")

        Masked numpy arrays hide their masked points: a masked `x` or `y`
        always, a masked `color` unless `masked` says how to draw them,
        `{"color": "#808080"}` or `{"cmap": "gray"}` (the data under the
        mask, through another colormap, with the same limits).
        """
        xs = to_float32(x, "x")
        ys = to_float32(y, "y")
        if xs.size != ys.size:
            raise ValueError(f"`x` has {xs.size} elements but `y` has {ys.size}.")
        sizes = to_sizes(size, xs.size)
        chosen = self._next_color() if color is None else color
        colors, values = to_point_colors(chosen, xs.size)
        props = scatter_mapping({}, {"cmap": cmap, "vmin": vmin, "vmax": vmax}, values is not None)
        props["masked"] = scatter_masked({}, masked, values is not None)
        props["picker"] = to_picker(picker)
        props["draggable"] = bool(draggable)
        under = underlying(chosen)
        artist_id = self._figure._add_artist(
            self._index,
            "scatter",
            props,
            {
                "x": xs.tobytes(),
                "y": ys.tobytes(),
                "size": sizes.tobytes(),
                **point_colour_buffers(colors, values),
                **({} if under is None else {"masked": under.tobytes()}),
            },
        )
        if color is None:
            self._cycled += 1
        handle = ScatterArtist(self._figure, artist_id, size, chosen)
        handle._pin(props["picker"] is not None or props["draggable"])
        if draggable:
            self._figure._sync_events()
        return handle

    def image(
        self,
        z,
        extent=None,
        origin: str = "lower",
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        masked: dict | None = None,
    ) -> ImageArtist:
        """Draw a 2-D array as an image of equally sized pixels.

        `z` has shape `(ny, nx)`; each value becomes one pixel, coloured by
        mapping `vmin..vmax` (default: the data's range) through `cmap`.

        `extent` is `(left, right, bottom, top)` in data coordinates. The
        default puts pixel centres on integers, `(-0.5, nx - 0.5, -0.5,
        ny - 0.5)`. `origin` says where row 0 goes: `"lower"` (the default)
        puts it at the bottom with y increasing upward, `"upper"` at the top,
        as a photograph is stored. Neither inverts the y axis.

        `cmap` is any matplotlib colormap name, e.g. `"Greys"` or `"RdBu"`;
        append `_r` to reverse it (`"viridis_r"`).

        Returns a handle whose data and style stay mutable:

        >>> img = ax.image(z)
        >>> img.cmap = "magma"

        Pixels that are NaN or masked (a numpy masked array) are left empty.
        `masked={"color": "#808080"}` paints masked pixels that colour, and
        `masked={"cmap": "gray"}` shows the data under the mask through
        another colormap with the same limits.
        """
        data = to_image(z)
        under = underlying(z)
        mask_props = to_masked_fields(masked)
        ny, nx = data.shape
        resolved_extent = to_extent(extent, nx, ny)
        check_choice(origin, ORIGINS, "origin")
        check_cmap(cmap, "cmap")
        vmin, vmax = check_clim(vmin, vmax)
        artist_id = self._figure._add_artist(
            self._index,
            "image",
            {
                "nx": nx,
                "ny": ny,
                "extent": list(resolved_extent),
                "origin": origin,
                "cmap": cmap,
                "vmin": vmin,
                "vmax": vmax,
                "masked": mask_props,
            },
            {"z": data.tobytes(), **({} if under is None else {"masked": under.tobytes()})},
        )
        return ImageArtist(self._figure, artist_id, None if extent is None else resolved_extent)

    def colorbar(
        self,
        artist: ScalarFieldArtist,
        loc: str = "right",
        orientation: str | None = None,
        width=14,
        length="100%",
        pad: float = 8,
        label: str = "",
    ) -> ColorbarArtist:
        """Show the colour scale of an image or heatmap beside this axes.

        The bar takes its space from this axes, outside its tick labels, and
        follows `artist`: changing its `cmap`, `vmin`, `vmax` or data changes
        the bar.

        - `loc`: `"right"` (default), `"left"`, `"top"` or `"bottom"`.
        - `orientation`: follows `loc`; pass it only to say what you expect.
        - `width`: thickness. Pixels, or a percentage of the plot area such as `"3%"`.
        - `length`: size along the bar, in the same units, centred on the plot area.
        - `pad`: gap in pixels between the axes' own decorations and the bar.

        >>> img = ax.image(z)
        >>> cb = ax.colorbar(img, label="temperature [K]")
        >>> cb = ax.colorbar(img, loc="bottom", width="4%", length="60%")
        """
        if not isinstance(artist, ColorMapped):
            raise TypeError(
                "`colorbar` needs an artist coloured through a colormap: the result of "
                "`ax.image`, `ax.heatmap`, or `ax.scatter` with a numeric `color`; "
                f"got {type(artist).__name__}."
            )
        if artist._figure is not self._figure:
            raise ValueError("that artist belongs to a different figure; a colorbar must sit in the figure of its artist.")
        spec = artist._spec()
        if spec["axes"] != self._index:
            raise ValueError(
                "that artist belongs to a different axes; call `colorbar` on the axes it is drawn in."
            )
        if spec["kind"] == "scatter" and "values" not in spec["buffers"]:
            raise ValueError(
                "this scatter is coloured directly, so there is no scale to show; "
                "pass one number per point as `color=` to colour by value."
            )
        side = to_colorbar_side(loc, orientation)
        width_px, width_fraction = to_size(width, "width")
        length_px, length_fraction = to_size(length, "length")
        pad = float(pad)
        if not (pad >= 0 and pad < float("inf")):
            raise ValueError(f"`pad` must be zero or more pixels, got {pad}.")
        artist_id = self._figure._add_artist(
            self._index,
            "colorbar",
            {
                "source": spec["id"],
                "side": side,
                "width": width_px,
                "width_fraction": width_fraction,
                "length": length_px,
                "length_fraction": length_fraction,
                "pad": pad,
                "label": str(label),
            },
            {},
            reframe=False,
        )
        return ColorbarArtist(self._figure, artist_id)

    def heatmap(
        self,
        x,
        y,
        z,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        masked: dict | None = None,
    ) -> HeatmapArtist:
        """Draw a 2-D array on a grid whose cells may differ in size or shape.

        `z` has shape `(ny, nx)`. With 1-D `x` and `y` the grid is
        rectilinear: each gives the grid along its axis, either as cell
        centres (`nx` and `ny` values) or as cell edges (`nx + 1` and
        `ny + 1`), sorted ascending or descending, with free spacing. With 2-D
        `x` and `y` of one shape the grid is curvilinear, like polar or
        instrument geometry: every cell corner has its own position, given as
        `(ny + 1, nx + 1)` corners or `(ny, nx)` centres. Cells are drawn as
        quadrilaterals between their corners, so they should be convex. For
        equally sized pixels, use [`image`][rustyplot.Axes.image] instead.

        Centres put cell borders halfway between neighbours, and extend the
        outer cells by half a spacing. A single column or row needs edges (or
        corners). Duplicate 1-D coordinates make a zero-width cell, which is
        not drawn. To leave a cell out of a curvilinear grid, set its `z` to
        NaN.

        Colouring, NaN and masked data (`masked=`) are as for `image`.

        >>> hm = ax.heatmap(np.logspace(0, 3, 51), np.arange(11), z)
        >>> hm.cmap = "magma"
        >>> r, theta = np.meshgrid(np.linspace(1, 2, 21), np.linspace(0, np.pi, 41))
        >>> ax.heatmap(r * np.cos(theta), r * np.sin(theta), z)  # (40, 20) cells
        """
        data = to_image(z)
        under = underlying(z)
        mask_props = to_masked_fields(masked)
        ny, nx = data.shape
        xs, ys, coord_shape = to_heatmap_coords(x, y, nx, ny)
        check_cmap(cmap, "cmap")
        vmin, vmax = check_clim(vmin, vmax)
        artist_id = self._figure._add_artist(
            self._index,
            "heatmap",
            {
                "nx": nx,
                "ny": ny,
                "coord_shape": None if coord_shape is None else list(coord_shape),
                "cmap": cmap,
                "vmin": vmin,
                "vmax": vmax,
                "masked": mask_props,
            },
            {
                "z": data.tobytes(),
                "x": xs.tobytes(),
                "y": ys.tobytes(),
                **({} if under is None else {"masked": under.tobytes()}),
            },
        )
        return HeatmapArtist(self._figure, artist_id)

    def plot(
        self,
        x,
        y,
        line: dict | bool | None = True,
        marker: dict | None = None,
        color=None,
        masked: dict | None = None,
        xerr=None,
        yerr=None,
        errorbars: dict | None = None,
        picker=None,
    ) -> LineArtist:
        """Draw a polyline through `x`, `y`.

        Each call adds a new line artist to this axes -- draw several lines
        with several calls.

        `line` controls the stroke: `{"style": "solid"|"dashed", "width": 2,
        "color": ...}`. The default is a solid line of width 2; pass
        `line=None` for markers only. `marker` controls the per-point marker:
        `{"style": "o", "size": 6}` and is off by default. `line["color"]`
        takes priority over the top-level `color` argument if both are given.

        Without either, the colour is the next of matplotlib's `C0`, `C1`, ...
        cycle, counted per axes, so successive lines differ. An explicit
        colour doesn't use up a step.

        Returns a handle whose data stays mutable:

        >>> line = ax.plot(x, y)
        >>> line.y = new_y

        Masked entries of a numpy masked array leave a gap. `masked` instead
        draws the line through the data under the mask, restyled: `{"style":
        "dashed", "width": 1, "color": "#808080", "marker": "o"}`, any of
        which may be left out (it then follows the line). Each point owns the
        half of every adjacent segment nearest to it, so a masked point turns
        the halves either side of it dashed. Markers on masked points are
        only drawn if `color` or `marker` is given. `None` or `{}` leave the
        gap.

        `xerr` and `yerr` draw error bars: a number for the same error
        everywhere, an array for one per point, or a tuple `(lower, upper)`
        for asymmetric bars. They are part of the line, so they update with
        it, and the axes autoscale to include them:

        >>> line = ax.plot(x, y, yerr=sigma, errorbars={"cap": 4})
        >>> line.yerr = new_sigma

        `errorbars` styles them (`cap=0` for none): `{"width": 1, "cap": 6, "color": ...}`, with
        `cap` the length of the end caps in pixels and the colour following
        the line unless given. `line=None` with errors draws bars alone.

        `picker` makes the markers hittable by mouse events: `True`, or a
        pixel tolerance. See [`Figure.connect`][rustyplot.Figure.connect].
        """
        xs = to_float32(x, "x")
        ys = to_float32(y, "y")
        if xs.size != ys.size:
            raise ValueError(f"`x` has {xs.size} elements but `y` has {ys.size}.")
        under = (underlying(x), underlying(y))
        errors = {
            f"{axis}err_{side}": data
            for axis, value in (("x", xerr), ("y", yerr))
            if value is not None
            for side, data in zip(("lower", "upper"), to_errors(value, xs.size, f"{axis}err"))
        }
        artist_id = self._add_line("plot", xs, ys, under, line, marker, color, masked, errors, errorbars, picker)
        handle = LineArtist(self._figure, artist_id)
        handle._pin(picker is not None and picker is not False)
        return handle

    def step(
        self,
        x,
        y,
        where: str | None = None,
        line: dict | bool = True,
        color=None,
        masked: dict | None = None,
    ) -> StepArtist:
        """Draw `y` as a staircase over `x`.

        With as many `x` as `y`, `where` says how `y[i]` relates to `x[i]`,
        as in matplotlib: `"pre"` (the default) holds it back to the previous
        x, `"post"` on to the next, `"mid"` changes halfway between. With one
        more `x` than `y`, `x` holds bin edges, `y[i]` fills the bin between
        `x[i]` and `x[i + 1]`, and `where` must be left out.

        Styled like [`plot`][rustyplot.Axes.plot] (`line`, `color`, `masked`,
        and the colour cycle), without markers. The handle keeps your `x`
        and `y`, so assigning either redraws the staircase:

        >>> s = ax.step(edges, counts)
        >>> s.y = new_counts
        """
        xs = to_float32(x, "x")
        ys = to_float32(y, "y")
        under = (underlying(x), underlying(y))
        x2, y2, under_x, under_y = step_expand(xs, ys, *under, where)
        artist_id = self._add_line("step", x2, y2, (under_x, under_y), line, None, color, masked)
        return StepArtist(self._figure, artist_id, xs, ys, under, where)

    def _add_line(
        self, name: str, xs, ys, under, line, marker, color, masked, errors=None, errorbars=None, picker=None
    ) -> int:
        width, style, line_color = _parse_line(line)
        marker_style, marker_size = _parse_marker(marker)
        errors = errors or {}
        if not style and not marker_style and not errors:
            if name == "step":
                raise ValueError("`step()` draws only a line; drop `line=None`, or use `plot()` for markers.")
            raise ValueError(
                "`plot()` was given `line=None`, no `marker` and no error bars, so there is "
                "nothing to draw; drop `line=None` for a solid line, or pass "
                "`marker={'style': 'o'}` or `yerr=...`."
            )
        mask_props = to_masked_line(masked)
        picker_props = to_picker(picker)
        if (mask_props["style"] or mask_props["width"]) and not style:
            raise ValueError(NO_STROKE_FOR_MASKED_STYLE)
        chosen = line_color if line_color is not None else color
        if chosen is None:
            chosen = self._next_color()
        colors = to_colors(chosen, 1)
        # Counted only once the arguments have all validated.
        if line_color is None and color is None:
            self._cycled += 1

        artist_id = self._figure._add_artist(
            self._index,
            "line",
            {
                "width": width,
                "style": style,
                "marker": marker_style,
                "marker_size": marker_size,
                "masked": mask_props,
                "errorbars": to_errorbars(errorbars),
                "picker": picker_props,
            },
            {
                "x": xs.tobytes(),
                "y": ys.tobytes(),
                "color": colors.tobytes(),
                **{name: u.tobytes() for name, u in zip(("under_x", "under_y"), under) if u is not None},
                **{name: e.tobytes() for name, e in errors.items()},
            },
        )
        return artist_id

    def _replaced(self, values: list, new_value) -> list:
        """A copy of `values` with this axes' entry replaced.

        Traitlets only fires a change notification on reassignment, not on
        in-place mutation, so every write here builds a new list.
        """
        out = list(values)
        out[self._index] = new_value
        return out

    @property
    def title(self) -> str:
        return self._figure.titles[self._index]

    @title.setter
    def title(self, value: str) -> None:
        self._figure.titles = self._replaced(self._figure.titles, str(value))

    @property
    def xlabel(self) -> str:
        return self._figure.xlabels[self._index]

    @xlabel.setter
    def xlabel(self, value: str) -> None:
        self._figure.xlabels = self._replaced(self._figure.xlabels, str(value))

    @property
    def ylabel(self) -> str:
        return self._figure.ylabels[self._index]

    @ylabel.setter
    def ylabel(self, value: str) -> None:
        self._figure.ylabels = self._replaced(self._figure.ylabels, str(value))

    @property
    def xlim(self) -> tuple[float, float]:
        """Current x view range.

        Reflects whatever the user is currently looking at: the frontend
        syncs this back after every pan or zoom, not just the last value
        written here.
        """
        x_min, x_max, _, _ = self._figure.view[self._index]
        return (x_min, x_max)

    @xlim.setter
    def xlim(self, value: tuple[float, float]) -> None:
        x_min, x_max = value
        _, _, y_min, y_max = self._figure.view[self._index]
        self._set_view(x_min, x_max, y_min, y_max)

    @property
    def ylim(self) -> tuple[float, float]:
        """Current y view range; see [`xlim`][rustyplot.Axes.xlim]."""
        _, _, y_min, y_max = self._figure.view[self._index]
        return (y_min, y_max)

    @ylim.setter
    def ylim(self, value: tuple[float, float]) -> None:
        y_min, y_max = value
        x_min, x_max, _, _ = self._figure.view[self._index]
        self._set_view(x_min, x_max, y_min, y_max)

    def _set_view(self, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        fig = self._figure
        with fig.hold_sync():
            fig.view = self._replaced(fig.view, [x_min, x_max, y_min, y_max])
            fig._view_explicit = self._replaced(fig._view_explicit, True)
