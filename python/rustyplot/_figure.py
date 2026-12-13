"""The notebook figure widget: a grid of axes rendered by the wasm module.

All mutable state (artists, labels, view) lives in traitlets traits, not
in ephemeral messages: a widget's traits are replayed in full the first time
it is displayed, so `ax.scatter(...)` followed later by `fig` (the common
pattern in a notebook cell) still shows the data. A custom `send()` message,
by contrast, only reaches a browser-side model that already exists -- one
sent before the widget has ever been displayed is silently dropped. Custom
messages are used here only for the one thing that cannot happen before
display anyway: click events.
"""

from __future__ import annotations

import pathlib
from typing import Callable

import anywidget
import traitlets

from ._axes import Axes
from ._toolbar import Toolbar, default_toolbar

_STATIC = pathlib.Path(__file__).parent / "static"
_WASM_JS = _STATIC / "rustyplot_wasm.js"
_WASM_BINARY = _STATIC / "rustyplot_wasm_bg.wasm"


def _load_wasm() -> tuple[str, bytes]:
    if not _WASM_JS.exists() or not _WASM_BINARY.exists():
        raise FileNotFoundError(
            "The rustyplot WebAssembly bundle is missing. Build it with "
            "`./build.sh` from the repository root."
        )
    return _WASM_JS.read_text(), _WASM_BINARY.read_bytes()


class Figure(anywidget.AnyWidget):
    """A GPU-rendered figure: a grid of [`Axes`][rustyplot.Axes].

    Pan with the left mouse button, zoom with the wheel. Both are handled inside
    the WebAssembly module, so they never round-trip to the kernel.
    """

    _esm = _STATIC / "widget.js"
    _css = _STATIC / "widget.css"

    _wasm_js = traitlets.Unicode("").tag(sync=True)
    _wasm_binary = traitlets.Bytes(b"").tag(sync=True)

    nrows = traitlets.Int(1).tag(sync=True)
    ncols = traitlets.Int(1).tag(sync=True)

    width = traitlets.Int(700).tag(sync=True)
    height = traitlets.Int(450).tag(sync=True)
    background = traitlets.List(
        trait=traitlets.Float(), default_value=[1.0, 1.0, 1.0, 1.0], minlen=4, maxlen=4
    ).tag(sync=True)

    # One entry per axes, in row-major grid order.
    titles = traitlets.List(trait=traitlets.Unicode()).tag(sync=True)
    xlabels = traitlets.List(trait=traitlets.Unicode()).tag(sync=True)
    ylabels = traitlets.List(trait=traitlets.Unicode()).tag(sync=True)
    #: Each axes' current view as ``[x_min, x_max, y_min, y_max]``. Kept in
    #: sync by the frontend as the user pans and zooms, so a read reflects
    #: what is currently on screen, not just the last value written here.
    view = traitlets.List(trait=traitlets.List(traitlets.Float())).tag(sync=True)
    # True for axes whose `xlim`/`ylim` was explicitly set, most recently,
    # after any artist was added: on it, the frontend applies `view` as
    # written instead of overwriting it with a fresh autoscale, and it does
    # not sync the (unused) autoscaled range back over the user's value.
    # Adding an artist clears this back to False, since new data reframes
    # the axes again unless the user re-sets limits afterward -- "last call
    # wins", the same rule matplotlib applies between plotting and `set_xlim`.
    _view_explicit = traitlets.List(trait=traitlets.Bool()).tag(sync=True)

    #: Every artist in the figure, in creation (draw) order. Each entry is
    #: ``{"id", "axes", "kind", "rev", "props", "buffers"}``: ``props`` is
    #: small JSON-safe styling, ``buffers`` maps names to raw bytes (arrays
    #: never travel as JSON). The frontend diffs this list against what it
    #: has already applied: an unseen ``id`` is an add (and reframes its
    #: axes), a changed ``rev`` is an in-place update (which does not), and a
    #: missing ``id`` is a removal. This is the single place artist state
    #: lives, so a widget displayed late is replayed in full from it.
    #:
    #: Known cost: traitlets sends a changed trait whole, so touching one
    #: artist re-sends every artist's buffers. Fine for a handful of
    #: artists; if animating one artist beside very large static ones
    #: matters, split buffers into per-artist traits behind `_put_artist`.
    _artists = traitlets.List(trait=traitlets.Dict()).tag(sync=True)

    #: State behind `fig.toolbar`; see `_toolbar.py`. `_toolbar` (layout and
    #: buttons) is written only by Python; `_toolbar_mode` is also written by
    #: the frontend as the tool buttons are clicked.
    _toolbar = traitlets.Dict().tag(sync=True)
    _toolbar_mode = traitlets.Unicode("").tag(sync=True)

    def __init__(self, nrows: int = 1, ncols: int = 1, **kwargs):
        if nrows < 1 or ncols < 1:
            raise ValueError(
                f"`nrows` and `ncols` must each be at least 1, got nrows={nrows}, "
                f"ncols={ncols}."
            )
        n = nrows * ncols
        super().__init__(
            nrows=nrows,
            ncols=ncols,
            titles=[""] * n,
            xlabels=[""] * n,
            ylabels=[""] * n,
            view=[[0.0, 1.0, 0.0, 1.0] for _ in range(n)],
            _view_explicit=[False] * n,
            _artists=[],
            _toolbar=default_toolbar(),
            **kwargs,
        )
        self._next_artist_id = 0
        self._next_rev = 0
        self._wasm_js, self._wasm_binary = _load_wasm()
        self._axes = tuple(Axes(self, i) for i in range(n))
        self._toolbar_api = Toolbar(self)
        self._click_callbacks: list[Callable[[dict], None]] = []
        self.on_msg(self._handle_frontend_msg)

    @property
    def toolbar(self) -> Toolbar:
        """The toolbar's buttons, position and active tool; see [`Toolbar`][rustyplot.Toolbar]."""
        return self._toolbar_api

    @property
    def axes(self):
        """All axes, in row-major order. A 1x1 figure returns a single `Axes`."""
        return self._axes[0] if len(self._axes) == 1 else self._axes

    def _new_rev(self) -> int:
        self._next_rev += 1
        return self._next_rev

    def _add_artist(self, axes: int, kind: str, props: dict, buffers: dict, reframe: bool = True) -> int:
        """Append a new artist and return its id.

        A new artist reframes its axes to fit the data (the frontend
        autoscales on every add), so any explicit xlim/ylim meant for the
        previous contents is cleared here -- "last call wins", the rule
        matplotlib applies between plotting and `set_xlim`. Decorations that
        draw no data (a colorbar) pass `reframe=False` and leave the view alone.
        """
        artist_id = self._next_artist_id
        self._next_artist_id += 1
        spec = {
            "id": artist_id,
            "axes": axes,
            "kind": kind,
            "rev": self._new_rev(),
            "props": props,
            "buffers": buffers,
        }
        with self.hold_sync():
            self._artists = [*self._artists, spec]
            if reframe:
                explicit = list(self._view_explicit)
                explicit[axes] = False
                self._view_explicit = explicit
        return artist_id

    def _artist_spec(self, artist_id: int) -> dict:
        for spec in self._artists:
            if spec["id"] == artist_id:
                return spec
        raise ValueError("this artist has been removed from its figure.")

    def _update_artist(
        self,
        artist_id: int,
        props: dict | None = None,
        buffers: dict | None = None,
        drop_buffers: tuple[str, ...] = (),
    ) -> None:
        """Change an existing artist in place; never reframes the view.

        Updating is the animation path -- a slider driving a redraw -- where
        autoscaling every frame would make the view jitter as data moves;
        matplotlib draws the same line between `plot()` and `set_data()`.
        """
        old = self._artist_spec(artist_id)
        spec = {
            **old,
            "rev": self._new_rev(),
            "props": {**old["props"], **(props or {})},
            "buffers": {
                **{k: v for k, v in old["buffers"].items() if k not in drop_buffers},
                **(buffers or {}),
            },
        }
        self._artists = [spec if s["id"] == artist_id else s for s in self._artists]

    def _remove_artist(self, artist_id: int) -> None:
        self._artist_spec(artist_id)
        self._artists = [s for s in self._artists if s["id"] != artist_id]

    def hold(self):
        """Batch every property write and artist change made inside the block
        into one sync, instead of one message per assignment.

        >>> with fig.hold():
        ...     ax.xlabel = "time"
        ...     ax.ylabel = "value"
        """
        return self.hold_sync()

    def on_click(self, callback: Callable[[dict], None]) -> Callable:
        """Register `callback`, called with a dict describing each click.

        The dict holds which axes was clicked (``axes``), the data coordinates
        under the cursor (``x``, ``y``), and, when a point was hit, its
        ``index`` and exact position.
        """
        self._click_callbacks.append(callback)
        return callback

    def _handle_frontend_msg(self, _widget, content, _buffers) -> None:
        if isinstance(content, dict) and content.get("type") == "toolbar":
            self._toolbar_api._clicked(content.get("id"))
            return
        if not isinstance(content, dict) or content.get("type") != "click":
            return
        event = {k: v for k, v in content.items() if k != "type"}
        for callback in self._click_callbacks:
            callback(event)


def subplots(nrows: int = 1, ncols: int = 1, **kwargs) -> tuple[Figure, "Axes | tuple[Axes, ...]"]:
    """Create a figure with an `nrows x ncols` grid of axes.

    Returns `(fig, ax)` where `ax` is a single [`Axes`][rustyplot.Axes] for a
    1x1 figure, or a tuple of axes (row-major) otherwise.
    """
    fig = Figure(nrows=nrows, ncols=ncols, **kwargs)
    return fig, fig.axes


def scatter(x, y, size: float = 6.0, color=None, **kwargs) -> Figure:
    """Create a single-axes figure showing a scatter plot of `x` against `y`."""
    fig, ax = subplots(**kwargs)
    ax.scatter(x, y, size=size, color=color)
    return fig


def plot(x, y, line: dict | bool | None = True, marker: dict | None = None, color=None, **kwargs) -> Figure:
    """Create a single-axes figure showing a line plot of `x` against `y`.

    See [`Axes.plot`][rustyplot.Axes.plot].
    """
    fig, ax = subplots(**kwargs)
    ax.plot(x, y, line=line, marker=marker, color=color)
    return fig
