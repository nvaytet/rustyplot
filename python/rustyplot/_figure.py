"""The notebook figure widget: a grid of axes rendered by the wasm module.

All mutable state (artists, labels, view) lives in traitlets traits, not
in ephemeral messages: a widget's traits are replayed in full the first time
it is displayed, so `ax.scatter(...)` followed later by `fig` (the common
pattern in a notebook cell) still shows the data. A custom `send()` message,
by contrast, only reaches a browser-side model that already exists -- one
sent before the widget has ever been displayed is silently dropped. Custom
messages are used here only for the things that cannot happen before
display anyway: mouse events and toolbar clicks.
"""

from __future__ import annotations

import itertools
import pathlib
import weakref
from typing import Callable

import anywidget
import numpy as np
import traitlets

from ._axes import Axes
from ._events import EVENT_NAMES, Event, event_from_message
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

    #: Names of the mouse events someone listens to, so the frontend sends
    #: nothing otherwise. Written only by Python.
    _events = traitlets.List(trait=traitlets.Unicode()).tag(sync=True)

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
        self._listeners: dict[int, tuple[str, Callable[[Event], None]]] = {}
        self._listener_ids = itertools.count(1)
        # Handles by artist id, so a hit reported by id maps back to the very
        # object the user holds. Weak, except for pickable artists (`_pinned`),
        # which must stay reachable even if the user dropped the handle.
        self._handles: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._pinned: dict = {}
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
        self._handles.pop(artist_id, None)
        self._pinned.pop(artist_id, None)
        self._sync_events()

    def _move_point(self, artist_id: int, index: int, x: float, y: float, rev: int | None = None) -> None:
        """Record a point the frontend has already moved.

        The spec is edited in place, with its `rev`, so nothing is sent back:
        the frontend already shows it, and an echo of a stale position would
        pull the point back from under the pointer.
        """
        try:
            spec = self._artist_spec(artist_id)
        except ValueError:
            return
        if rev is not None and rev != spec["rev"]:
            # The data was replaced while this message was in flight, so the
            # index may name a different point now.
            return
        buffers = spec["buffers"]
        xs = np.frombuffer(buffers["x"], dtype=np.float32).copy()
        ys = np.frombuffer(buffers["y"], dtype=np.float32).copy()
        if not 0 <= index < xs.size:
            return
        xs[index], ys[index] = x, y
        spec["buffers"] = {**buffers, "x": xs.tobytes(), "y": ys.tobytes()}

    def hold(self):
        """Batch every property write and artist change made inside the block
        into one sync, instead of one message per assignment.

        >>> with fig.hold():
        ...     ax.xlabel = "time"
        ...     ax.ylabel = "value"
        """
        return self.hold_sync()

    def connect(self, name: str, callback: Callable[[Event], None]) -> int:
        """Call `callback(event)` for each event `name`; returns an id for `disconnect`.

        Names: ``"press"`` and ``"release"`` (any button), ``"click"``, a
        release that stayed where it was pressed, ``"move"`` (at most once per
        animation frame), and ``"enter"`` and ``"leave"`` for the pointer
        crossing into or out of an axes, and ``"scroll"`` for the wheel or a
        trackpad (see `dx`, `dy`). Connecting ``"scroll"`` stops the page
        scrolling while the pointer is over the plot. ``"key_press"`` and
        ``"key_release"`` report the keyboard while the plot has focus (click
        it first), with the pointer's position and `hits`, so a key can act
        on the artist under the pointer. Holding a key down reports it once.
        ``"drag_start"``, ``"drag"`` and ``"drag_end"`` follow a point of a
        `draggable` scatter as the left button drags it (``"drag"`` at most
        once per animation frame); each carries one hit, the point at its new
        position.
        The event is an
        [`Event`][rustyplot.Event].

        The left button belongs to the active toolbar tool (pan or zoom
        box): while one is on, left presses, releases and clicks are not
        reported, nor are moves during its drag, nor the wheel over an axes
        while the pan/zoom tool is on (it zooms), but the middle and right
        buttons still are, so you can edit a plot while navigating it.

        >>> def report(event):
        ...     print(event.button, event.x, event.y, event.hits)
        >>> cid = fig.connect("press", report)
        >>> fig.disconnect(cid)
        """
        if name not in EVENT_NAMES:
            raise ValueError(f"unknown event {name!r}; choose one of: {', '.join(map(repr, EVENT_NAMES))}.")
        if not callable(callback):
            raise TypeError(f"`callback` must be callable, got {type(callback).__name__}.")
        cid = next(self._listener_ids)
        self._listeners[cid] = (name, callback)
        self._sync_events()
        return cid

    def disconnect(self, cid: int) -> None:
        """Remove the callback registered as `cid` by `connect`."""
        if self._listeners.pop(cid, None) is None:
            raise KeyError(f"no callback with id {cid!r}; ids come from `fig.connect`.")
        self._sync_events()

    def on_click(self, callback: Callable[[Event], None]) -> Callable:
        """Register `callback` for ``"click"`` events; usable as a decorator."""
        self.connect("click", callback)
        return callback

    def _sync_events(self) -> None:
        names = {name for name, _ in self._listeners.values()}
        # Python's copy of a dragged point is brought up to date from the
        # drop, whether or not anyone is listening for it.
        if any(s["props"].get("draggable") for s in self._artists):
            names.add("drag_end")
        names = sorted(names)
        if names != list(self._events):
            self._events = names

    def _handle_frontend_msg(self, _widget, content, _buffers) -> None:
        if not isinstance(content, dict):
            return
        if content.get("type") == "toolbar":
            self._toolbar_api._clicked(content.get("id"))
        elif content.get("type") == "event":
            event = event_from_message(self, content)
            if event is None:
                return
            if event.name in ("drag", "drag_end"):
                for h in content.get("hits", ()):
                    self._move_point(h["artist"], h["index"], h["x"], h["y"], h.get("rev"))
            for name, callback in list(self._listeners.values()):
                if name == event.name:
                    callback(event)


def subplots(nrows: int = 1, ncols: int = 1, **kwargs) -> tuple[Figure, "Axes | tuple[Axes, ...]"]:
    """Create a figure with an `nrows x ncols` grid of axes.

    Returns `(fig, ax)` where `ax` is a single [`Axes`][rustyplot.Axes] for a
    1x1 figure, or a tuple of axes (row-major) otherwise.
    """
    fig = Figure(nrows=nrows, ncols=ncols, **kwargs)
    return fig, fig.axes


def scatter(x, y, size: float = 6.0, color=None, picker=None, **kwargs) -> Figure:
    """Create a single-axes figure showing a scatter plot of `x` against `y`."""
    fig, ax = subplots(**kwargs)
    ax.scatter(x, y, size=size, color=color, picker=picker)
    return fig


def plot(x, y, line: dict | bool | None = True, marker: dict | None = None, color=None, picker=None, **kwargs) -> Figure:
    """Create a single-axes figure showing a line plot of `x` against `y`.

    See [`Axes.plot`][rustyplot.Axes.plot].
    """
    fig, ax = subplots(**kwargs)
    ax.plot(x, y, line=line, marker=marker, color=color, picker=picker)
    return fig
