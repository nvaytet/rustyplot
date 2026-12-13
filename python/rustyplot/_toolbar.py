"""The figure's toolbar, `fig.toolbar`.

The buttons are drawn by the frontend; this object only holds their
description, in one synced trait on the figure, so a figure displayed late (or
twice) gets the same toolbar. Clicks on custom buttons come back as messages.
"""

from __future__ import annotations

from typing import Callable

#: Icons the frontend can draw by name; anything else is taken as raw SVG.
ICONS = ("home", "pan_zoom", "box_zoom")
POSITIONS = ("left", "right", "top", "bottom")
MODES = ("pan_zoom", "box_zoom")

# Built-ins are told apart from custom buttons by name: the frontend runs
# them itself, so they work without a round trip to the kernel.
_BUILTIN = {
    "home": {"icon": "home", "title": "Reset the view to fit the data"},
    "pan_zoom": {"icon": "pan_zoom", "title": "Pan and zoom (drag to move, scroll to zoom)"},
    "box_zoom": {"icon": "box_zoom", "title": "Box zoom (drag a rectangle)"},
}


def default_toolbar() -> dict:
    return {
        "visible": True,
        "position": "left",
        "mode": "",
        "items": [{"name": name, **spec} for name, spec in _BUILTIN.items()],
    }


class Toolbar:
    """The buttons beside a figure, and the tool they select.

    >>> fig.toolbar.visible = False       # hide it; the tools still work
    >>> fig.toolbar.position = "top"      # "left", "right", "top" or "bottom"
    >>> fig.toolbar.mode = "box_zoom"     # what dragging on the plot does
    >>> fig.toolbar.home()                # what the home button does
    >>> fig.toolbar.add_button("save", "<svg ...>", lambda: ...)
    >>> fig.toolbar.remove("box_zoom")

    Hiding the toolbar leaves `mode` and `home()` as the way to drive the
    plot from your own widgets.
    """

    def __init__(self, figure) -> None:
        self._figure = figure
        self._callbacks: dict[str, Callable[[], None]] = {}

    def _state(self) -> dict:
        return self._figure._toolbar

    def _write(self, **changes) -> None:
        # A new dict: traitlets only notifies on reassignment.
        self._figure._toolbar = {**self._state(), **changes}

    @property
    def visible(self) -> bool:
        """Whether the toolbar is shown."""
        return self._state()["visible"]

    @visible.setter
    def visible(self, value: bool) -> None:
        self._write(visible=bool(value))

    @property
    def position(self) -> str:
        """Which side of the plot the toolbar is on."""
        return self._state()["position"]

    @position.setter
    def position(self, value: str) -> None:
        if value not in POSITIONS:
            raise ValueError(f"`position` must be one of {', '.join(map(repr, POSITIONS))}, got {value!r}.")
        self._write(position=value)

    @property
    def mode(self) -> str | None:
        """The active tool: `"pan_zoom"`, `"box_zoom"` or `None` for neither.

        Follows the buttons as they are clicked. With no tool active the
        plot ignores the mouse, and the wheel scrolls the page.
        """
        return self._state()["mode"] or None

    @mode.setter
    def mode(self, value: str | None) -> None:
        if value is not None and value not in MODES:
            raise ValueError(f"`mode` must be one of {', '.join(map(repr, MODES))} or None, got {value!r}.")
        self._write(mode=value or "")

    def home(self) -> None:
        """Reset every axes to fit its data, as the home button does.

        Acts in the browser, so it needs the figure to be on screen.
        """
        self._figure.send({"type": "home"})

    @property
    def buttons(self) -> tuple[str, ...]:
        """The names of the buttons, in order."""
        return tuple(item["name"] for item in self._state()["items"])

    def add_button(
        self,
        name: str,
        icon: str,
        callback: Callable[[], None],
        title: str | None = None,
        index: int | None = None,
    ) -> None:
        """Add a button that calls `callback()` when clicked.

        `icon` is one of the built-in names (`"home"`, `"pan_zoom"`,
        `"box_zoom"`) or a complete `<svg>` string; use `fill="currentColor"`
        or `stroke="currentColor"` so it follows the theme. `title` is the
        tooltip, and `index` where to put the button (default: the end).
        """
        if not isinstance(name, str) or not name:
            raise ValueError("a button needs a non-empty `name`, which `remove` uses to find it.")
        if name in self.buttons:
            raise ValueError(f"there is already a button named {name!r}; `remove({name!r})` it first.")
        if not callable(callback):
            raise TypeError(f"`callback` must be callable with no arguments, got {callback!r}.")
        if icon not in ICONS and not (isinstance(icon, str) and icon.lstrip().startswith("<svg")):
            raise ValueError(
                f"`icon` must be one of {', '.join(map(repr, ICONS))} or an '<svg ...>' string, got {icon!r}."
            )
        items = list(self._state()["items"])
        items.insert(len(items) if index is None else index, {"name": name, "icon": icon, "title": title or name})
        self._callbacks[name] = callback
        self._write(items=items)

    def remove(self, name: str) -> None:
        """Remove a button, built-in or not. `reset()` brings the defaults back.

        Removing a tool's button does not turn the tool off: `mode` still
        selects it.
        """
        if name not in self.buttons:
            raise KeyError(f"no button named {name!r}; the buttons are {', '.join(map(repr, self.buttons))}.")
        self._callbacks.pop(name, None)
        self._write(items=[i for i in self._state()["items"] if i["name"] != name])

    def reset(self) -> None:
        """Back to the default buttons, shown on the left, with no tool active."""
        self._callbacks.clear()
        self._figure._toolbar = default_toolbar()

    def _clicked(self, name: str) -> None:
        callback = self._callbacks.get(name)
        if callback is not None:
            callback()
