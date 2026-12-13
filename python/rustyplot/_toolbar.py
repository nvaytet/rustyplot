"""The figure's toolbar, `fig.toolbar`.

The buttons are drawn by the frontend; this object only holds their
description, in one synced trait on the figure, so a figure displayed late (or
twice) gets the same toolbar. Clicks on custom buttons come back as messages.
"""

from __future__ import annotations

import itertools
from typing import Callable
from xml.etree import ElementTree

#: Icons the frontend can draw by name; anything else is taken as raw SVG.
ICONS = ("home", "pan_zoom", "box_zoom")
POSITIONS = ("left", "right", "top", "bottom")
MODES = ("pan_zoom", "box_zoom")

# Built-ins are told apart from custom buttons by name: the frontend runs
# them itself, so they work without a round trip to the kernel.
_BUILTIN = {
    "home": {"kind": "home", "icon": "home", "title": "Reset the view to fit the data"},
    "pan_zoom": {"kind": "tool", "icon": "pan_zoom", "title": "Pan and zoom (drag to move, scroll to zoom)"},
    "box_zoom": {"kind": "tool", "icon": "box_zoom", "title": "Box zoom (drag a rectangle)"},
}


def default_toolbar() -> dict:
    """Layout and buttons, which only Python writes. The active tool is a
    separate trait, since the frontend writes that one too and a click must
    never carry a stale copy of the rest back."""
    return {
        "visible": True,
        "position": "left",
        "items": [{"name": name, **spec} for name, spec in _BUILTIN.items()],
    }


def check_svg(icon) -> None:
    """Accept only a single inert `<svg>` document: the frontend adds it to
    the page, so scripts, event handlers and links are refused."""
    problem = None
    try:
        root = ElementTree.fromstring(icon)
    except (ElementTree.ParseError, TypeError, ValueError):
        root = None
    if root is None or root.tag.rsplit("}", 1)[-1] != "svg":
        problem = "it is not one well-formed <svg> element"
    else:
        for node in root.iter():
            if node.tag.rsplit("}", 1)[-1].lower() in ("script", "foreignobject", "iframe", "use", "image"):
                problem = f"it contains <{node.tag.rsplit('}', 1)[-1]}>"
            for attr in node.attrib:
                if attr.rsplit("}", 1)[-1].lower().startswith("on") or attr.rsplit("}", 1)[-1].lower() == "href":
                    problem = f"it has the attribute {attr!r}"
    if problem:
        raise ValueError(f"`icon` must be a plain, self-contained <svg> (shapes and paths only); {problem}.")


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
        # Keyed by a registration id, not the name, so a click from a view
        # that has not yet seen a remove-and-re-add cannot reach the new callback.
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._ids = itertools.count(1)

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
        return self._figure._toolbar_mode or None

    @mode.setter
    def mode(self, value: str | None) -> None:
        if value is not None and value not in MODES:
            raise ValueError(f"`mode` must be one of {', '.join(map(repr, MODES))} or None, got {value!r}.")
        self._figure._toolbar_mode = value or ""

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
        `"box_zoom"`) or a complete `<svg>` string of shapes and paths (no
        scripts, event handlers, links or images); use `fill="currentColor"`
        or `stroke="currentColor"` so it follows the theme. `title` is the
        tooltip, and `index` where to put the button (default: the end).
        """
        if not isinstance(name, str) or not name:
            raise ValueError("a button needs a non-empty `name`, which `remove` uses to find it.")
        if name in _BUILTIN:
            raise ValueError(f"{name!r} is the name of a built-in button; pick another name.")
        if name in self.buttons:
            raise ValueError(f"there is already a button named {name!r}; `remove({name!r})` it first.")
        if not callable(callback):
            raise TypeError(f"`callback` must be callable with no arguments, got {callback!r}.")
        if icon not in ICONS:
            if not (isinstance(icon, str) and icon.lstrip().startswith("<svg")):
                raise ValueError(
                    f"`icon` must be one of {', '.join(map(repr, ICONS))} or an '<svg ...>' string, got {icon!r}."
                )
            check_svg(icon)
        items = list(self._state()["items"])
        ident = next(self._ids)
        item = {"name": name, "kind": "custom", "id": ident, "icon": icon, "title": title or name}
        items.insert(len(items) if index is None else index, item)
        self._callbacks[ident] = callback
        self._write(items=items)

    def remove(self, name: str) -> None:
        """Remove a button, built-in or not. `reset()` brings the defaults back.

        Removing a tool's button does not turn the tool off: `mode` still
        selects it.
        """
        if name not in self.buttons:
            raise KeyError(f"no button named {name!r}; the buttons are {', '.join(map(repr, self.buttons))}.")
        for item in self._state()["items"]:
            if item["name"] == name:
                self._callbacks.pop(item.get("id"), None)
        self._write(items=[i for i in self._state()["items"] if i["name"] != name])

    def reset(self) -> None:
        """Back to the default buttons, shown on the left, with no tool active."""
        self._callbacks.clear()
        self._figure._toolbar = default_toolbar()
        self._figure._toolbar_mode = ""

    def _clicked(self, ident) -> None:
        callback = self._callbacks.get(ident)
        if callback is not None:
            callback()
