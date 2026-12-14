"""Mouse events delivered to `fig.connect` callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

#: Event names accepted by `Figure.connect`.
EVENT_NAMES = ("press", "release", "click", "move", "enter", "leave", "scroll")


class Hit(NamedTuple):
    """A pickable artist under the pointer, and the point of it that is closest."""

    artist: Any
    index: int
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class MouseEvent:
    """What a mouse callback receives.

    `axes` is the [`Axes`][rustyplot.Axes] under the pointer, or `None` in the
    figure margins, and `x`, `y` are the data coordinates there (`None` when
    `axes` is). `px`, `py` are pixels from the figure's top-left corner.
    `clicks` counts quick repeated presses: 2 on the second press of a
    double-click, so a double-click is a press with `clicks == 2` and needs no
    event of its own. A ``"scroll"`` carries the wheel's movement in `dx`, `dy`
    (pixels; positive `dy` is scrolling down, away from you, as in browsers),
    and is 0 for every other event. ``"move"``, ``"enter"`` and ``"leave"`` involve no button, so
    their `button` is `None`, `clicks` is 0 and `hits` is empty. A ``"leave"``
    names the axes that was left, with `x`, `y` where the pointer is now in
    that axes' coordinates (outside its limits). `hits` holds the artists with a `picker` under the
    pointer, topmost first; it is empty when nothing was hit.
    """

    name: str
    axes: Any
    x: float | None
    y: float | None
    px: float
    py: float
    button: str | None
    modifiers: frozenset
    clicks: int
    hits: tuple
    dx: float = 0.0
    dy: float = 0.0


def event_from_message(figure, content: dict) -> MouseEvent | None:
    """Build an event from the frontend's message, or `None` if it is stale
    (an axes or artist that no longer exists)."""
    index = content.get("axes")
    axes = None
    if index is not None:
        if not 0 <= index < len(figure._axes):
            return None
        axes = figure._axes[index]
    hits = []
    for h in content.get("hits", ()):
        artist = figure._handles.get(h["artist"])
        if artist is not None:
            hits.append(Hit(artist, int(h["index"]), h["x"], h["y"]))
    return MouseEvent(
        name=content["name"],
        axes=axes,
        x=content.get("x"),
        y=content.get("y"),
        px=content["px"],
        py=content["py"],
        button=content.get("button"),
        modifiers=frozenset(content.get("modifiers", ())),
        clicks=int(content.get("clicks", 1)),
        hits=tuple(hits),
        dx=content.get("dx", 0.0),
        dy=content.get("dy", 0.0),
    )
