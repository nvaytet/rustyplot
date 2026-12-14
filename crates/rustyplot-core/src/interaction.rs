//! Interaction state machine, shared by every frontend so that pan/zoom behave
//! identically on the desktop and in the notebook.

use crate::artist::{Artist, ArtistId};
use crate::scene::Scene;

/// Result of hit-testing a pixel position against the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    pub axes: usize,
    pub artist: ArtistId,
    pub index: usize,
    pub x: f32,
    pub y: f32,
    pub distance_px: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Middle,
    Right,
}

/// Keyboard modifiers held during an event, as a bitmask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modifiers(pub u8);

impl Modifiers {
    pub const SHIFT: u8 = 1;
    pub const CTRL: u8 = 2;
    pub const ALT: u8 = 4;
    pub const META: u8 = 8;
}

/// A raw pointer button transition from a frontend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerInput {
    pub px: f32,
    pub py: f32,
    pub button: Button,
    pub modifiers: Modifiers,
    /// Any monotonic clock, in milliseconds; only differences are used.
    pub time_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Press,
    Release,
    /// A release that follows its press without moving beyond the click slop.
    Click,
    /// The pointer moved. Carries no button or click count.
    Move,
    /// The pointer entered an axes.
    Enter,
    /// The pointer left an axes; `axes` names the one it left, and the data
    /// coordinates are where the pointer is now, in that axes' view.
    Leave,
    /// The wheel or trackpad scrolled; see [`PointerEvent::scroll`].
    Scroll,
    /// A key went down; see [`PointerEvent::key`].
    KeyPress,
    KeyRelease,
    /// A draggable point began to move; see [`Interaction::drag_points`].
    DragStart,
    /// A dragged point moved. The one hit is the point, at its new position.
    Drag,
    /// The dragged point was let go (or the drag was cancelled) where it is.
    DragEnd,
}

/// One pickable point under the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventHit {
    pub artist: ArtistId,
    pub index: usize,
    pub x: f32,
    pub y: f32,
}

/// What a frontend reports to user callbacks.
#[derive(Clone, Debug, PartialEq)]
pub struct PointerEvent {
    pub kind: EventKind,
    /// The axes under the pointer, `None` in the figure margins.
    pub axes: Option<usize>,
    /// Data coordinates; `None` exactly when `axes` is.
    pub data: Option<(f32, f32)>,
    pub px: f32,
    pub py: f32,
    /// `None` for move, enter and leave.
    pub button: Option<Button>,
    pub modifiers: Modifiers,
    /// 0 for move, enter and leave; otherwise 1 for a lone press, 2 for the second of a quick pair, and so on.
    pub clicks: u32,
    /// Pickable artists under the pointer, topmost first.
    pub hits: Vec<EventHit>,
    /// `(dx, dy)` of a scroll in pixels, browser convention: positive `dy`
    /// scrolls down (and zooms out, in a tool). `(0, 0)` for other events.
    pub scroll: (f32, f32),
    /// The key of a `KeyPress`/`KeyRelease`, as the frontend names it (the
    /// DOM's `KeyboardEvent.key`); `None` for pointer events.
    pub key: Option<String>,
}

/// Presses closer together than this in time and space continue a multi-click.
const MULTI_CLICK_MS: f64 = 400.0;
const MULTI_CLICK_PX: f32 = 5.0;

/// A press that no tool claimed, tracked until its release.
#[derive(Clone, Copy, Debug)]
struct Gesture {
    button: Button,
    last: (f32, f32),
    travelled: f32,
    clicks: u32,
}

#[derive(Clone, Copy, Debug)]
struct PreviousPress {
    button: Button,
    at: (f32, f32),
    time_ms: f64,
    clicks: u32,
}

/// Which gesture a drag/scroll currently performs. Toolbar buttons in every
/// frontend (native and notebook) just call [`Interaction::set_mode`]; the
/// gating below is the single place that decides what pan/box-zoom/scroll
/// actually do, so the two frontends can never drift apart (see AGENTS.md's
/// "interaction logic lives in `rustyplot-core::interaction`").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteractionMode {
    /// Drag pans the axes under the cursor, and the wheel zooms at it.
    ///
    /// One mode rather than two, because panning and zooming are not
    /// alternatives: reaching a region of interest means alternating
    /// between them constantly, and making that a toolbar round-trip
    /// would be the wrong trade for the one thing separating them buys
    /// (a mode in which the wheel scrolls the page instead).
    PanZoom,
    /// Drag draws a rectangle; releasing zooms the view to it.
    BoxZoom,
}

/// Tracks drag state and applies pan/zoom to a scene's axes.
///
/// Pixel positions passed in are figure-absolute (origin top-left of the
/// whole canvas); the axes under the cursor is found via [`Scene::axes_at`].
#[derive(Clone, Debug)]
pub struct Interaction {
    pub pick_radius_px: f32,
    /// Wheel sensitivity: view extent is multiplied by `exp(delta * zoom_rate)`.
    pub zoom_rate: f32,
    /// Pointer movement below this distance still counts as a click, not a drag.
    pub click_slop_px: f32,
    /// The active tool, or `None` if no toolbar button is toggled on (in
    /// which case dragging and the wheel do nothing; a plain click still
    /// reaches [`Interaction::pick`] via `pointer_up`'s click/drag split).
    mode: Option<InteractionMode>,
    drag: Option<DragState>,
    gesture: Option<Gesture>,
    previous_press: Option<PreviousPress>,
    /// The axes the pointer was last reported over, for enter and leave.
    hover: Option<usize>,
    point_drag: Option<PointDrag>,
}

/// A draggable point grabbed by the left button.
#[derive(Clone, Copy, Debug)]
struct PointDrag {
    axes: usize,
    artist: ArtistId,
    index: usize,
    pressed_at: (f32, f32),
    /// Where the point is relative to the pointer, in data units, so it does
    /// not jump to the cursor when grabbed off-centre.
    offset: (f32, f32),
    /// Set once the pointer has moved past the click slop.
    moving: bool,
    last: (f32, f32),
}

#[derive(Clone, Copy, Debug)]
struct DragState {
    axes: usize,
    /// Pixel position at `pointer_down`, kept (in addition to `last`) so
    /// box-zoom can report the drag's full rectangle, not just its latest
    /// step -- unlike pan, which only ever needs the delta since last move.
    start: (f32, f32),
    last: (f32, f32),
    travelled: f32,
}

/// Normalizes two corner points into `(x, y, width, height)` with a
/// top-left origin and non-negative extents, regardless of drag direction.
fn rect_from(a: (f32, f32), b: (f32, f32)) -> (f32, f32, f32, f32) {
    (a.0.min(b.0), a.1.min(b.1), (b.0 - a.0).abs(), (b.1 - a.1).abs())
}

impl Default for Interaction {
    fn default() -> Self {
        Self {
            pick_radius_px: 10.0,
            zoom_rate: 0.0015,
            click_slop_px: 4.0,
            mode: None,
            drag: None,
            gesture: None,
            previous_press: None,
            hover: None,
            point_drag: None,
        }
    }
}

impl Interaction {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    pub fn mode(&self) -> Option<InteractionMode> {
        self.mode
    }

    /// Switches the active tool (or clears it, with `None`). Cancels any
    /// drag in progress, so switching tools mid-drag can't leave a pan or a
    /// box-zoom half-applied.
    pub fn set_mode(&mut self, mode: Option<InteractionMode>) {
        self.mode = mode;
        self.drag = None;
    }

    /// Begin a drag, locking onto whichever axes is under the cursor. Does
    /// nothing if the position is outside every axes' plot area.
    pub fn pointer_down(&mut self, px: f32, py: f32, scene: &Scene) {
        if let Some(axes) = scene.axes_at(px, py) {
            self.drag = Some(DragState {
                axes,
                start: (px, py),
                last: (px, py),
                travelled: 0.0,
            });
        }
    }

    /// Returns `true` if the view (or, in box-zoom mode, the in-progress
    /// selection rectangle) changed and a redraw is needed.
    pub fn pointer_move(&mut self, px: f32, py: f32, scene: &mut Scene) -> bool {
        if let Some(g) = self.gesture.as_mut() {
            g.travelled += ((px - g.last.0).powi(2) + (py - g.last.1).powi(2)).sqrt();
            g.last = (px, py);
        }
        let Some(drag) = self.drag.as_mut() else {
            return false;
        };
        let dx = px - drag.last.0;
        let dy = py - drag.last.1;
        drag.last = (px, py);
        drag.travelled += (dx * dx + dy * dy).sqrt();
        if dx == 0.0 && dy == 0.0 {
            return false;
        }
        match self.mode {
            Some(InteractionMode::PanZoom) => {
                let axes = &mut scene.axes[drag.axes];
                axes.view.pan_by_pixels(dx, dy, axes.rect.viewport());
                true
            }
            // The rectangle itself is only ever drawn from `drag_rect`, not
            // stored anywhere else, so there is nothing to update here
            // besides `drag.last` above; the redraw just re-reads it.
            Some(InteractionMode::BoxZoom) => true,
            None => false,
        }
    }

    /// Ends a drag at `(px, py)` -- the pointer's actual release position,
    /// which may be beyond the last `pointer_move` the browser delivered --
    /// applying a box-zoom if that was the active tool and the gesture was
    /// a genuine drag rather than a click. Reports whether it should be
    /// treated as a click.
    pub fn pointer_up(&mut self, px: f32, py: f32, scene: &mut Scene) -> bool {
        let Some(mut drag) = self.drag.take() else {
            return false;
        };
        let dx = px - drag.last.0;
        let dy = py - drag.last.1;
        drag.travelled += (dx * dx + dy * dy).sqrt();
        drag.last = (px, py);
        let was_click = drag.travelled <= self.click_slop_px;
        if self.mode == Some(InteractionMode::BoxZoom) && !was_click {
            let (rx, ry, rw, rh) = rect_from(drag.start, drag.last);
            // Require a rectangle with some visible extent in *both*
            // dimensions (not just non-zero): a drag that is almost, but
            // not exactly, axis-aligned would otherwise zoom to a sliver a
            // fraction of a pixel tall or wide, leaving the axes unusable.
            if rw > self.click_slop_px && rh > self.click_slop_px {
                let axes = &mut scene.axes[drag.axes];
                let vp = axes.rect.viewport();
                let (x0, y0) = axes.view.screen_to_data(rx - axes.rect.x, ry - axes.rect.y, vp);
                let (x1, y1) =
                    axes
                        .view
                        .screen_to_data(rx + rw - axes.rect.x, ry + rh - axes.rect.y, vp);
                axes.view = crate::view::View2d::new(x0.min(x1), x0.max(x1), y0.min(y1), y0.max(y1));
            }
        }
        was_click
    }

    /// Aborts a drag in progress without applying anything -- for a
    /// `pointercancel` (e.g. the OS interrupts the gesture), which must not
    /// commit a box-zoom or count as a click the way `pointer_up` would.
    ///
    /// A dragged point stays where it is, and the returned `DragEnd` says so.
    pub fn cancel(&mut self, px: f32, py: f32, scene: &Scene) -> Option<PointerEvent> {
        self.drag = None;
        self.gesture = None;
        self.drop_point(px, py, Modifiers::default(), scene)
    }

    /// Lets go of the held point if it belongs to `artist` (or whatever it
    /// is, for `None`), for when its artist is replaced, removed or no longer
    /// draggable. The `DragEnd` is where the point was last seen.
    pub fn stop_point_drag(&mut self, artist: Option<ArtistId>, scene: &Scene) -> Option<PointerEvent> {
        let d = self.point_drag.filter(|d| artist.is_none_or(|a| a == d.artist))?;
        self.drop_point(d.last.0, d.last.1, Modifiers::default(), scene)
    }


    /// A pointer button went down. The left button belongs to the active
    /// tool (pan or box zoom), which gets it and reports no event; every
    /// other press, and every press with no tool, is reported.
    pub fn press(&mut self, input: PointerInput, scene: &Scene) -> Option<PointerEvent> {
        if input.button == Button::Left && self.mode.is_some() {
            self.pointer_down(input.px, input.py, scene);
            return None;
        }
        let at = (input.px, input.py);
        let clicks = match self.previous_press {
            Some(p)
                if p.button == input.button
                    && input.time_ms - p.time_ms <= MULTI_CLICK_MS
                    && (at.0 - p.at.0).hypot(at.1 - p.at.1) <= MULTI_CLICK_PX =>
            {
                p.clicks + 1
            }
            _ => 1,
        };
        self.previous_press = Some(PreviousPress { button: input.button, at, time_ms: input.time_ms, clicks });
        self.gesture = Some(Gesture { button: input.button, last: at, travelled: 0.0, clicks });
        let press = self.event(EventKind::Press, input, clicks, scene);
        if input.button == Button::Left {
            self.point_drag = self.grab(&press, scene);
        }
        Some(press)
    }

    /// The topmost draggable point under a press, as a drag not yet moving.
    fn grab(&self, press: &PointerEvent, scene: &Scene) -> Option<PointDrag> {
        let (axes, (dx, dy)) = (press.axes?, press.data?);
        let hit = press.hits.iter().find(|h| scene.axes[axes].draggables.contains(&h.artist))?;
        Some(PointDrag {
            axes,
            artist: hit.artist,
            index: hit.index,
            pressed_at: (press.px, press.py),
            offset: (hit.x - dx, hit.y - dy),
            moving: false,
            last: (press.px, press.py),
        })
    }

    /// Whether a draggable point is held by the left button.
    pub fn has_point_drag(&self) -> bool {
        self.point_drag.is_some()
    }

    /// The pointer moved while the left button holds a draggable point. The
    /// point follows the pointer, in the scene itself, so no frontend round
    /// trip is involved; the events (`DragStart` once, then `Drag`) tell
    /// callbacks where it went. Empty when no point is held, or it has not
    /// yet moved past the click slop, so a plain click on a point is still a click.
    pub fn drag_points(&mut self, px: f32, py: f32, modifiers: Modifiers, scene: &mut Scene) -> Vec<PointerEvent> {
        let Some(mut d) = self.point_drag else {
            return Vec::new();
        };
        let mut events = Vec::new();
        d.last = (px, py);
        self.point_drag = Some(d);
        if !d.moving {
            let (sx, sy) = d.pressed_at;
            if (px - sx).hypot(py - sy) <= self.click_slop_px {
                return events;
            }
            d.moving = true;
            self.point_drag = Some(d);
            events.push(self.drag_event(EventKind::DragStart, &d, px, py, modifiers, scene));
        }
        let axes = &mut scene.axes[d.axes];
        let (x, y) = axes.view.screen_to_data(px - axes.rect.x, py - axes.rect.y, axes.rect.viewport());
        let moved = axes.artist_mut(d.artist).is_some_and(|a| a.set_point(d.index, x + d.offset.0, y + d.offset.1));
        if moved {
            events.push(self.drag_event(EventKind::Drag, &d, px, py, modifiers, scene));
        }
        events
    }

    fn drag_event(
        &self,
        kind: EventKind,
        d: &PointDrag,
        px: f32,
        py: f32,
        modifiers: Modifiers,
        scene: &Scene,
    ) -> PointerEvent {
        let hit = scene.axes[d.axes]
            .artist(d.artist)
            .and_then(|a| a.point(d.index))
            .map(|(x, y)| EventHit { artist: d.artist, index: d.index, x, y });
        Self::build(kind, Some(d.axes), px, py, Some(Button::Left), modifiers, 0, hit.into_iter().collect(), scene)
    }

    /// Lets go of a held point; a `DragEnd` only if it had started moving.
    fn drop_point(&mut self, px: f32, py: f32, modifiers: Modifiers, scene: &Scene) -> Option<PointerEvent> {
        let d = self.point_drag.take().filter(|d| d.moving)?;
        Some(self.drag_event(EventKind::DragEnd, &d, px, py, modifiers, scene))
    }

    /// A pointer button came up: the `Release` it ends, then a `Click` if the
    /// pointer stayed put. Empty for the left button of a tool's drag, whose
    /// box zoom is applied here.
    pub fn release(&mut self, input: PointerInput, scene: &mut Scene) -> Vec<PointerEvent> {
        // A browser reports a chord's last release, whichever button that
        // was, so any release lets go of a held point.
        let ended = self.drop_point(input.px, input.py, input.modifiers, scene);
        let mut events = self.release_button(input, scene);
        if let Some(end) = ended {
            // A drag is not a click, even if the point came back to where it started.
            events.retain(|e| e.kind != EventKind::Click);
            events.insert(0, end);
        }
        events
    }

    fn release_button(&mut self, input: PointerInput, scene: &mut Scene) -> Vec<PointerEvent> {
        let Some(mut g) = self.gesture.filter(|g| g.button == input.button) else {
            // A browser reports a chord's last release, whichever button that
            // was, so any release must end a tool drag.
            self.pointer_up(input.px, input.py, scene);
            return Vec::new();
        };
        self.gesture = None;
        g.travelled += ((input.px - g.last.0).powi(2) + (input.py - g.last.1).powi(2)).sqrt();
        let mut events = vec![self.event(EventKind::Release, input, g.clicks, scene)];
        if g.travelled <= self.click_slop_px {
            events.push(self.event(EventKind::Click, input, g.clicks, scene));
        }
        events
    }

    fn event(&self, kind: EventKind, input: PointerInput, clicks: u32, scene: &Scene) -> PointerEvent {
        let axes = scene.axes_at(input.px, input.py);
        let hits = axes.map_or_else(Vec::new, |a| self.hits(a, input.px, input.py, scene));
        Self::build(kind, axes, input.px, input.py, Some(input.button), input.modifiers, clicks, hits, scene)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        kind: EventKind,
        axes: Option<usize>,
        px: f32,
        py: f32,
        button: Option<Button>,
        modifiers: Modifiers,
        clicks: u32,
        hits: Vec<EventHit>,
        scene: &Scene,
    ) -> PointerEvent {
        let data = axes.map(|a| {
            let ax = &scene.axes[a];
            ax.view.screen_to_data(px - ax.rect.x, py - ax.rect.y, ax.rect.viewport())
        });
        PointerEvent { kind, axes, data, px, py, button, modifiers, clicks, hits, scroll: (0.0, 0.0), key: None }
    }

    /// The pointer is at `(px, py)` with no tool dragging: reports leaving
    /// the axes it was over, entering the one it is over now, and the move.
    /// Nothing is reported during a tool's drag, which owns the pointer; the
    /// first move after it catches up on any axes crossed meanwhile.
    pub fn hover(&mut self, px: f32, py: f32, modifiers: Modifiers, scene: &Scene) -> Vec<PointerEvent> {
        if self.drag.is_some() || self.point_drag.is_some_and(|d| d.moving) {
            return Vec::new();
        }
        let now = scene.axes_at(px, py);
        let hits = now.map_or_else(Vec::new, |a| self.hits(a, px, py, scene));
        let mut events = Vec::new();
        let mut push = |kind, axes, hits| {
            events.push(Self::build(kind, axes, px, py, None, modifiers, 0, hits, scene));
        };
        if self.hover != now {
            if let Some(old) = self.hover {
                push(EventKind::Leave, Some(old), Vec::new());
            }
            if now.is_some() {
                push(EventKind::Enter, now, hits.clone());
            }
        }
        push(EventKind::Move, now, hits);
        self.hover = now;
        events
    }

    /// The wheel scrolled by `(dx, dy)` pixels at `(px, py)`. Returns whether
    /// the active pan/zoom tool claimed it by zooming (the view changed, and
    /// there is no event), else the event if `want_event`. A tool claims the
    /// wheel only over an axes, and box zoom does not claim it at all.
    pub fn scroll(
        &mut self,
        px: f32,
        py: f32,
        (dx, dy): (f32, f32),
        modifiers: Modifiers,
        want_event: bool,
        scene: &mut Scene,
    ) -> (bool, Option<PointerEvent>) {
        if self.wheel(px, py, dy, scene) {
            return (true, None);
        }
        if !want_event {
            return (false, None);
        }
        let axes = scene.axes_at(px, py);
        let mut e = Self::build(EventKind::Scroll, axes, px, py, None, modifiers, 0, Vec::new(), scene);
        e.scroll = (dx, dy);
        (false, Some(e))
    }

    /// A key went down or up. The event carries the pointer's last position
    /// and what is under it, so a key can act on the hovered artist; with the
    /// pointer outside the canvas (`inside` false) there is no axes or hit.
    #[allow(clippy::too_many_arguments)]
    pub fn key(
        &self,
        pressed: bool,
        key: String,
        px: f32,
        py: f32,
        inside: bool,
        modifiers: Modifiers,
        scene: &Scene,
    ) -> PointerEvent {
        let kind = if pressed { EventKind::KeyPress } else { EventKind::KeyRelease };
        let axes = if inside { scene.axes_at(px, py) } else { None };
        let hits = axes.map_or_else(Vec::new, |a| self.hits(a, px, py, scene));
        let mut e = Self::build(kind, axes, px, py, None, modifiers, 0, hits, scene);
        e.key = Some(key);
        e
    }

    /// Forget the button gesture being tracked, without touching a tool's
    /// drag; for when nobody listens to button events any more.
    pub fn clear_gesture(&mut self) {
        self.gesture = None;
        self.previous_press = None;
    }

    /// Forget which axes the pointer was over, so a new subscription starts
    /// from a clean slate instead of a stale enter/leave.
    pub fn clear_hover(&mut self) {
        self.hover = None;
    }

    /// The pointer left the canvas altogether.
    pub fn leave_canvas(&mut self, px: f32, py: f32, modifiers: Modifiers, scene: &Scene) -> Option<PointerEvent> {
        let old = self.hover.take()?;
        Some(Self::build(EventKind::Leave, Some(old), px, py, None, modifiers, 0, Vec::new(), scene))
    }

    /// Every pickable artist with a point within its tolerance, topmost first.
    fn hits(&self, axes_idx: usize, px: f32, py: f32, scene: &Scene) -> Vec<EventHit> {
        let axes = &scene.axes[axes_idx];
        if axes.pickers.is_empty() {
            return Vec::new();
        }
        let (lx, ly) = (px - axes.rect.x, py - axes.rect.y);
        axes.pick_candidates()
            .filter_map(|(artist, a, radius)| {
                let (index, _) = a.nearest(lx, ly, &axes.view, axes.rect.viewport(), radius)?;
                let (x, y) = a.point(index)?;
                Some(EventHit { artist, index, x, y })
            })
            .collect()
    }

    /// Wheel zoom anchored at the cursor. `delta` follows the browser convention
    /// (positive scrolls down / zooms out). Does nothing unless `PanZoom` is
    /// the active mode, or the position is outside every axes.
    ///
    /// Gated on the mode even though nothing conflicts with it, so that the
    /// wheel keeps scrolling the page when no tool (or box-zoom) is active:
    /// a plot that swallowed the wheel would trap a notebook's scroll.
    ///
    /// Returns `true` if the view changed and a redraw is needed.
    pub fn wheel(&mut self, px: f32, py: f32, delta: f32, scene: &mut Scene) -> bool {
        if self.mode != Some(InteractionMode::PanZoom) {
            return false;
        }
        let Some(idx) = scene.axes_at(px, py) else {
            return false;
        };
        let axes = &mut scene.axes[idx];
        let factor = (delta * self.zoom_rate).exp();
        let (lx, ly) = (px - axes.rect.x, py - axes.rect.y);
        axes.view.zoom_at_pixel(lx, ly, factor, axes.rect.viewport());
        true
    }

    /// The in-progress box-zoom selection rectangle, as
    /// `(axes, x, y, width, height)` in figure-absolute screen pixels, for a
    /// frontend to draw as a marquee overlay. `None` unless box-zoom is the
    /// active mode and a drag is under way.
    pub fn drag_rect(&self) -> Option<(usize, f32, f32, f32, f32)> {
        if self.mode != Some(InteractionMode::BoxZoom) {
            return None;
        }
        let drag = self.drag.as_ref()?;
        let (x, y, w, h) = rect_from(drag.start, drag.last);
        Some((drag.axes, x, y, w, h))
    }

    pub fn pick(&self, px: f32, py: f32, scene: &Scene) -> Option<PickHit> {
        let axes_idx = scene.axes_at(px, py)?;
        let axes = &scene.axes[axes_idx];
        let (lx, ly) = (px - axes.rect.x, py - axes.rect.y);
        let mut best: Option<PickHit> = None;
        // Scatter points win exact ties over line markers, as before the
        // draw list was unified, regardless of creation order.
        let scatters_first = axes
            .artists
            .iter()
            .filter(|(_, a)| matches!(a, Artist::Scatter(_)))
            .chain(axes.artists.iter().filter(|(_, a)| !matches!(a, Artist::Scatter(_))));
        for (id, artist) in scatters_first {
            let Some((index, distance_px)) =
                artist.nearest(lx, ly, &axes.view, axes.rect.viewport(), self.pick_radius_px)
            else {
                continue;
            };
            let Some((x, y)) = artist.point(index) else {
                continue;
            };
            if best.is_none_or(|b| distance_px < b.distance_px) {
                best = Some(PickHit {
                    axes: axes_idx,
                    artist: *id,
                    index,
                    x,
                    y,
                    distance_px,
                });
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ScatterSeries;
    use crate::view::{Rect, View2d};

    fn scene() -> Scene {
        let mut s = Scene::new();
        {
            let axes = s.primary_mut();
            axes.view = View2d::new(0.0, 2.0, 0.0, 2.0);
            axes.rect = Rect::new(0.0, 0.0, 100.0, 100.0);
            axes.push(ScatterSeries::new(
                vec![0.0, 1.0, 2.0],
                vec![0.0, 1.0, 2.0],
                4.0,
                [0.0; 4],
            ));
        }
        s
    }

    fn interaction() -> Interaction {
        Interaction::new()
    }

    #[test]
    fn drag_pans_the_view_in_pan_mode() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let before = s.primary().view;
        i.pointer_down(50.0, 50.0, &s);
        assert!(i.pointer_move(60.0, 50.0, &mut s));
        assert!(s.primary().view.x_min < before.x_min);
    }

    #[test]
    fn drag_does_nothing_without_a_mode() {
        let mut i = interaction();
        let mut s = scene();
        let before = s.primary().view;
        i.pointer_down(50.0, 50.0, &s);
        assert!(!i.pointer_move(60.0, 50.0, &mut s));
        assert_eq!(s.primary().view, before);
    }

    #[test]
    fn move_without_press_does_nothing() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let before = s.primary().view;
        assert!(!i.pointer_move(60.0, 50.0, &mut s));
        assert_eq!(s.primary().view, before);
    }

    #[test]
    fn pointer_down_outside_any_axes_does_not_start_a_drag() {
        let mut i = interaction();
        let s = scene();
        i.pointer_down(500.0, 500.0, &s);
        assert!(!i.is_dragging());
    }

    #[test]
    fn small_movement_still_counts_as_a_click() {
        let mut i = interaction();
        let mut s = scene();
        i.pointer_down(50.0, 50.0, &s);
        i.pointer_move(51.0, 50.0, &mut s);
        assert!(i.pointer_up(51.0, 50.0, &mut s));
    }

    #[test]
    fn dragging_suppresses_the_click() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        i.pointer_down(10.0, 10.0, &s);
        i.pointer_move(80.0, 10.0, &mut s);
        assert!(!i.pointer_up(80.0, 10.0, &mut s));
    }

    #[test]
    fn set_mode_cancels_an_in_progress_drag() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let s = scene();
        i.pointer_down(50.0, 50.0, &s);
        assert!(i.is_dragging());
        i.set_mode(Some(InteractionMode::BoxZoom));
        assert!(!i.is_dragging());
    }

    #[test]
    fn wheel_does_nothing_without_a_mode() {
        let mut i = interaction();
        let mut s = scene();
        let before = s.primary().view.width();
        assert!(!i.wheel(50.0, 50.0, 100.0, &mut s));
        assert_eq!(s.primary().view.width(), before);
    }

    #[test]
    fn wheel_does_nothing_in_box_zoom_mode() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::BoxZoom));
        let mut s = scene();
        let before = s.primary().view.width();
        // Left to the page, so scrolling a notebook past a plot still works.
        assert!(!i.wheel(50.0, 50.0, 100.0, &mut s));
        assert_eq!(s.primary().view.width(), before);
    }

    #[test]
    fn pan_zoom_mode_serves_both_gestures() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let (before_x, before_w) = {
            let v = &s.primary().view;
            (v.x_min, v.width())
        };

        i.pointer_down(50.0, 50.0, &s);
        assert!(i.pointer_move(70.0, 50.0, &mut s));
        i.pointer_up(70.0, 50.0, &mut s);
        assert!(s.primary().view.x_min < before_x);
        assert_eq!(s.primary().view.width(), before_w);

        // The same tool, without a mode switch in between.
        assert!(i.wheel(50.0, 50.0, -100.0, &mut s));
        assert!(s.primary().view.width() < before_w);
    }

    #[test]
    fn wheel_down_zooms_out() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let before = s.primary().view.width();
        assert!(i.wheel(50.0, 50.0, 100.0, &mut s));
        assert!(s.primary().view.width() > before);
    }

    #[test]
    fn box_zoom_sets_the_view_to_the_dragged_rectangle_on_release() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::BoxZoom));
        let mut s = scene();
        // Drag from the bottom-left quarter of the axes to its centre;
        // screen y increases downward while data y increases upward, so
        // the lower-left pixel corner maps to the lower data y.
        i.pointer_down(25.0, 75.0, &s);
        i.pointer_move(75.0, 25.0, &mut s);
        assert!(!i.pointer_up(75.0, 25.0, &mut s), "a real drag is not a click");
        assert_eq!((s.primary().view.x_min, s.primary().view.x_max), (0.5, 1.5));
        assert_eq!((s.primary().view.y_min, s.primary().view.y_max), (0.5, 1.5));
    }

    #[test]
    fn box_zoom_uses_the_actual_release_position_not_just_the_last_move() {
        // The browser can deliver a `pointerup` beyond the last
        // `pointermove` it dispatched; the applied rectangle must reflect
        // where the pointer was actually released.
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::BoxZoom));
        let mut s = scene();
        i.pointer_down(25.0, 75.0, &s);
        i.pointer_move(60.0, 40.0, &mut s);
        i.pointer_up(75.0, 25.0, &mut s);
        assert_eq!((s.primary().view.x_min, s.primary().view.x_max), (0.5, 1.5));
        assert_eq!((s.primary().view.y_min, s.primary().view.y_max), (0.5, 1.5));
    }

    #[test]
    fn box_zoom_ignores_a_near_degenerate_rectangle() {
        // A drag that is almost, but not exactly, axis-aligned must not
        // zoom to a sliver a fraction of a pixel tall.
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::BoxZoom));
        let mut s = scene();
        i.pointer_down(25.0, 50.0, &s);
        i.pointer_move(75.0, 50.5, &mut s);
        let before = s.primary().view;
        i.pointer_up(75.0, 50.5, &mut s);
        assert_eq!(s.primary().view, before);
    }

    #[test]
    fn box_zoom_ignores_a_click_without_a_drag() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::BoxZoom));
        let mut s = scene();
        let before = s.primary().view;
        i.pointer_down(50.0, 50.0, &s);
        assert!(i.pointer_up(50.0, 50.0, &mut s));
        assert_eq!(s.primary().view, before);
    }

    #[test]
    fn cancel_discards_the_drag_without_applying_a_box_zoom() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::BoxZoom));
        let mut s = scene();
        let before = s.primary().view;
        i.pointer_down(25.0, 75.0, &s);
        i.pointer_move(75.0, 25.0, &mut s);
        i.cancel(75.0, 25.0, &s);
        assert!(!i.is_dragging());
        assert_eq!(s.primary().view, before);
        // A subsequent `pointer_up` (e.g. a stray event) must be a no-op,
        // not reapply anything from the cancelled drag.
        assert!(!i.pointer_up(75.0, 25.0, &mut s));
        assert_eq!(s.primary().view, before);
    }

    #[test]
    fn box_zoom_drag_rect_is_reported_only_while_dragging_in_box_zoom_mode() {
        let mut i = interaction();
        let s = scene();
        assert!(i.drag_rect().is_none());
        i.set_mode(Some(InteractionMode::BoxZoom));
        i.pointer_down(25.0, 75.0, &s);
        let (axes, x, y, w, h) = i.drag_rect().expect("dragging in box-zoom mode");
        assert_eq!(axes, 0);
        assert_eq!((x, y, w, h), (25.0, 75.0, 0.0, 0.0));
        let mut s2 = scene();
        i.pointer_move(75.0, 25.0, &mut s2);
        let (_, x, y, w, h) = i.drag_rect().expect("still dragging");
        assert_eq!((x, y, w, h), (25.0, 25.0, 50.0, 50.0));
    }

    #[test]
    fn pan_mode_does_not_report_a_drag_rect() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let s = scene();
        i.pointer_down(25.0, 75.0, &s);
        assert!(i.drag_rect().is_none());
    }

    #[test]
    fn wheel_up_zooms_in() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let before = s.primary().view.width();
        assert!(i.wheel(50.0, 50.0, -100.0, &mut s));
        assert!(s.primary().view.width() < before);
    }

    #[test]
    fn pick_reports_the_data_coordinates() {
        let i = interaction();
        let s = scene();
        let hit = i.pick(50.0, 50.0, &s).expect("centre point should be hit");
        assert_eq!(hit.axes, 0);
        assert_eq!(hit.index, 1);
        assert_eq!((hit.x, hit.y), (1.0, 1.0));
    }

    #[test]
    fn pick_misses_empty_space() {
        let i = interaction();
        let s = scene();
        assert!(i.pick(25.0, 75.0, &s).is_none());
    }

    #[test]
    fn pick_outside_any_axes_is_none() {
        let i = interaction();
        let s = scene();
        assert!(i.pick(500.0, 500.0, &s).is_none());
    }

    #[test]
    fn pick_finds_a_line_marker_when_no_scatter_point_is_closer() {
        use crate::scene::{LineSeries, Marker, MarkerStyle};
        let mut s = Scene::new();
        {
            let axes = s.primary_mut();
            axes.view = View2d::new(0.0, 2.0, 0.0, 2.0);
            axes.rect = Rect::new(0.0, 0.0, 100.0, 100.0);
            axes.push(LineSeries {
                errors: None,
                masked: None,
                x: vec![1.0],
                y: vec![1.0],
                color: [0.0; 4],
                line: None,
                marker: Some(Marker {
                    style: MarkerStyle::Circle,
                    size: 6.0,
                }),
            });
        }
        let i = interaction();
        let hit = i.pick(50.0, 50.0, &s).expect("centre marker should be hit");
        assert_eq!(hit.axes, 0);
        assert_eq!(hit.artist, ArtistId(0));
        assert_eq!((hit.x, hit.y), (1.0, 1.0));
    }

    #[test]
    fn scatter_wins_an_exact_tie_over_a_line_marker_whatever_the_creation_order() {
        use crate::scene::{LineSeries, Marker, MarkerStyle};
        let mut s = Scene::new();
        let axes = s.primary_mut();
        axes.view = View2d::new(0.0, 2.0, 0.0, 2.0);
        axes.rect = Rect::new(0.0, 0.0, 100.0, 100.0);
        axes.push(LineSeries {
            errors: None,
            masked: None,
            x: vec![1.0],
            y: vec![1.0],
            color: [0.0; 4],
            line: None,
            marker: Some(Marker { style: MarkerStyle::Circle, size: 6.0 }),
        });
        let scatter = axes.push(ScatterSeries::new(vec![1.0], vec![1.0], 4.0, [0.0; 4]));
        let hit = interaction().pick(50.0, 50.0, &s).unwrap();
        assert_eq!(hit.artist, scatter);
    }

    fn input(px: f32, py: f32, button: Button, time_ms: f64) -> PointerInput {
        PointerInput { px, py, button, modifiers: Modifiers::default(), time_ms }
    }

    fn pickable_scene() -> (Scene, ArtistId) {
        let mut s = scene();
        let id = s.primary().artists[0].0;
        s.primary_mut().set_picker(id, Some(crate::axes::Picker::Auto));
        (s, id)
    }

    #[test]
    fn press_and_release_report_axes_data_button_and_click() {
        let mut i = interaction();
        let mut s = scene();
        let press = i.press(input(50.0, 50.0, Button::Right, 0.0), &s).unwrap();
        assert_eq!(press.kind, EventKind::Press);
        assert_eq!(press.button, Some(Button::Right));
        assert_eq!(press.axes, Some(0));
        assert_eq!(press.data, Some((1.0, 1.0)));
        assert!(press.hits.is_empty());
        let kinds: Vec<_> = i
            .release(input(50.0, 50.0, Button::Right, 10.0), &mut s)
            .iter()
            .map(|e| e.kind)
            .collect();
        assert_eq!(kinds, [EventKind::Release, EventKind::Click]);
    }

    #[test]
    fn a_drag_releases_without_a_click() {
        let mut i = interaction();
        let mut s = scene();
        i.press(input(50.0, 50.0, Button::Middle, 0.0), &s);
        i.pointer_move(70.0, 50.0, &mut s);
        let kinds: Vec<_> = i
            .release(input(70.0, 50.0, Button::Middle, 10.0), &mut s)
            .iter()
            .map(|e| e.kind)
            .collect();
        assert_eq!(kinds, [EventKind::Release]);
    }

    #[test]
    fn margins_have_no_axes_or_data() {
        let mut i = interaction();
        let s = scene();
        let e = i.press(input(500.0, 500.0, Button::Left, 0.0), &s).unwrap();
        assert_eq!((e.axes, e.data), (None, None));
    }

    #[test]
    fn the_active_tool_claims_the_left_button_only() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        assert!(i.press(input(50.0, 50.0, Button::Left, 0.0), &s).is_none());
        assert!(i.release(input(50.0, 50.0, Button::Left, 5.0), &mut s).is_empty());
        let right = i.press(input(50.0, 50.0, Button::Right, 10.0), &s);
        assert!(right.is_some());
        assert_eq!(i.release(input(50.0, 50.0, Button::Right, 15.0), &mut s).len(), 2);
    }

    #[test]
    fn a_middle_press_does_not_disturb_a_tool_drag() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let before = s.primary().view;
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        i.press(input(50.0, 50.0, Button::Middle, 1.0), &s);
        i.release(input(50.0, 50.0, Button::Middle, 2.0), &mut s);
        assert!(i.pointer_move(60.0, 50.0, &mut s));
        assert_ne!(s.primary().view, before);
    }

    #[test]
    fn quick_presses_in_place_count_up_and_slow_or_moved_ones_reset() {
        let mut i = interaction();
        let s = scene();
        let clicks = |i: &mut Interaction, px, t| i.press(input(px, 50.0, Button::Left, t), &s).unwrap().clicks;
        assert_eq!(clicks(&mut i, 50.0, 0.0), 1);
        assert_eq!(clicks(&mut i, 51.0, 100.0), 2);
        assert_eq!(clicks(&mut i, 51.0, 200.0), 3);
        assert_eq!(clicks(&mut i, 51.0, 900.0), 1);
        assert_eq!(clicks(&mut i, 80.0, 950.0), 1);
    }

    #[test]
    fn the_release_carries_its_presses_click_count() {
        let mut i = interaction();
        let mut s = scene();
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        i.release(input(50.0, 50.0, Button::Left, 10.0), &mut s);
        i.press(input(50.0, 50.0, Button::Left, 100.0), &s);
        let e = i.release(input(50.0, 50.0, Button::Left, 110.0), &mut s);
        assert!(e.iter().all(|e| e.clicks == 2));
    }

    #[test]
    fn only_pickable_artists_are_hit_topmost_first() {
        let (mut s, id) = pickable_scene();
        let top = s.primary_mut().push(ScatterSeries::new(vec![1.0], vec![1.0], 4.0, [0.0; 4]));
        let mut i = interaction();
        // The top artist is not pickable, so it neither hits nor blocks.
        let e = i.press(input(50.0, 50.0, Button::Left, 0.0), &s).unwrap();
        assert_eq!(e.hits.iter().map(|h| h.artist).collect::<Vec<_>>(), [id]);
        s.primary_mut().set_picker(top, Some(crate::axes::Picker::Radius(2.0)));
        let e = i.press(input(50.0, 50.0, Button::Left, 1000.0), &s).unwrap();
        assert_eq!(e.hits.iter().map(|h| h.artist).collect::<Vec<_>>(), [top, id]);
        assert_eq!(e.hits[0].index, 0);
        assert_eq!((e.hits[0].x, e.hits[0].y), (1.0, 1.0));
        // Far from every point: nothing.
        let e = i.press(input(25.0, 75.0, Button::Left, 2000.0), &s).unwrap();
        assert!(e.hits.is_empty());
    }

    #[test]
    fn any_release_ends_a_tool_drag() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        assert!(i.is_dragging());
        i.release(input(50.0, 50.0, Button::Right, 5.0), &mut s);
        assert!(!i.is_dragging());
    }

    #[test]
    fn no_pickers_means_no_hits_and_no_work() {
        let s = scene();
        assert!(interaction().hits(0, 50.0, 50.0, &s).is_empty());
    }

    fn two_axes() -> Scene {
        let mut s = Scene::grid(1, 2);
        s.axes[0].rect = Rect::new(0.0, 0.0, 100.0, 100.0);
        s.axes[1].rect = Rect::new(100.0, 0.0, 100.0, 100.0);
        s
    }

    fn kinds(e: &[PointerEvent]) -> Vec<(EventKind, Option<usize>)> {
        e.iter().map(|e| (e.kind, e.axes)).collect()
    }

    #[test]
    fn hover_reports_enter_move_and_leave_on_crossing_axes() {
        let mut i = interaction();
        let s = two_axes();
        let m = Modifiers::default();
        assert_eq!(
            kinds(&i.hover(50.0, 50.0, m, &s)),
            [(EventKind::Enter, Some(0)), (EventKind::Move, Some(0))]
        );
        assert_eq!(kinds(&i.hover(60.0, 50.0, m, &s)), [(EventKind::Move, Some(0))]);
        assert_eq!(
            kinds(&i.hover(150.0, 50.0, m, &s)),
            [(EventKind::Leave, Some(0)), (EventKind::Enter, Some(1)), (EventKind::Move, Some(1))]
        );
        // Into the margin: leaves, and the move is axes-less.
        assert_eq!(
            kinds(&i.hover(150.0, 500.0, m, &s)),
            [(EventKind::Leave, Some(1)), (EventKind::Move, None)]
        );
    }

    #[test]
    fn move_and_leave_carry_no_button_and_leave_extrapolates_data() {
        let mut i = interaction();
        let s = scene();
        i.hover(50.0, 50.0, Modifiers::default(), &s);
        let e = i.hover(150.0, 50.0, Modifiers::default(), &s);
        assert!(e.iter().all(|e| e.button.is_none() && e.clicks == 0 && e.hits.is_empty()));
        assert_eq!(e[0].kind, EventKind::Leave);
        assert_eq!(e[0].data, Some((3.0, 1.0)));
    }

    #[test]
    fn a_tool_drag_silences_hover_then_catches_up() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = two_axes();
        let m = Modifiers::default();
        i.hover(50.0, 50.0, m, &s);
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        assert!(i.hover(150.0, 50.0, m, &s).is_empty());
        i.release(input(150.0, 50.0, Button::Left, 5.0), &mut s);
        assert_eq!(
            kinds(&i.hover(151.0, 50.0, m, &s)),
            [(EventKind::Leave, Some(0)), (EventKind::Enter, Some(1)), (EventKind::Move, Some(1))]
        );
    }

    #[test]
    fn hover_continues_while_a_middle_button_is_held_with_a_tool_active() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let s = scene();
        i.press(input(50.0, 50.0, Button::Middle, 0.0), &s);
        assert!(!i.hover(60.0, 50.0, Modifiers::default(), &s).is_empty());
    }

    #[test]
    fn leaving_the_canvas_leaves_the_axes_once() {
        let mut i = interaction();
        let s = scene();
        i.hover(50.0, 50.0, Modifiers::default(), &s);
        let e = i.leave_canvas(-5.0, 50.0, Modifiers::default(), &s).unwrap();
        assert_eq!((e.kind, e.axes), (EventKind::Leave, Some(0)));
        assert!(i.leave_canvas(-5.0, 50.0, Modifiers::default(), &s).is_none());
    }

    #[test]
    fn pan_zoom_claims_the_wheel_over_axes_only() {
        let mut i = interaction();
        i.set_mode(Some(InteractionMode::PanZoom));
        let mut s = scene();
        let before = s.primary().view;
        let (claimed, e) = i.scroll(50.0, 50.0, (0.0, 100.0), Modifiers::default(), true, &mut s);
        assert!(claimed && e.is_none());
        assert_ne!(s.primary().view, before);
        let (claimed, e) = i.scroll(500.0, 500.0, (0.0, 100.0), Modifiers::default(), true, &mut s);
        assert!(!claimed);
        let e = e.unwrap();
        assert_eq!((e.kind, e.axes, e.scroll), (EventKind::Scroll, None, (0.0, 100.0)));
    }

    #[test]
    fn scroll_is_reported_when_no_tool_or_box_zoom_is_active() {
        let mut s = scene();
        let before = s.primary().view;
        for mode in [None, Some(InteractionMode::BoxZoom)] {
            let mut i = interaction();
            i.set_mode(mode);
            let (claimed, e) = i.scroll(50.0, 50.0, (3.0, -40.0), Modifiers::default(), true, &mut s);
            let e = e.unwrap();
            assert!(!claimed);
            assert_eq!((e.axes, e.data, e.scroll), (Some(0), Some((1.0, 1.0)), (3.0, -40.0)));
            assert_eq!(s.primary().view, before);
        }
    }

    #[test]
    fn nothing_is_built_when_scroll_is_not_wanted() {
        let mut s = scene();
        let (claimed, e) = interaction().scroll(50.0, 50.0, (0.0, 1.0), Modifiers::default(), false, &mut s);
        assert!(!claimed && e.is_none());
    }

    #[test]
    fn clearing_state_forgets_gestures_and_hover_but_not_a_tool_drag() {
        let mut i = interaction();
        let mut s = scene();
        i.hover(50.0, 50.0, Modifiers::default(), &s);
        i.press(input(50.0, 50.0, Button::Right, 0.0), &s);
        i.clear_gesture();
        i.clear_hover();
        assert!(i.release(input(50.0, 50.0, Button::Right, 1.0), &mut s).is_empty());
        assert_eq!(i.hover(50.0, 50.0, Modifiers::default(), &s)[0].kind, EventKind::Enter);
        i.set_mode(Some(InteractionMode::PanZoom));
        i.press(input(50.0, 50.0, Button::Left, 2.0), &s);
        i.clear_gesture();
        assert!(i.is_dragging());
    }

    #[test]
    fn hover_reports_hits_on_move_and_enter_but_not_leave() {
        let mut i = interaction();
        let (s, id) = pickable_scene();
        let first = i.hover(50.0, 50.0, Modifiers::default(), &s);
        let kinds: Vec<_> = first.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, [EventKind::Enter, EventKind::Move]);
        for e in &first {
            assert_eq!(e.hits.first().map(|h| h.artist), Some(id));
        }
        let leave = i.leave_canvas(50.0, 50.0, Modifiers::default(), &s).unwrap();
        assert!(leave.hits.is_empty());
    }

    #[test]
    fn a_key_carries_the_pointer_position_and_hits() {
        let i = interaction();
        let (s, id) = pickable_scene();
        let e = i.key(true, "d".into(), 50.0, 50.0, true, Modifiers::default(), &s);
        assert_eq!((e.kind, e.key.as_deref(), e.axes), (EventKind::KeyPress, Some("d"), Some(0)));
        assert_eq!(e.hits.first().map(|h| h.artist), Some(id));
        let away = i.key(false, "d".into(), 50.0, 50.0, false, Modifiers::default(), &s);
        assert_eq!((away.kind, away.axes), (EventKind::KeyRelease, None));
        assert!(away.hits.is_empty() && away.data.is_none());
    }

    fn draggable_scene() -> (Scene, ArtistId) {
        let (mut s, id) = pickable_scene();
        s.primary_mut().set_draggable(id, true);
        (s, id)
    }

    fn event_kinds(events: &[PointerEvent]) -> Vec<EventKind> {
        events.iter().map(|e| e.kind).collect()
    }

    #[test]
    fn dragging_a_point_moves_it_in_the_scene_and_reports_it() {
        let mut i = interaction();
        let (mut s, id) = draggable_scene();
        let held = i.press(input(50.0, 50.0, Button::Left, 0.0), &s).unwrap().hits[0];
        let before = s.primary().artist(id).unwrap().point(held.index).unwrap();
        assert!(i.drag_points(51.0, 50.0, Modifiers::default(), &mut s).is_empty());
        let moved = i.drag_points(70.0, 60.0, Modifiers::default(), &mut s);
        assert_eq!(event_kinds(&moved), [EventKind::DragStart, EventKind::Drag]);
        let after = s.primary().artist(id).unwrap().point(held.index).unwrap();
        assert!(after.0 > before.0 && after.1 < before.1);
        let hit = moved[1].hits[0];
        assert_eq!((hit.index, hit.x, hit.y), (held.index, after.0, after.1));
        let again = i.drag_points(70.0, 60.0, Modifiers::default(), &mut s);
        assert_eq!(event_kinds(&again), [EventKind::Drag]);
        assert!(i.hover(70.0, 60.0, Modifiers::default(), &s).is_empty());
        let end = i.release(input(70.0, 60.0, Button::Left, 5.0), &mut s);
        assert_eq!(event_kinds(&end), [EventKind::DragEnd, EventKind::Release]);
        assert!(!i.has_point_drag());
    }

    #[test]
    fn a_point_grabbed_off_centre_does_not_jump_to_the_pointer() {
        let mut i = interaction();
        let (mut s, id) = draggable_scene();
        let held = i.press(input(52.0, 51.0, Button::Left, 0.0), &s).unwrap().hits[0];
        let before = s.primary().artist(id).unwrap().point(held.index).unwrap();
        i.drag_points(52.0, 71.0, Modifiers::default(), &mut s);
        let after = s.primary().artist(id).unwrap().point(held.index).unwrap();
        assert_eq!(after.0, before.0);
    }

    #[test]
    fn a_click_on_a_draggable_point_stays_a_click() {
        let mut i = interaction();
        let (mut s, id) = draggable_scene();
        let held = i.press(input(50.0, 50.0, Button::Left, 0.0), &s).unwrap().hits[0];
        let before = s.primary().artist(id).unwrap().point(held.index);
        assert!(i.drag_points(51.0, 51.0, Modifiers::default(), &mut s).is_empty());
        let end = i.release(input(51.0, 51.0, Button::Left, 5.0), &mut s);
        assert_eq!(event_kinds(&end), [EventKind::Release, EventKind::Click]);
        assert_eq!(s.primary().artist(id).unwrap().point(held.index), before);
    }

    #[test]
    fn a_tool_or_another_button_never_grabs_a_point() {
        let mut i = interaction();
        let (s, _) = draggable_scene();
        i.press(input(50.0, 50.0, Button::Right, 0.0), &s);
        assert!(!i.has_point_drag());
        i.set_mode(Some(InteractionMode::PanZoom));
        i.press(input(50.0, 50.0, Button::Left, 1.0), &s);
        assert!(!i.has_point_drag());
    }

    #[test]
    fn cancelling_a_point_drag_ends_it_where_the_point_is() {
        let mut i = interaction();
        let (mut s, _) = draggable_scene();
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        i.drag_points(70.0, 60.0, Modifiers::default(), &mut s);
        let end = i.cancel(70.0, 60.0, &s).unwrap();
        assert_eq!(end.kind, EventKind::DragEnd);
        assert!(!i.has_point_drag());
        i.press(input(50.0, 50.0, Button::Left, 9.0), &s);
        assert!(i.cancel(50.0, 50.0, &s).is_none());
    }

    #[test]
    fn any_button_release_lets_go_of_a_held_point() {
        let mut i = interaction();
        let (mut s, _) = draggable_scene();
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        i.drag_points(70.0, 60.0, Modifiers::default(), &mut s);
        let end = i.release(input(70.0, 60.0, Button::Right, 5.0), &mut s);
        assert_eq!(end[0].kind, EventKind::DragEnd);
        assert!(!i.has_point_drag());
    }

    #[test]
    fn stopping_a_drag_is_limited_to_its_artist() {
        let mut i = interaction();
        let (mut s, id) = draggable_scene();
        i.press(input(50.0, 50.0, Button::Left, 0.0), &s);
        i.drag_points(70.0, 60.0, Modifiers::default(), &mut s);
        assert!(i.stop_point_drag(Some(ArtistId(id.0 + 1)), &s).is_none());
        assert!(i.has_point_drag());
        let end = i.stop_point_drag(Some(id), &s).unwrap();
        assert_eq!((end.kind, end.px, end.py), (EventKind::DragEnd, 70.0, 60.0));
        assert!(!i.has_point_drag());
    }
}
