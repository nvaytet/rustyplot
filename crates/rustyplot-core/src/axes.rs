//! An `Axes2d` is one viewport within a figure: its own data view, its own
//! draw list, its own decorations. The figure is a grid of these from the
//! start (see `AGENTS.md`), so adding a second subplot later is just a bigger
//! grid, not a rewrite of the plot area.

use crate::artist::{Artist, ArtistId};
use crate::colorbar::{BarDecor, BarPlacement, Colorbar, Side};
use crate::image::{Colormap, ImageSeries};
use crate::scene::{LineSeries, ScatterSeries};
use crate::ticks::nice_ticks;
use crate::view::{Rect, View2d};

/// Pixels added to a marker's radius by [`Picker::Auto`].
const AUTO_PICK_SLACK_PX: f32 = 3.0;

/// Target number of ticks per axis; `nice_ticks` may return a couple more or
/// fewer to keep round numbers.
pub const TARGET_TICK_COUNT: usize = 5;

// Heuristic text metrics used to size margins before a single glyph is drawn.
// `rustyplot-core` has no font, so this is a deliberate approximation (see
// AGENTS.md's dependency-free constraint on this crate); the render crate
// draws at these same sizes so the estimate and the reality stay close.
pub const TICK_FONT_SIZE: f32 = 11.0;
pub const AXIS_LABEL_FONT_SIZE: f32 = 13.0;
pub const TITLE_FONT_SIZE: f32 = 15.0;
const CHAR_WIDTH_FACTOR: f32 = 0.62;
const LINE_HEIGHT_FACTOR: f32 = 1.3;
/// Smallest plot extent, in pixels, a colorbar may leave its axes.
const MIN_PLOT_EXTENT: f32 = 40.0;
pub(crate) const TICK_LENGTH: f32 = 4.0;
pub(crate) const TICK_LABEL_GAP: f32 = 3.0;
const FIGURE_PADDING: f32 = 8.0;

/// Tick labels reserve at least this many characters of width, so the plot
/// area does not shift sideways as zooming changes the label format (`0.0001`
/// versus `2e-5`) or length. Labels longer than this still grow the margin.
const MIN_TICK_LABEL_CHARS: usize = 8;

fn min_label_width() -> f32 {
    MIN_TICK_LABEL_CHARS as f32 * TICK_FONT_SIZE * CHAR_WIDTH_FACTOR
}

pub(crate) fn text_width(text: &str, font_size: f32) -> f32 {
    text.chars().count() as f32 * font_size * CHAR_WIDTH_FACTOR
}

pub(crate) fn line_height(font_size: f32) -> f32 {
    font_size * LINE_HEIGHT_FACTOR
}

/// One subplot: a data view, the artists drawn into it, and its decorations.
#[derive(Clone, Debug, PartialEq)]
pub struct Axes2d {
    pub view: View2d,
    /// The draw list, in draw order. Mutate through [`Axes2d::push`],
    /// [`Axes2d::set_artist`] and [`Axes2d::remove_artist`].
    pub artists: Vec<(ArtistId, Artist)>,
    /// The next id [`Axes2d::push`] will hand out; only ever grows.
    pub next_id: u32,
    pub title: String,
    pub xlabel: String,
    pub ylabel: String,
    /// Pixel rect of the plot area (inside the spines), set by [`Axes2d::layout`].
    pub rect: Rect,
    /// Colorbars attached to this axes. Ids share the artists' id space, but
    /// a colorbar is not in the draw list: it lives outside the plot area.
    /// Mutate through [`Axes2d::set_colorbar`] and [`Axes2d::remove_colorbar`].
    pub colorbars: Vec<(ArtistId, Colorbar)>,
    /// Where each drawable colorbar sits, set by [`Axes2d::layout`].
    pub bars: Vec<BarPlacement>,
    /// Artists that mouse events should hit-test; the rest never appear in
    /// an event's hits. Mutate through [`Axes2d::set_picker`].
    pub pickers: Vec<(ArtistId, Picker)>,
    /// Artists whose points the left button can drag. They must also be in
    /// `pickers` to be found. Mutate through [`Axes2d::set_draggable`].
    pub draggables: Vec<ArtistId>,
}

/// How close to a point, in pixels, a pointer must be to hit its artist.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Picker {
    /// The marker radius plus a few pixels of slack.
    Auto,
    Radius(f32),
}

impl Default for Axes2d {
    fn default() -> Self {
        Self {
            view: View2d::default(),
            artists: Vec::new(),
            next_id: 0,
            title: String::new(),
            xlabel: String::new(),
            ylabel: String::new(),
            rect: Rect::default(),
            colorbars: Vec::new(),
            bars: Vec::new(),
            pickers: Vec::new(),
            draggables: Vec::new(),
        }
    }
}

impl Axes2d {
    /// Append an artist under a fresh id.
    pub fn push(&mut self, artist: impl Into<Artist>) -> ArtistId {
        let id = ArtistId(self.next_id);
        self.next_id += 1;
        self.artists.push((id, artist.into()));
        id
    }

    /// Insert `artist` under `id`, replacing the previous artist with that id
    /// in place (keeping its draw order) or appending if the id is new.
    /// Returns `true` if the id was new.
    pub fn set_artist(&mut self, id: ArtistId, artist: impl Into<Artist>) -> bool {
        self.next_id = self.next_id.max(id.0 + 1);
        let artist = artist.into();
        let is_new = match self.artists.iter_mut().find(|(i, _)| *i == id) {
            Some((_, slot)) => {
                *slot = artist;
                false
            }
            None => {
                self.artists.push((id, artist));
                true
            }
        };
        self.refresh_colorbars_of(id);
        is_new
    }

    /// Attach a colorbar under `id`, or replace the one with that id.
    pub fn set_colorbar(&mut self, id: ArtistId, bar: Colorbar) {
        self.next_id = self.next_id.max(id.0 + 1);
        match self.colorbars.iter_mut().find(|(i, _)| *i == id) {
            Some((_, slot)) => *slot = bar,
            None => self.colorbars.push((id, bar)),
        }
        self.refresh_colorbars();
    }

    /// Remove a colorbar, returning whether it existed.
    pub fn remove_colorbar(&mut self, id: ArtistId) -> bool {
        let before = self.colorbars.len();
        self.colorbars.retain(|(i, _)| *i != id);
        self.colorbars.len() != before
    }

    /// Re-read colormap and limits from each colorbar's source. Done by
    /// [`Axes2d::set_artist`] and [`Axes2d::set_colorbar`]; call it after
    /// changing an image or heatmap through [`Axes2d::artist_mut`].
    pub fn refresh_colorbars(&mut self) {
        for k in 0..self.colorbars.len() {
            let source = self.colorbars[k].1.source;
            self.refresh_colorbar(k, source);
        }
    }

    fn refresh_colorbars_of(&mut self, source: ArtistId) {
        for k in 0..self.colorbars.len() {
            if self.colorbars[k].1.source == source {
                self.refresh_colorbar(k, source);
            }
        }
    }

    fn refresh_colorbar(&mut self, k: usize, source: ArtistId) {
        if let Some((clim, cmap)) = self.colour_scale(source) {
            let bar = &mut self.colorbars[k].1;
            bar.clim = clim;
            bar.cmap = cmap;
        }
    }

    /// The `(clim, colormap)` an artist maps its values through, or `None`
    /// when it has none: not a grid, or a scatter coloured directly. This
    /// scans the data for an unset limit, so layout uses [`Self::has_colour_scale`].
    pub fn colour_scale(&self, id: ArtistId) -> Option<((f32, f32), Colormap)> {
        match self.artist(id)? {
            Artist::Image(i) => Some((i.clim(), i.cmap)),
            Artist::Heatmap(h) => Some((h.clim(), h.cmap)),
            Artist::Scatter(s) => s.clim().map(|c| (c, s.cmap)),
            _ => None,
        }
    }

    /// Whether `id` has a colour scale, without computing it.
    pub fn has_colour_scale(&self, id: ArtistId) -> bool {
        match self.artist(id) {
            Some(Artist::Image(_) | Artist::Heatmap(_)) => true,
            Some(Artist::Scatter(s)) => s.values.is_some(),
            _ => false,
        }
    }

    pub fn artist(&self, id: ArtistId) -> Option<&Artist> {
        self.artists.iter().find(|(i, _)| *i == id).map(|(_, a)| a)
    }

    pub fn artist_mut(&mut self, id: ArtistId) -> Option<&mut Artist> {
        self.artists
            .iter_mut()
            .find(|(i, _)| *i == id)
            .map(|(_, a)| a)
    }

    /// Remove an artist, returning whether it existed.
    pub fn remove_artist(&mut self, id: ArtistId) -> bool {
        let before = self.artists.len();
        self.artists.retain(|(i, _)| *i != id);
        self.pickers.retain(|(i, _)| *i != id);
        self.draggables.retain(|i| *i != id);
        self.artists.len() != before
    }

    /// Make an artist hit-testable by mouse events, or (`None`) stop it being.
    pub fn set_picker(&mut self, id: ArtistId, picker: Option<Picker>) {
        self.pickers.retain(|(i, _)| *i != id);
        if let Some(p) = picker {
            self.pickers.push((id, p));
        }
    }

    /// Let the left button drag this artist's points, or (`false`) stop it.
    pub fn set_draggable(&mut self, id: ArtistId, draggable: bool) {
        self.draggables.retain(|i| *i != id);
        if draggable {
            self.draggables.push(id);
        }
    }

    /// Pickable artists, topmost (drawn last) first, with their tolerance in
    /// pixels. Artists without points to hit are skipped.
    pub fn pick_candidates(&self) -> impl Iterator<Item = (ArtistId, &Artist, f32)> {
        self.artists.iter().rev().filter_map(|(id, a)| {
            let (_, p) = self.pickers.iter().find(|(i, _)| i == id)?;
            let r = match *p {
                Picker::Radius(r) => r,
                Picker::Auto => a.marker_radius() + AUTO_PICK_SLACK_PX,
            };
            Some((*id, a, r))
        })
    }

    pub fn scatters(&self) -> impl Iterator<Item = &ScatterSeries> {
        self.artists.iter().filter_map(|(_, a)| match a {
            Artist::Scatter(s) => Some(s),
            _ => None,
        })
    }

    pub fn lines(&self) -> impl Iterator<Item = &LineSeries> {
        self.artists.iter().filter_map(|(_, a)| match a {
            Artist::Line(l) => Some(l),
            _ => None,
        })
    }

    pub fn images(&self) -> impl Iterator<Item = (ArtistId, &ImageSeries)> {
        self.artists.iter().filter_map(|(id, a)| match a {
            Artist::Image(i) => Some((*id, i)),
            _ => None,
        })
    }

    pub fn point_count(&self) -> usize {
        self.artists.iter().map(|(_, a)| a.point_count()).sum()
    }

    /// Fit the view to every artist in this axes. Leaves the view alone when
    /// there are no points at all; an axis with points but no finite value
    /// falls back to `0..1`.
    pub fn autoscale(&mut self, margin: f32) {
        if self.point_count() == 0 {
            return;
        }
        let mut x: Option<(f32, f32)> = None;
        let mut y: Option<(f32, f32)> = None;
        let merge = |acc: &mut Option<(f32, f32)>, r: Option<(f32, f32)>| {
            if let Some((lo, hi)) = r {
                *acc = Some(acc.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
            }
        };
        for (_, a) in &self.artists {
            let (bx, by) = a.bounds();
            merge(&mut x, bx);
            merge(&mut y, by);
        }
        let (x0, x1) = x.unwrap_or((0.0, 1.0));
        let (y0, y1) = y.unwrap_or((0.0, 1.0));

        // A grid edge is "sticky": padding there would show a blank strip
        // around a picture that should fill the axes. Only edges that a grid
        // defines are held; padding stays on edges set by other artists.
        let mut sticky = [false; 4];
        for ((ix0, ix1), (iy0, iy1)) in self.artists.iter().filter_map(|(_, a)| a.fill_bounds()) {
            sticky[0] |= ix0 == x0;
            sticky[1] |= ix1 == x1;
            sticky[2] |= iy0 == y0;
            sticky[3] |= iy1 == y1;
        }
        let (px, py) = ((x1 - x0) * margin, (y1 - y0) * margin);
        let pad = |held: bool, p: f32| if held { 0.0 } else { p };
        self.view = View2d::new(
            x0 - pad(sticky[0], px),
            x1 + pad(sticky[1], px),
            y0 - pad(sticky[2], py),
            y1 + pad(sticky[3], py),
        );
    }

    /// X tick positions and labels for the current view.
    pub fn xticks(&self) -> (Vec<f32>, Vec<String>) {
        axis_ticks(self.view.x_min, self.view.x_max)
    }

    /// Y tick positions and labels for the current view.
    pub fn yticks(&self) -> (Vec<f32>, Vec<String>) {
        axis_ticks(self.view.y_min, self.view.y_max)
    }

    /// Width reserved for the y tick labels: the widest current label, but
    /// never less than a fixed floor. The renderer positions the rotated
    /// y-axis label from this too, so both stay put while the labels change.
    pub fn ytick_column_width(&self) -> f32 {
        let (_, ylabels) = self.yticks();
        ylabels
            .iter()
            .map(|s| text_width(s, TICK_FONT_SIZE))
            .fold(min_label_width(), f32::max)
    }

    /// Margins this axes needs around its plot area, given its own decorations.
    ///
    /// `ylabel` runs vertically alongside the y axis, as matplotlib's does.
    /// `rustyplot-render` achieves this by shaping it into a small offscreen
    /// texture (glyphon has no rotated-text primitive) and drawing that
    /// texture as a quad rotated 90°; here we only need its *thickness*
    /// (one line height) to reserve room for it in the left margin, since
    /// rotation swaps width and height.
    fn margins(&self) -> (f32, f32, f32, f32) {
        let (_, xlabels) = self.xticks();
        let max_ylabel_width = self.ytick_column_width();
        let max_xlabel_width = xlabels
            .iter()
            .map(|s| text_width(s, TICK_FONT_SIZE))
            .fold(min_label_width(), f32::max);

        let left = FIGURE_PADDING
            + if self.ylabel.is_empty() {
                0.0
            } else {
                line_height(AXIS_LABEL_FONT_SIZE) + TICK_LABEL_GAP
            }
            + max_ylabel_width
            + TICK_LABEL_GAP
            + TICK_LENGTH;

        let bottom = FIGURE_PADDING
            + if self.xlabel.is_empty() {
                0.0
            } else {
                line_height(AXIS_LABEL_FONT_SIZE) + TICK_LABEL_GAP
            }
            + line_height(TICK_FONT_SIZE)
            + TICK_LABEL_GAP
            + TICK_LENGTH;

        let top = FIGURE_PADDING
            + if self.title.is_empty() {
                0.0
            } else {
                line_height(TITLE_FONT_SIZE)
            };

        // The last x tick label can overhang the plot area; give it room not
        // to be clipped.
        let right = FIGURE_PADDING + max_xlabel_width / 2.0;

        (left, right, top, bottom)
    }

    /// Compute `self.rect` from `cell`, the pixel rect this axes owns within
    /// the figure grid, reserving space for ticks and labels.
    ///
    /// Colorbars stack outside the axes' own decorations, each reserving
    /// `pad + width + ticks + label` on its side. A width given as a fraction
    /// of the plot rect depends on the rect it shrinks, which is solved for.
    pub fn layout(&mut self, cell: Rect) {
        let (l, r, t, b) = self.margins();
        let mut drawable: Vec<(ArtistId, &Colorbar, BarDecor)> = self
            .colorbars
            .iter()
            .filter(|(_, c)| self.has_colour_scale(c.source))
            .map(|(id, c)| (*id, c, BarDecor::measure(c)))
            .collect();

        // A bar that would squeeze the plot below `MIN_PLOT_EXTENT` is left out
        // (the newest first) rather than spilling into a neighbouring cell.
        let (left, right, top, bottom) = loop {
            let stack = |side: Side, across: f32| -> f32 {
                drawable
                    .iter()
                    .filter(|(_, c, _)| c.side == side)
                    .map(|(_, c, d)| c.pad + c.thickness.resolve(across) + d.total)
                    .sum()
            };
            let has = |side: Side| drawable.iter().any(|(_, c, _)| c.side == side);
            // Right margin keeps room for the last x tick label's overhang.
            let right_margin = |w: f32| {
                if has(Side::Right) {
                    FIGURE_PADDING + (r - FIGURE_PADDING).max(stack(Side::Right, w))
                } else {
                    r
                }
            };
            let width = solve_extent(cell.width, |w| l + stack(Side::Left, w) + right_margin(w));
            let height = solve_extent(cell.height, |h| t + stack(Side::Top, h) + b + stack(Side::Bottom, h));
            let overflowing = |vertical: bool| {
                let extent = if vertical { width } else { height };
                extent < MIN_PLOT_EXTENT
            };
            // A vertical bar (left/right) eats width; a horizontal one eats height.
            let culprit = drawable
                .iter()
                .rposition(|(_, c, _)| overflowing(c.side.is_vertical()));
            match culprit {
                Some(i) => {
                    drawable.remove(i);
                }
                None => {
                    break (
                        l + stack(Side::Left, width),
                        right_margin(width),
                        t + stack(Side::Top, height),
                        b + stack(Side::Bottom, height),
                    );
                }
            }
        };
        self.rect = cell.shrink(left, right, top, bottom);
        let rect = self.rect;

        // Bars stack outward from the edge of the axes' own decorations.
        let mut cursor = |side: Side| match side {
            Side::Right => rect.x + rect.width,
            Side::Left => rect.x - (l - FIGURE_PADDING),
            Side::Top => rect.y - (t - FIGURE_PADDING),
            Side::Bottom => rect.y + rect.height + (b - FIGURE_PADDING),
        };
        let mut cursors = Side::ALL.map(&mut cursor);
        let mut placements = Vec::with_capacity(drawable.len());
        for (id, c, decor) in &drawable {
            let slot = Side::ALL.iter().position(|s| *s == c.side).unwrap();
            let at = cursors[slot];
            let vertical = c.side.is_vertical();
            let (across, along_whole) = if vertical { (rect.width, rect.height) } else { (rect.height, rect.width) };
            let thick = c.thickness.resolve(across);
            let long = c.length.resolve(along_whole);
            let (strip, next) = match c.side {
                Side::Right => {
                    let x = at + c.pad;
                    (Rect::new(x, rect.y + (rect.height - long) / 2.0, thick, long), x + thick + decor.total)
                }
                Side::Left => {
                    let x = at - c.pad - thick;
                    (Rect::new(x, rect.y + (rect.height - long) / 2.0, thick, long), x - decor.total)
                }
                Side::Top => {
                    let y = at - c.pad - thick;
                    (Rect::new(rect.x + (rect.width - long) / 2.0, y, long, thick), y - decor.total)
                }
                Side::Bottom => {
                    let y = at + c.pad;
                    (Rect::new(rect.x + (rect.width - long) / 2.0, y, long, thick), y + thick + decor.total)
                }
            };
            cursors[slot] = next;
            // Whole pixels: the gradient is drawn in a scissored viewport, and a
            // fractional edge leaves a blank pixel row or column inside the bar.
            let strip = {
                let (x0, y0) = (strip.x.round(), strip.y.round());
                let x1 = (strip.x + strip.width).round().max(x0 + 1.0);
                let y1 = (strip.y + strip.height).round().max(y0 + 1.0);
                Rect::new(x0, y0, x1 - x0, y1 - y0)
            };

            let (lo, hi) = c.clim;
            let placed = decor
                .ticks
                .iter()
                .map(|(v, s)| {
                    let f = (v - lo) / (hi - lo);
                    let pos = if vertical { strip.y + strip.height * (1.0 - f) } else { strip.x + strip.width * f };
                    (pos, s.clone())
                })
                .collect();
            let ticks = crate::colorbar::thin_ticks(placed, vertical);
            // Half a line past the tick labels, which sit between strip and label.
            let half = line_height(AXIS_LABEL_FONT_SIZE) / 2.0;
            let beside = TICK_LENGTH
                + TICK_LABEL_GAP
                + if vertical { decor.label_width } else { line_height(TICK_FONT_SIZE) }
                + TICK_LABEL_GAP
                + half;
            let label_center = match c.side {
                Side::Right => (strip.x + strip.width + beside, strip.y + strip.height / 2.0),
                Side::Left => (strip.x - beside, strip.y + strip.height / 2.0),
                Side::Top => (strip.x + strip.width / 2.0, strip.y - beside),
                Side::Bottom => (strip.x + strip.width / 2.0, strip.y + strip.height + beside),
            };
            placements.push(BarPlacement {
                id: *id,
                side: c.side,
                strip,
                clim: c.clim,
                cmap: c.cmap,
                ticks,
                label: c.label.clone(),
                label_center,
            });
        }
        self.bars = placements;
    }
}

/// The plot-rect extent `r` along one direction that fills `total` pixels
/// once the margins for that extent, `margin(r)`, are taken off. Margins only
/// grow with `r` (a bar's width may be a fraction of it), so this bisects.
fn solve_extent(total: f32, margin: impl Fn(f32) -> f32) -> f32 {
    let (mut lo, mut hi) = (0.0, total.max(0.0));
    let fixed = margin(0.0);
    if total - fixed <= 0.0 {
        return 0.0;
    }
    if margin(total) == fixed {
        return total - fixed;
    }
    for _ in 0..40 {
        let mid = (lo + hi) / 2.0;
        if total - margin(mid) - mid > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

pub(crate) fn axis_ticks(min: f32, max: f32) -> (Vec<f32>, Vec<String>) {
    let ticks = nice_ticks(min, max, TARGET_TICK_COUNT);
    let labels = if ticks.len() >= 2 {
        crate::ticks::format_ticks(&ticks, ticks[1] - ticks[0])
    } else {
        crate::ticks::format_ticks(&ticks, (max - min).max(f32::EPSILON))
    };
    (ticks, labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colorbar::Size;

    #[test]
    fn layout_shrinks_cell_by_margins() {
        let mut axes = Axes2d {
            view: View2d::new(0.0, 100.0, 0.0, 100.0),
            ..Default::default()
        };
        let cell = Rect::new(0.0, 0.0, 400.0, 300.0);
        axes.layout(cell);
        assert!(axes.rect.x > 0.0);
        assert!(axes.rect.y > 0.0);
        assert!(axes.rect.width < cell.width);
        assert!(axes.rect.height < cell.height);
    }

    #[test]
    fn plot_area_does_not_shift_when_tick_label_format_changes() {
        let cell = Rect::new(0.0, 0.0, 800.0, 600.0);
        let rect_for = |lo: f32, hi: f32| {
            let mut axes = Axes2d::default();
            axes.view = View2d::new(0.0, 1.0, lo, hi);
            axes.layout(cell);
            axes.rect
        };
        // Plain, scientific, short and negative labels ("-0.0002", "-1.5e-6").
        let n = rect_for(-0.0006, 0.0006);
        let m = rect_for(-0.000006, 0.000006);
        assert_eq!((n.x, n.width), (m.x, m.width));
        let a = rect_for(-0.0006, 0.0);
        assert_eq!((a.x, a.width), (n.x, n.width));
        let a = rect_for(0.0, 0.0006);
        let b = rect_for(0.0, 0.00006);
        let c = rect_for(0.0, 6.0);
        assert_eq!((a.x, a.width), (b.x, b.width));
        assert_eq!((a.x, a.width), (c.x, c.width));
    }

    #[test]
    fn labels_and_title_grow_their_margins() {
        let mut plain = Axes2d {
            view: View2d::new(0.0, 100.0, 0.0, 100.0),
            ..Default::default()
        };
        let mut decorated = Axes2d {
            view: View2d::new(0.0, 100.0, 0.0, 100.0),
            title: "Title".into(),
            xlabel: "x axis".into(),
            ylabel: "y axis".into(),
            ..Default::default()
        };
        let cell = Rect::new(0.0, 0.0, 400.0, 300.0);
        plain.layout(cell);
        decorated.layout(cell);
        // ylabel grows the left margin (it runs vertically, rotated,
        // alongside the y axis); title grows the top margin.
        assert!(decorated.rect.x > plain.rect.x);
        assert!(decorated.rect.y > plain.rect.y);
        assert!(decorated.rect.width < plain.rect.width);
        assert!(decorated.rect.height < plain.rect.height);
    }

    #[test]
    fn xticks_and_yticks_match_view() {
        let axes = Axes2d {
            view: View2d::new(0.0, 10.0, -5.0, 5.0),
            ..Default::default()
        };
        let (xt, _) = axes.xticks();
        let (yt, _) = axes.yticks();
        assert_eq!(xt, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        assert_eq!(yt, vec![-4.0, -2.0, 0.0, 2.0, 4.0]);
    }

    #[test]
    fn point_count_and_autoscale_include_line_series() {
        let mut axes = Axes2d::default();
        axes.push(LineSeries {
            errors: None,
            masked: None,
            x: vec![0.0, 10.0],
            y: vec![0.0, 4.0],
            color: [0.0; 4],
            line: Some(crate::scene::Line {
                width: 2.0,
                style: crate::scene::LineStyle::Solid,
            }),
            marker: None,
        });
        assert_eq!(axes.point_count(), 2);
        axes.autoscale(0.0);
        assert_eq!((axes.view.x_min, axes.view.x_max), (0.0, 10.0));
        assert_eq!((axes.view.y_min, axes.view.y_max), (0.0, 4.0));
    }

    #[test]
    fn set_artist_replaces_in_place_and_remove_forgets_it() {
        let mut axes = Axes2d::default();
        let scatter = |x: f32| ScatterSeries::new(vec![x], vec![x], 1.0, [0.0; 4]);
        assert!(axes.set_artist(ArtistId(7), scatter(1.0)));
        assert!(axes.set_artist(ArtistId(9), scatter(2.0)));
        assert!(!axes.set_artist(ArtistId(7), scatter(3.0)));
        // Replacing keeps draw order: id 7 stays first.
        let order: Vec<_> = axes.artists.iter().map(|(i, _)| i.0).collect();
        assert_eq!(order, vec![7, 9]);
        assert_eq!(axes.scatters().next().map(|s| s.x[0]), Some(3.0));
        // Fresh ids never collide with caller-chosen ones.
        assert_eq!(axes.push(scatter(4.0)), ArtistId(10));
        assert!(axes.remove_artist(ArtistId(7)));
        assert!(!axes.remove_artist(ArtistId(7)));
        assert_eq!(axes.artists.len(), 2);
    }

    #[test]
    fn autoscale_ignores_non_finite_points_and_empty_artists() {
        let mut axes = Axes2d::default();
        axes.push(ScatterSeries::new(vec![], vec![], 1.0, [0.0; 4]));
        let before = axes.view;
        axes.autoscale(0.0);
        assert_eq!(axes.view, before);
        axes.push(ScatterSeries::new(vec![0.0, f32::NAN, 4.0], vec![1.0, 9.0, 3.0], 1.0, [0.0; 4]));
        axes.autoscale(0.0);
        assert_eq!((axes.view.x_min, axes.view.x_max), (0.0, 4.0));
        assert_eq!((axes.view.y_min, axes.view.y_max), (1.0, 3.0));
    }

    #[test]
    fn autoscale_counts_only_points_that_are_drawn() {
        let mut axes = Axes2d::default();
        axes.push(ScatterSeries::new(vec![0.0, 100.0, 4.0], vec![1.0, f32::NAN, 3.0], 1.0, [0.0; 4]));
        axes.autoscale(0.0);
        assert_eq!((axes.view.x_min, axes.view.x_max), (0.0, 4.0));
        let mut axes = Axes2d::default();
        axes.push(ScatterSeries::new(vec![2.0, 5.0], vec![f32::NAN, f32::NAN], 1.0, [0.0; 4]));
        let before = axes.view;
        axes.autoscale(0.0);
        assert_eq!(axes.view, before);
    }

    #[test]
    fn hidden_points_do_not_stretch_the_colour_limits() {
        let mut s = ScatterSeries::new(vec![0.0, f32::NAN, 2.0], vec![0.0, 1.0, 2.0], 1.0, [0.0; 4]);
        s.color.clear();
        s.values = Some(vec![0.0, 1e6, 2.0]);
        assert_eq!(s.clim(), Some((0.0, 2.0)));
        let mut rgb = ScatterSeries::new(vec![0.0, 1.0], vec![0.0, 1.0], 1.0, [0.0; 4]);
        rgb.color[1] = [f32::NAN, f32::NAN, f32::NAN, 1.0];
        assert!(rgb.is_visible(0) && !rgb.is_visible(1));
    }

    #[test]
    fn autoscale_holds_image_edges_but_pads_other_artists() {
        let mut axes = Axes2d::default();
        axes.push(ImageSeries::new(vec![0.0; 6], 3, 2));
        axes.autoscale(0.05);
        assert_eq!((axes.view.x_min, axes.view.x_max), (-0.5, 2.5));
        assert_eq!((axes.view.y_min, axes.view.y_max), (-0.5, 1.5));

        // A scatter sticking out of the image pads only the sides it defines.
        axes.push(ScatterSeries::new(vec![5.5], vec![0.0], 1.0, [0.0; 4]));
        axes.autoscale(0.1);
        assert_eq!(axes.view.x_min, -0.5);
        assert!((axes.view.x_max - 6.1).abs() < 1e-5, "{}", axes.view.x_max);
        assert_eq!((axes.view.y_min, axes.view.y_max), (-0.5, 1.5));
    }

    #[test]
    fn autoscale_holds_heatmap_edges() {
        let mut axes = Axes2d::default();
        let h = crate::HeatmapSeries::new(vec![0.0; 4], 2, 2, &[0.0, 1.0, 10.0], &[5.0, 6.0, 7.0]).unwrap();
        axes.push(h);
        axes.autoscale(0.05);
        assert_eq!((axes.view.x_min, axes.view.x_max), (0.0, 10.0));
        assert_eq!((axes.view.y_min, axes.view.y_max), (5.0, 7.0));
    }

    fn with_bar(side: Side, tweak: impl FnOnce(&mut Colorbar)) -> Axes2d {
        let mut axes = Axes2d::default();
        let img = axes.push(ImageSeries::new((0..6).map(|v| v as f32).collect(), 3, 2));
        let mut bar = Colorbar::new(img, side);
        tweak(&mut bar);
        axes.set_colorbar(ArtistId(50), bar);
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        axes
    }

    #[test]
    fn a_bar_beside_the_plot_takes_its_width_out_of_the_plot_rect() {
        let mut plain = Axes2d::default();
        plain.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        let axes = with_bar(Side::Right, |_| {});
        let bar = &axes.bars[0];
        assert!(axes.rect.width < plain.rect.width);
        assert_eq!((axes.rect.x, axes.rect.y, axes.rect.height), (plain.rect.x, plain.rect.y, plain.rect.height));
        // Flush with the plot's top and bottom, one pad to the right of it.
        assert!((bar.strip.height - axes.rect.height).abs() <= 1.0);
        assert!((bar.strip.y - axes.rect.y).abs() <= 1.0);
        assert!((bar.strip.x - (axes.rect.x + axes.rect.width + 8.0)).abs() <= 1.0);
        assert_eq!(bar.strip.width, 14.0);
        assert_eq!((bar.strip.x.fract(), bar.strip.y.fract(), bar.strip.height.fract()), (0.0, 0.0, 0.0));
        // Room is left to its right for tick labels and the figure padding.
        assert!(bar.strip.x + bar.strip.width + TICK_LENGTH + TICK_LABEL_GAP + FIGURE_PADDING <= 600.0);
    }

    #[test]
    fn a_fractional_width_is_a_fraction_of_the_plot_rect_it_leaves() {
        let axes = with_bar(Side::Right, |b| b.thickness = Size::Fraction(0.1));
        let bar = &axes.bars[0];
        assert!((bar.strip.width - 0.1 * axes.rect.width).abs() <= 1.0, "{} {}", bar.strip.width, axes.rect.width);
        let axes = with_bar(Side::Bottom, |b| {
            b.thickness = Size::Fraction(0.05);
            b.length = Size::Fraction(0.5);
        });
        let bar = &axes.bars[0];
        assert!((bar.strip.height - 0.05 * axes.rect.height).abs() <= 1.0);
        // Centred along the plot, half as long.
        assert!((bar.strip.width - axes.rect.width / 2.0).abs() <= 1.0);
        assert!((bar.strip.x + bar.strip.width / 2.0 - (axes.rect.x + axes.rect.width / 2.0)).abs() <= 1.0);
    }

    #[test]
    fn bars_on_every_side_sit_outside_the_axes_decorations() {
        let mut axes = Axes2d {
            title: "t".into(),
            xlabel: "x".into(),
            ylabel: "y".into(),
            ..Default::default()
        };
        let img = axes.push(ImageSeries::new(vec![0.0, 1.0], 2, 1));
        for (k, side) in Side::ALL.into_iter().enumerate() {
            let mut bar = Colorbar::new(img, side);
            bar.label = "c".into();
            axes.set_colorbar(ArtistId(10 + k as u32), bar);
        }
        let cell = Rect::new(0.0, 0.0, 600.0, 400.0);
        axes.layout(cell);
        let by = |s: Side| axes.bars.iter().find(|b| b.side == s).unwrap().strip;
        let r = axes.rect;
        assert!(by(Side::Right).x > r.x + r.width);
        assert!(by(Side::Left).x + by(Side::Left).width < r.x - 40.0, "clears the y tick labels");
        assert!(by(Side::Top).y + by(Side::Top).height < r.y - 15.0, "clears the title");
        assert!(by(Side::Bottom).y > r.y + r.height + 30.0, "clears ticks and xlabel");
        for b in &axes.bars {
            let s = b.strip;
            assert!(s.x >= 0.0 && s.y >= 0.0 && s.x + s.width <= cell.width && s.y + s.height <= cell.height);
            let (cx, cy) = b.label_center;
            let half = line_height(AXIS_LABEL_FONT_SIZE) / 2.0;
            assert!(cx - half >= 0.0 && cy - half >= 0.0 && cx + half <= cell.width && cy + half <= cell.height, "{:?}", b.side);
        }
    }

    #[test]
    fn bars_stack_and_a_bar_without_a_grid_source_takes_no_space() {
        let mut axes = Axes2d::default();
        let img = axes.push(ImageSeries::new(vec![0.0, 1.0], 2, 1));
        let dot = axes.push(ScatterSeries::new(vec![0.0], vec![0.0], 1.0, [0.0; 4]));
        axes.set_colorbar(ArtistId(10), Colorbar::new(img, Side::Right));
        axes.set_colorbar(ArtistId(11), Colorbar::new(img, Side::Right));
        axes.set_colorbar(ArtistId(12), Colorbar::new(dot, Side::Right));
        axes.set_colorbar(ArtistId(13), Colorbar::new(ArtistId(99), Side::Left));
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert_eq!(axes.bars.len(), 2);
        assert!(axes.bars[1].strip.x > axes.bars[0].strip.x + axes.bars[0].strip.width);
        let mut plain = Axes2d::default();
        plain.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert_eq!(axes.rect.x, plain.rect.x, "the left bar has no source");
    }

    #[test]
    fn bar_ticks_follow_the_sources_limits_and_colormap() {
        let mut axes = with_bar(Side::Right, |_| {});
        let bar = axes.bars[0].clone();
        assert_eq!(bar.clim, (0.0, 5.0));
        let labels: Vec<_> = bar.ticks.iter().map(|(_, s)| s.as_str()).collect();
        assert_eq!(labels, ["0", "1", "2", "3", "4", "5"]);
        // Higher values are nearer the top; the ends meet the strip's ends.
        assert!((bar.ticks[0].0 - (bar.strip.y + bar.strip.height)).abs() < 1e-3);
        assert!((bar.ticks[5].0 - bar.strip.y).abs() < 1e-3);

        if let Some(Artist::Image(i)) = axes.artist_mut(ArtistId(0)) {
            i.vmin = Some(-10.0);
            i.vmax = Some(10.0);
            i.cmap = crate::Colormap::Magma;
        }
        axes.refresh_colorbars();
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert_eq!(axes.bars[0].clim, (-10.0, 10.0));
        assert_eq!(axes.bars[0].cmap, crate::Colormap::Magma);
    }

    #[test]
    fn replacing_the_source_updates_the_bar_without_a_refresh_call() {
        let mut axes = with_bar(Side::Right, |_| {});
        let mut img = ImageSeries::new(vec![0.0, 100.0], 2, 1);
        img.cmap = crate::Colormap::Gray;
        axes.set_artist(ArtistId(0), img);
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert_eq!(axes.bars[0].clim, (0.0, 100.0));
        assert_eq!(axes.bars[0].cmap, crate::Colormap::Gray);
        assert!(axes.remove_colorbar(ArtistId(50)));
        assert!(!axes.remove_colorbar(ArtistId(50)));
    }

    #[test]
    fn bad_sizes_are_rejected_with_advice() {
        let mut bar = Colorbar::new(ArtistId(0), Side::Right);
        assert!(bar.validate().is_ok());
        bar.thickness = Size::Px(0.0);
        assert!(bar.validate().unwrap_err().to_string().contains("width"));
        bar.thickness = Size::Fraction(f32::NAN);
        assert!(bar.validate().unwrap_err().to_string().contains("\"3%\""));
        bar.thickness = Size::Px(5.0);
        bar.pad = -1.0;
        assert!(bar.validate().unwrap_err().to_string().contains("pad"));
    }

    #[test]
    fn a_bar_that_would_crush_the_plot_is_left_out() {
        let mut axes = Axes2d::default();
        let img = axes.push(ImageSeries::new((0..6).map(|v| v as f32).collect(), 3, 2));
        let mut bar = Colorbar::new(img, Side::Right);
        bar.thickness = Size::Px(250.0);
        axes.set_colorbar(ArtistId(50), bar);
        axes.layout(Rect::new(0.0, 0.0, 200.0, 300.0));
        assert!(axes.bars.is_empty());
        assert!(axes.rect.width >= MIN_PLOT_EXTENT);
    }

    #[test]
    fn a_short_bar_thins_its_tick_labels_so_they_do_not_touch() {
        let long = with_bar(Side::Bottom, |_| {});
        let short = with_bar(Side::Bottom, |b| b.length = Size::Px(40.0));
        assert!(short.bars[0].ticks.len() < long.bars[0].ticks.len());
        assert!(short.bars[0].ticks.len() >= 1);
    }

    #[test]
    fn a_colormapped_scatter_can_source_a_colorbar_but_a_plain_one_cannot() {
        let mut axes = Axes2d::default();
        let mut pts = ScatterSeries::new(vec![0.0, 1.0], vec![0.0, 1.0], 4.0, [0.0; 4]);
        pts.values = Some(vec![10.0, 20.0]);
        pts.cmap = Colormap::Magma;
        let id = axes.push(pts.clone());
        axes.set_colorbar(ArtistId(50), Colorbar::new(id, Side::Right));
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert_eq!(axes.bars.len(), 1);
        assert_eq!((axes.bars[0].clim, axes.bars[0].cmap), ((10.0, 20.0), Colormap::Magma));

        pts.vmax = Some(40.0);
        axes.set_artist(id, Artist::Scatter(pts.clone()));
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert_eq!(axes.bars[0].clim, (10.0, 40.0));

        pts.values = None;
        axes.set_artist(id, Artist::Scatter(pts));
        axes.layout(Rect::new(0.0, 0.0, 600.0, 400.0));
        assert!(axes.bars.is_empty());
    }

    #[test]
    fn scatter_values_must_match_the_point_count() {
        let mut pts = ScatterSeries::new(vec![0.0, 1.0], vec![0.0, 1.0], 4.0, [0.0; 4]);
        pts.values = Some(vec![1.0]);
        assert!(pts.validate().is_err());
        pts.values = Some(vec![1.0, 2.0]);
        pts.color.clear();
        assert!(pts.validate().is_ok());
    }
}
