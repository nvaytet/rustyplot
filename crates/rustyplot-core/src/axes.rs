//! An `Axes2d` is one viewport within a figure: its own data view, its own
//! draw list, its own decorations. The figure is a grid of these from the
//! start (see `AGENTS.md`), so adding a second subplot later is just a bigger
//! grid, not a rewrite of the plot area.

use crate::artist::{Artist, ArtistId};
use crate::image::ImageSeries;
use crate::scene::{LineSeries, ScatterSeries};
use crate::ticks::nice_ticks;
use crate::view::{Rect, View2d};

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
const TICK_LENGTH: f32 = 4.0;
const TICK_LABEL_GAP: f32 = 3.0;
const FIGURE_PADDING: f32 = 8.0;

/// Tick labels reserve at least this many characters of width, so the plot
/// area does not shift sideways as zooming changes the label format (`0.0001`
/// versus `2e-5`) or length. Labels longer than this still grow the margin.
const MIN_TICK_LABEL_CHARS: usize = 8;

fn min_label_width() -> f32 {
    MIN_TICK_LABEL_CHARS as f32 * TICK_FONT_SIZE * CHAR_WIDTH_FACTOR
}

fn text_width(text: &str, font_size: f32) -> f32 {
    text.chars().count() as f32 * font_size * CHAR_WIDTH_FACTOR
}

fn line_height(font_size: f32) -> f32 {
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
    /// Pixel rect of the plot area (inside the spines), set by [`Layout::compute`].
    pub rect: Rect,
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
        match self.artists.iter_mut().find(|(i, _)| *i == id) {
            Some((_, slot)) => {
                *slot = artist;
                false
            }
            None => {
                self.artists.push((id, artist));
                true
            }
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
        self.artists.len() != before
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

        // No right spine in the default (minimal) style, but the last x tick
        // label can overhang the plot area; give it room not to be clipped.
        let right = FIGURE_PADDING + max_xlabel_width / 2.0;

        (left, right, top, bottom)
    }

    /// Compute `self.rect` from `cell`, the pixel rect this axes owns within
    /// the figure grid, reserving space for ticks and labels.
    pub fn layout(&mut self, cell: Rect) {
        let (left, right, top, bottom) = self.margins();
        self.rect = cell.shrink(left, right, top, bottom);
    }
}

fn axis_ticks(min: f32, max: f32) -> (Vec<f32>, Vec<String>) {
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
        assert_eq!((axes.view.y_min, axes.view.y_max), (1.0, 9.0));
    }

    #[test]
    fn autoscale_treats_each_axis_independently() {
        let mut axes = Axes2d::default();
        axes.push(ScatterSeries::new(vec![0.0, 100.0, 4.0], vec![1.0, f32::NAN, 3.0], 1.0, [0.0; 4]));
        axes.autoscale(0.0);
        assert_eq!((axes.view.x_min, axes.view.x_max), (0.0, 100.0));
        let mut axes = Axes2d::default();
        axes.push(ScatterSeries::new(vec![2.0, 5.0], vec![f32::NAN, f32::NAN], 1.0, [0.0; 4]));
        axes.autoscale(0.0);
        assert_eq!((axes.view.x_min, axes.view.x_max), (2.0, 5.0));
        assert_eq!((axes.view.y_min, axes.view.y_max), (0.0, 1.0));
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
}
