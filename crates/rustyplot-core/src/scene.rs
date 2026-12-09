//! Scene description: what to draw, independent of how it is drawn.

use crate::axes::Axes2d;
use crate::image::{Colormap, MaskedCells, check_clim, resolve_clim};
use crate::view::{Rect, View2d, Viewport};

/// A set of points with per-point size (in pixels) and RGBA colour.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScatterSeries {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub size: Vec<f32>,
    pub color: Vec<[f32; 4]>,
    /// One scalar per point. When present the points are coloured by mapping
    /// these through `cmap`, and `color` is ignored and may be empty; a point whose value is not
    /// finite is not drawn.
    pub values: Option<Vec<f32>>,
    pub cmap: Colormap,
    /// Colour limits; `None` takes the finite min or max of `values`.
    pub vmin: Option<f32>,
    pub vmax: Option<f32>,
    /// How points whose `values` entry is NaN are drawn, instead of being
    /// hidden. Only meaningful with `values`.
    pub masked: Option<MaskedCells>,
}

/// Reasons a series cannot be drawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SeriesError {
    LengthMismatch {
        field: &'static str,
        expected: usize,
        found: usize,
    },
    InvalidImage(String),
    InvalidHeatmap(String),
    InvalidColorbar(String),
    InvalidScatter(String),
}

impl core::fmt::Display for SeriesError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch {
                field,
                expected,
                found,
            } => write!(
                f,
                "`{field}` has {found} elements but `x` has {expected}; all series arrays must be the same length"
            ),
            Self::InvalidImage(msg)
            | Self::InvalidHeatmap(msg)
            | Self::InvalidColorbar(msg)
            | Self::InvalidScatter(msg) => f.write_str(msg),
        }
    }
}

impl core::error::Error for SeriesError {}

impl ScatterSeries {
    /// Build a series with a uniform size and colour.
    pub fn new(x: Vec<f32>, y: Vec<f32>, size: f32, color: [f32; 4]) -> Self {
        let n = x.len();
        Self {
            x,
            y,
            size: vec![size; n],
            color: vec![color; n],
            ..Self::default()
        }
    }

    /// The `(vmin, vmax)` mapped onto the colormap, or `None` for a series
    /// coloured directly. See [`resolve_clim`].
    pub fn clim(&self) -> Option<(f32, f32)> {
        let values = self.values.as_ref()?;
        // Points that are not drawn must not flatten the colours of those that are.
        if (0..self.len()).all(|i| self.has_position(i)) {
            return Some(resolve_clim(values, self.vmin, self.vmax));
        }
        let shown: Vec<f32> = (0..self.len()).filter(|&i| self.has_position(i)).map(|i| values[i]).collect();
        Some(resolve_clim(&shown, self.vmin, self.vmax))
    }

    fn has_position(&self, i: usize) -> bool {
        self.x[i].is_finite() && self.y[i].is_finite()
    }

    /// Whether point `i` is drawn: it has a position and a colour, which for
    /// a colormapped point is its value, or the data under a styled mask.
    pub fn is_visible(&self, i: usize) -> bool {
        if !self.has_position(i) {
            return false;
        }
        match &self.values {
            Some(v) => v[i].is_finite() || self.masked.as_ref().is_some_and(|m| m.values[i].is_finite()),
            None => self.color[i].iter().all(|c| c.is_finite()),
        }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub fn validate(&self) -> Result<(), SeriesError> {
        let n = self.x.len();
        // A colormapped series carries `values` instead of per-point colours.
        let colors = if self.values.is_some() { n } else { self.color.len() };
        for (field, found) in [("y", self.y.len()), ("size", self.size.len()), ("color", colors)] {
            if found != n {
                return Err(SeriesError::LengthMismatch {
                    field,
                    expected: n,
                    found,
                });
            }
        }
        if let Some(values) = &self.values
            && values.len() != n
        {
            return Err(SeriesError::LengthMismatch {
                field: "values",
                expected: n,
                found: values.len(),
            });
        }
        if let Some(m) = &self.masked {
            if self.values.is_none() {
                return Err(SeriesError::InvalidScatter(
                    "masked styling needs `values`: with plain colours there is nothing to restyle".into(),
                ));
            }
            m.check_len(n).map_err(SeriesError::InvalidScatter)?;
        }
        check_clim(self.vmin, self.vmax).map_err(SeriesError::InvalidScatter)
    }

    /// Index of the point closest to a pixel position, within `max_px`.
    ///
    /// Brute force in pixel space; this is the interaction hot path and stays in Rust
    /// so that hit-testing never crosses the Python boundary.
    pub fn nearest(
        &self,
        px: f32,
        py: f32,
        view: &View2d,
        vp: Viewport,
        max_px: f32,
    ) -> Option<(usize, f32)> {
        // A point the renderer hides must not be pickable.
        nearest_point(&self.x, &self.y, |i| self.is_visible(i), px, py, view, vp, max_px)
    }
}

/// Index of the point in `(xs, ys)` closest to a pixel position, within
/// `max_px`. Shared by [`ScatterSeries::nearest`] and [`LineSeries::nearest`]
/// since both are, at the point level, the same brute-force pixel-space search.
#[allow(clippy::too_many_arguments)]
fn nearest_point(
    xs: &[f32],
    ys: &[f32],
    shown: impl Fn(usize) -> bool,
    px: f32,
    py: f32,
    view: &View2d,
    vp: Viewport,
    max_px: f32,
) -> Option<(usize, f32)> {
    let sx = vp.width / view.width();
    let sy = vp.height / view.height();
    let max_sq = max_px * max_px;
    let mut best: Option<(usize, f32)> = None;
    for i in 0..xs.len() {
        let x = xs[i];
        let y = ys[i];
        if !x.is_finite() || !y.is_finite() || !shown(i) {
            continue;
        }
        let dx = (x - view.x_min) * sx - px;
        let dy = (view.y_max - y) * sy - py;
        let d2 = dx * dx + dy * dy;
        if d2 <= max_sq && best.is_none_or(|(_, b)| d2 < b) {
            best = Some((i, d2));
        }
    }
    best.map(|(i, d2)| (i, d2.sqrt()))
}

/// How a line is stroked between consecutive points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineStyle {
    Solid,
    Dashed,
}

/// The shape drawn at each point of a line series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerStyle {
    Circle,
}

/// A line's stroke: width in pixels and dash pattern.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub width: f32,
    pub style: LineStyle,
}

/// Markers drawn at every point of a line series, in addition to (or instead
/// of) the stroked line itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marker {
    pub style: MarkerStyle,
    pub size: f32,
}

/// How the masked points of a line are drawn when they are shown at all.
/// The line runs through their underlying values; each point owns the half
/// of every adjacent segment nearest to it, and that half takes this style.
/// Anything `None` follows the line itself.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskedLine {
    pub color: Option<[f32; 4]>,
    pub width: Option<f32>,
    pub style: Option<LineStyle>,
    /// Draw markers on masked points even if the line has none.
    pub marker: Option<MarkerStyle>,
    /// Per point: whether it is masked. As long as the series.
    pub flags: Vec<bool>,
}

/// How far a bar extends either side of every point along one axis, in data
/// units; NaN leaves that point without a bar.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorRange {
    pub lower: Vec<f32>,
    pub upper: Vec<f32>,
}

/// Error bars on a line series' points. `color` of `None` follows the point.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorBars {
    pub x: Option<ErrorRange>,
    pub y: Option<ErrorRange>,
    pub width: f32,
    pub color: Option<[f32; 4]>,
    /// Length in pixels of the cap across the end of each bar; 0 for none.
    pub cap: f32,
}

/// A polyline: `x`/`y` in visit order, one colour for the whole series
/// (unlike [`ScatterSeries`], which colours each point independently), an
/// optional stroke and optional markers -- at least one of which should be
/// set for anything to be visible.
#[derive(Clone, Debug, PartialEq)]
pub struct LineSeries {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub color: [f32; 4],
    pub line: Option<Line>,
    pub marker: Option<Marker>,
    /// `None` leaves masked points out (as gaps, NaN in `x`/`y`).
    pub masked: Option<MaskedLine>,
    pub errors: Option<ErrorBars>,
}

impl LineSeries {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub fn validate(&self) -> Result<(), SeriesError> {
        if self.y.len() != self.x.len() {
            return Err(SeriesError::LengthMismatch {
                field: "y",
                expected: self.x.len(),
                found: self.y.len(),
            });
        }
        if let Some(e) = &self.errors {
            for (field, range) in [("xerr", &e.x), ("yerr", &e.y)] {
                let Some(r) = range else { continue };
                for side in [&r.lower, &r.upper] {
                    if side.len() != self.x.len() {
                        return Err(SeriesError::LengthMismatch {
                            field,
                            expected: self.x.len(),
                            found: side.len(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// The `(lower, upper)` bar ends along one axis at point `i`, as offsets
    /// from the point, when there is a bar to draw there: not for NaN, nor
    /// for a zero-length bar. Bounds and drawing both go through this.
    pub fn error_at(range: &Option<ErrorRange>, i: usize) -> Option<(f32, f32)> {
        let r = range.as_ref()?;
        let (lo, hi) = (r.lower[i], r.upper[i]);
        (lo.is_finite() && hi.is_finite() && lo + hi > 0.0).then_some((lo, hi))
    }

    /// Show masked points: where `x`/`y` are NaN but the matching entry of
    /// `under_x`/`under_y` (the data under the mask; either may be empty,
    /// meaning "nothing masked in that coordinate") is finite, take that
    /// value and flag the point. Points with no finite underlying value
    /// stay NaN, i.e. real gaps.
    pub fn reveal_masked(&mut self, under_x: &[f32], under_y: &[f32], mut style: MaskedLine) {
        let n = self.len();
        style.flags = vec![false; n];
        for i in 0..n {
            for (data, under) in [(&mut self.x, under_x), (&mut self.y, under_y)] {
                if let Some(&u) = under.get(i) {
                    if !data[i].is_finite() && u.is_finite() {
                        data[i] = u;
                        style.flags[i] = true;
                    }
                }
            }
        }
        self.masked = Some(style);
    }

    pub fn is_masked(&self, i: usize) -> bool {
        self.masked.as_ref().is_some_and(|m| m.flags.get(i).copied().unwrap_or(false))
    }

    /// The colour of point `i`: the masked colour if it is masked and has one.
    pub fn color_at(&self, i: usize) -> [f32; 4] {
        match &self.masked {
            Some(m) if self.is_masked(i) => m.color.unwrap_or(self.color),
            _ => self.color,
        }
    }

    /// The marker drawn at point `i`, if any. A masked point shows one only
    /// if its style asks for it, with a marker of its own or a colour.
    pub fn marker_at(&self, i: usize) -> Option<Marker> {
        let Some(m) = self.masked.as_ref().filter(|_| self.is_masked(i)) else {
            return self.marker;
        };
        match (m.marker, self.marker) {
            (Some(style), base) => Some(Marker { style, size: base.map_or(6.0, |b| b.size) }),
            (None, base) if m.color.is_some() => base,
            _ => None,
        }
    }

    /// Index of the marker closest to a pixel position, within `max_px`.
    /// Only points that show a marker can be picked: a bare stroked line is
    /// not itself pickable in v1, the same way only points (not some
    /// interpolated nearest-segment position) are pickable on a scatter.
    pub fn nearest(
        &self,
        px: f32,
        py: f32,
        view: &View2d,
        vp: Viewport,
        max_px: f32,
    ) -> Option<(usize, f32)> {
        nearest_point(&self.x, &self.y, |i| self.marker_at(i).is_some(), px, py, view, vp, max_px)
    }
}

/// Everything needed to produce one frame: a background and a grid of axes.
///
/// A 1x1 grid (the default) is still a grid; it just has one cell. This is
/// deliberate (see `AGENTS.md`): retrofitting multiple viewports onto a
/// single-view core later would be far more invasive than starting here.
#[derive(Clone, Debug)]
pub struct Scene {
    pub background: [f32; 4],
    pub nrows: usize,
    pub ncols: usize,
    pub axes: Vec<Axes2d>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::grid(1, 1)
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// A figure with `nrows * ncols` axes, laid out row-major.
    pub fn grid(nrows: usize, ncols: usize) -> Self {
        let nrows = nrows.max(1);
        let ncols = ncols.max(1);
        Self {
            background: [1.0, 1.0, 1.0, 1.0],
            nrows,
            ncols,
            axes: (0..nrows * ncols).map(|_| Axes2d::default()).collect(),
        }
    }

    pub fn axes(&self, row: usize, col: usize) -> &Axes2d {
        &self.axes[row * self.ncols + col]
    }

    pub fn axes_mut(&mut self, row: usize, col: usize) -> &mut Axes2d {
        &mut self.axes[row * self.ncols + col]
    }

    /// The single axes of a 1x1 figure. Convenience for the common case while
    /// larger grids are not yet exposed to Python.
    pub fn primary(&self) -> &Axes2d {
        &self.axes[0]
    }

    pub fn primary_mut(&mut self) -> &mut Axes2d {
        &mut self.axes[0]
    }

    pub fn point_count(&self) -> usize {
        self.axes.iter().map(Axes2d::point_count).sum()
    }

    /// Fit each axes' view to its own series.
    pub fn autoscale(&mut self, margin: f32) {
        for axes in &mut self.axes {
            axes.autoscale(margin);
        }
    }

    /// Split `figure` into an `nrows x ncols` grid of equal cells and lay out
    /// each axes (reserving margins for its own ticks and labels) within its cell.
    pub fn layout(&mut self, figure: Viewport) {
        let cell_width = figure.width / self.ncols as f32;
        let cell_height = figure.height / self.nrows as f32;
        for row in 0..self.nrows {
            for col in 0..self.ncols {
                let cell = Rect::new(
                    col as f32 * cell_width,
                    row as f32 * cell_height,
                    cell_width,
                    cell_height,
                );
                self.axes_mut(row, col).layout(cell);
            }
        }
    }

    /// Index of the axes whose plot area contains a pixel position, if any.
    pub fn axes_at(&self, px: f32, py: f32) -> Option<usize> {
        self.axes.iter().position(|a| a.rect.contains(px, py))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_catches_length_mismatch() {
        let mut s = ScatterSeries::new(vec![0.0, 1.0], vec![0.0, 1.0], 4.0, [0.0; 4]);
        s.size.pop();
        assert!(matches!(
            s.validate(),
            Err(SeriesError::LengthMismatch { field: "size", .. })
        ));
    }

    #[test]
    fn nearest_finds_the_closest_point_within_tolerance() {
        let s = ScatterSeries::new(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], 4.0, [0.0; 4]);
        let view = View2d::new(0.0, 2.0, 0.0, 2.0);
        let vp = Viewport::new(100.0, 100.0);
        // Data (1,1) sits at the centre of a 100x100 viewport.
        let hit = s.nearest(50.0, 50.0, &view, vp, 10.0);
        assert_eq!(hit.map(|(i, _)| i), Some(1));
    }

    #[test]
    fn nearest_skips_points_hidden_for_want_of_a_value() {
        let mut s = ScatterSeries::new(vec![1.0, 1.0], vec![1.0, 1.0], 4.0, [0.0; 4]);
        s.color.clear();
        s.values = Some(vec![f32::NAN, 3.0]);
        let view = View2d::new(0.0, 2.0, 0.0, 2.0);
        let hit = s.nearest(50.0, 50.0, &view, Viewport::new(100.0, 100.0), 10.0);
        assert_eq!(hit.map(|(i, _)| i), Some(1));
    }

    #[test]
    fn validate_rejects_bad_colour_limits() {
        let mut s = ScatterSeries::new(vec![0.0], vec![0.0], 4.0, [0.0; 4]);
        s.color.clear();
        s.values = Some(vec![1.0]);
        for (vmin, vmax) in [(Some(f32::NAN), None), (None, Some(f32::INFINITY)), (Some(2.0), Some(1.0))] {
            s.vmin = vmin;
            s.vmax = vmax;
            assert!(matches!(s.validate(), Err(SeriesError::InvalidScatter(_))), "{vmin:?} {vmax:?}");
        }
    }

    #[test]
    fn nearest_returns_none_beyond_tolerance() {
        let s = ScatterSeries::new(vec![0.0], vec![0.0], 4.0, [0.0; 4]);
        let view = View2d::new(0.0, 2.0, 0.0, 2.0);
        let vp = Viewport::new(100.0, 100.0);
        assert!(s.nearest(50.0, 50.0, &view, vp, 5.0).is_none());
    }

    #[test]
    fn autoscale_covers_all_series_in_one_axes() {
        let mut scene = Scene::new();
        scene
            .primary_mut()
            .push(ScatterSeries::new(vec![0.0], vec![0.0], 1.0, [0.0; 4]));
        scene
            .primary_mut()
            .push(ScatterSeries::new(vec![10.0], vec![4.0], 1.0, [0.0; 4]));
        scene.autoscale(0.0);
        let view = scene.primary().view;
        assert_eq!((view.x_min, view.x_max), (0.0, 10.0));
        assert_eq!((view.y_min, view.y_max), (0.0, 4.0));
        assert_eq!(scene.point_count(), 2);
    }

    #[test]
    fn line_series_validate_catches_length_mismatch() {
        let s = LineSeries {
            errors: None,
            masked: None,
            x: vec![0.0, 1.0],
            y: vec![0.0],
            color: [0.0; 4],
            line: None,
            marker: None,
        };
        assert!(matches!(
            s.validate(),
            Err(SeriesError::LengthMismatch { field: "y", .. })
        ));
    }

    #[test]
    fn revealing_masked_points_fills_them_in_and_flags_them() {
        let nan = f32::NAN;
        let mut s = LineSeries {
            errors: None,
            masked: None,
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![5.0, nan, nan, 8.0],
            color: [0.0; 4],
            line: None,
            marker: Some(Marker { style: MarkerStyle::Circle, size: 4.0 }),
        };
        // Point 1 has data under its mask; point 2 is a real NaN.
        let style = MaskedLine { color: None, width: None, style: None, marker: None, flags: vec![] };
        s.reveal_masked(&[], &[nan, 6.0, nan, nan], style);
        assert_eq!(s.y[1], 6.0);
        assert!(s.y[2].is_nan());
        assert_eq!((s.is_masked(0), s.is_masked(1), s.is_masked(2)), (false, true, false));
        // No colour or marker asked for: no marker on the masked point.
        assert!(s.marker_at(0).is_some() && s.marker_at(1).is_none());
        s.masked.as_mut().unwrap().color = Some([1.0; 4]);
        assert!(s.marker_at(1).is_some());
    }

    #[test]
    fn masked_only_markers_are_pickable_and_hidden_outliers_do_not_count() {
        use crate::artist::Artist;
        let nan = f32::NAN;
        let make = |marker: Option<MarkerStyle>| {
            let mut s = LineSeries { errors: None, masked: None, x: vec![0.0, 1.0, 2.0], y: vec![0.0, nan, 100.0], color: [0.0; 4], line: None, marker: Some(Marker { style: MarkerStyle::Circle, size: 4.0 }) };
            s.reveal_masked(&[], &[nan, 1.0, nan], MaskedLine { color: None, width: None, style: None, marker, flags: vec![] });
            s
        };
        // The marker is hidden on the masked point, so it stretches nothing.
        let mut line = make(None);
        line.y[1] = 1000.0;
        assert_eq!(Artist::Line(line).bounds().1, Some((0.0, 100.0)));
        // Without a base marker only the masked point shows one, and is pickable.
        let mut only = make(Some(MarkerStyle::Circle));
        only.marker = None;
        assert!(only.marker_at(1).is_some() && only.marker_at(0).is_none());
        let view = View2d::new(-1.0, 3.0, -1.0, 3.0);
        let vp = Viewport::new(100.0, 100.0);
        let (px, py) = view.data_to_screen(1.0, 1.0, vp);
        assert_eq!(only.nearest(px, py, &view, vp, 5.0).map(|h| h.0), Some(1));
    }

    #[test]
    fn error_bars_stretch_bounds_and_are_length_checked() {
        use crate::artist::Artist;
        let mut s = LineSeries {
            errors: Some(ErrorBars {
                x: None,
                y: Some(ErrorRange { lower: vec![1.0, f32::NAN], upper: vec![3.0, f32::NAN] }),
                width: 1.0,
                color: None,
                cap: 0.0,
            }),
            masked: None,
            x: vec![0.0, 1.0],
            y: vec![10.0, 20.0],
            color: [0.0; 4],
            line: Some(Line { width: 1.0, style: LineStyle::Solid }),
            marker: None,
        };
        assert_eq!(Artist::Line(s.clone()).bounds().1, Some((9.0, 20.0)));
        // A zero-length bar draws nothing, so it must not stretch the view either.
        // Bars only, so the point at y=20 draws nothing.
        s.line = None;
        s.errors.as_mut().unwrap().y = Some(ErrorRange { lower: vec![1.0, 0.0], upper: vec![3.0, 0.0] });
        assert_eq!(Artist::Line(s.clone()).bounds().1, Some((9.0, 13.0)));
        s.errors.as_mut().unwrap().y.as_mut().unwrap().upper.pop();
        assert!(matches!(s.validate(), Err(SeriesError::LengthMismatch { field: "yerr", .. })));
    }

    #[test]
    fn line_series_without_a_marker_is_never_pickable() {
        let s = LineSeries {
            errors: None,
            masked: None,
            x: vec![1.0],
            y: vec![1.0],
            color: [0.0; 4],
            line: Some(Line {
                width: 2.0,
                style: LineStyle::Solid,
            }),
            marker: None,
        };
        let view = View2d::new(0.0, 2.0, 0.0, 2.0);
        let vp = Viewport::new(100.0, 100.0);
        // Data (1,1) sits at the centre of a 100x100 viewport, well within
        // tolerance, but a bare stroked line has no markers to hit-test.
        assert!(s.nearest(50.0, 50.0, &view, vp, 10.0).is_none());
    }

    #[test]
    fn line_series_with_a_marker_is_pickable() {
        let s = LineSeries {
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
        };
        let view = View2d::new(0.0, 2.0, 0.0, 2.0);
        let vp = Viewport::new(100.0, 100.0);
        let hit = s.nearest(50.0, 50.0, &view, vp, 10.0);
        assert_eq!(hit.map(|(i, _)| i), Some(0));
    }

    #[test]
    fn grid_indexes_axes_row_major() {
        let mut scene = Scene::grid(2, 3);
        scene.axes_mut(1, 2).title = "bottom-right".into();
        assert_eq!(scene.axes(1, 2).title, "bottom-right");
        assert_eq!(scene.axes.len(), 6);
    }

    #[test]
    fn layout_splits_figure_into_equal_cells() {
        let mut scene = Scene::grid(1, 2);
        scene.layout(Viewport::new(800.0, 400.0));
        // Each axes' plot area (inside margins) stays within its half of the figure.
        assert!(scene.axes(0, 0).rect.x + scene.axes(0, 0).rect.width <= 400.0);
        assert!(scene.axes(0, 1).rect.x >= 400.0);
    }

    #[test]
    fn axes_at_finds_the_containing_axes() {
        let mut scene = Scene::grid(1, 2);
        scene.layout(Viewport::new(800.0, 400.0));
        let left_center = (scene.axes(0, 0).rect.x + 1.0, scene.axes(0, 0).rect.y + 1.0);
        let right_center = (scene.axes(0, 1).rect.x + 1.0, scene.axes(0, 1).rect.y + 1.0);
        assert_eq!(scene.axes_at(left_center.0, left_center.1), Some(0));
        assert_eq!(scene.axes_at(right_center.0, right_center.1), Some(1));
    }
}
