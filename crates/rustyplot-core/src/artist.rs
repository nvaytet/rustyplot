//! The things an axes can draw, and the handle that names them.

use crate::heatmap::HeatmapSeries;
use crate::image::ImageSeries;
use crate::scene::{LineSeries, ScatterSeries};
use crate::view::{View2d, Viewport};

/// Names one artist within one axes.
///
/// Assigned by whoever owns the scene (the Python figure in the notebook,
/// [`Axes2d::push`](crate::axes::Axes2d::push) natively) and never reused
/// within an axes, so a stale id can only miss, not alias a newer artist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ArtistId(pub u32);

/// One drawable item in an axes' draw list.
#[derive(Clone, Debug, PartialEq)]
pub enum Artist {
    Scatter(ScatterSeries),
    Line(LineSeries),
    Image(ImageSeries),
    Heatmap(HeatmapSeries),
}

impl Artist {
    /// Number of data points, for diagnostics.
    pub fn point_count(&self) -> usize {
        match self {
            Self::Scatter(s) => s.len(),
            Self::Line(l) => l.len(),
            Self::Image(i) => i.z.len(),
            Self::Heatmap(h) => h.z.len(),
        }
    }

    /// Data extent per axis as `(x, y)`, each `(min, max)` or `None` when
    /// nothing is drawn. Only points that are drawn count, so a masked or NaN
    /// sample never stretches the view, as in matplotlib.
    pub fn bounds(&self) -> (Option<(f32, f32)>, Option<(f32, f32)>) {
        let shown: Vec<(f32, f32)> = match self {
            Self::Scatter(s) => (0..s.len()).filter(|&i| s.is_visible(i)).map(|i| (s.x[i], s.y[i])).collect(),
            Self::Line(l) => {
                let mut pts = Vec::new();
                for i in (0..l.len()).filter(|&i| l.x[i].is_finite() && l.y[i].is_finite()) {
                    if l.line.is_some() || l.marker_at(i).is_some() {
                        pts.push((l.x[i], l.y[i]));
                    }
                    // Bars count too, as in matplotlib.
                    if let Some(e) = &l.errors {
                        if let Some((lo, hi)) = LineSeries::error_at(&e.x, i) {
                            pts.extend([(l.x[i] - lo, l.y[i]), (l.x[i] + hi, l.y[i])]);
                        }
                        if let Some((lo, hi)) = LineSeries::error_at(&e.y, i) {
                            pts.extend([(l.x[i], l.y[i] - lo), (l.x[i], l.y[i] + hi)]);
                        }
                    }
                }
                pts
            }
            Self::Image(_) | Self::Heatmap(_) => {
                let (x, y) = self.fill_bounds().expect("grids have bounds");
                return (Some(x), Some(y));
            }
        };
        let xs: Vec<f32> = shown.iter().map(|p| p.0).collect();
        let ys: Vec<f32> = shown.iter().map(|p| p.1).collect();
        (finite_range(&xs), finite_range(&ys))
    }

    /// The rectangle a grid artist fills, as `((left, right), (bottom, top))`.
    /// Autoscale holds these edges exactly rather than padding them; artists
    /// that are not a filled rectangle return `None`.
    pub fn fill_bounds(&self) -> Option<((f32, f32), (f32, f32))> {
        match self {
            Self::Image(i) => Some(i.bounds()),
            Self::Heatmap(h) => Some(h.bounds()),
            _ => None,
        }
    }

    /// The point closest to a pixel position within `max_px`, as
    /// `(index, distance_px)`. Artists with no pickable points return `None`.
    pub fn nearest(
        &self,
        px: f32,
        py: f32,
        view: &View2d,
        vp: Viewport,
        max_px: f32,
    ) -> Option<(usize, f32)> {
        match self {
            Self::Scatter(s) => s.nearest(px, py, view, vp, max_px),
            Self::Line(l) => l.nearest(px, py, view, vp, max_px),
            Self::Image(_) | Self::Heatmap(_) => None,
        }
    }

    /// Radius in pixels of the largest marker drawn, 0 if there are none.
    pub fn marker_radius(&self) -> f32 {
        match self {
            Self::Scatter(s) => s.size.iter().copied().filter(|v| v.is_finite()).fold(0.0, f32::max) / 2.0,
            Self::Line(l) => l.marker.map_or(0.0, |m| m.size / 2.0),
            Self::Image(_) | Self::Heatmap(_) => 0.0,
        }
    }

    /// Data position of point `index`, if this artist has points.
    pub fn point(&self, index: usize) -> Option<(f32, f32)> {
        let (xs, ys) = match self {
            Self::Scatter(s) => (&s.x, &s.y),
            Self::Line(l) => (&l.x, &l.y),
            Self::Image(_) | Self::Heatmap(_) => return None,
        };
        Some((*xs.get(index)?, *ys.get(index)?))
    }

    /// Move point `index` to `(x, y)`; `false` if there is no such point.
    pub fn set_point(&mut self, index: usize, x: f32, y: f32) -> bool {
        let (xs, ys) = match self {
            Self::Scatter(s) => (&mut s.x, &mut s.y),
            Self::Line(l) => (&mut l.x, &mut l.y),
            Self::Image(_) | Self::Heatmap(_) => return false,
        };
        match (xs.get_mut(index), ys.get_mut(index)) {
            (Some(px), Some(py)) => {
                *px = x;
                *py = y;
                true
            }
            _ => false,
        }
    }

    /// Checks internal consistency (equal array lengths and so on).
    pub fn validate(&self) -> Result<(), crate::scene::SeriesError> {
        match self {
            Self::Scatter(s) => s.validate(),
            Self::Line(l) => l.validate(),
            Self::Image(i) => i.validate(),
            Self::Heatmap(h) => h.validate(),
        }
    }
}

impl From<ScatterSeries> for Artist {
    fn from(s: ScatterSeries) -> Self {
        Self::Scatter(s)
    }
}

impl From<ImageSeries> for Artist {
    fn from(i: ImageSeries) -> Self {
        Self::Image(i)
    }
}

impl From<HeatmapSeries> for Artist {
    fn from(h: HeatmapSeries) -> Self {
        Self::Heatmap(h)
    }
}

impl From<LineSeries> for Artist {
    fn from(l: LineSeries) -> Self {
        Self::Line(l)
    }
}

fn finite_range(values: &[f32]) -> Option<(f32, f32)> {
    values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(None, |acc, v| match acc {
            None => Some((v, v)),
            Some((lo, hi)) => Some((lo.min(v), hi.max(v))),
        })
}
