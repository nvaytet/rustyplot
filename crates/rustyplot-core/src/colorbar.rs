//! A colorbar: a decoration of one axes that shows the colour scale of one of
//! its image or heatmap artists.
//!
//! It is not an axes of its own. It reserves a strip beside the plot area,
//! sized in pixels, so the parent's plot rect shrinks by a fixed amount and
//! the bar always spans exactly the plot rect's extent (or a fraction of it).
//! It reads the colormap and limits from its source artist, so changing
//! either on the artist changes the bar with no further call.

use crate::artist::ArtistId;
use crate::image::Colormap;
use crate::scene::SeriesError;
use crate::view::Rect;

/// Which side of the plot area the bar sits on, outside every decoration of
/// the parent axes (tick labels, axis label, title).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Side {
    #[default]
    Right,
    Left,
    Top,
    Bottom,
}

impl Side {
    pub const ALL: [Side; 4] = [Self::Right, Self::Left, Self::Top, Self::Bottom];

    pub fn name(self) -> &'static str {
        match self {
            Self::Right => "right",
            Self::Left => "left",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// Comma-separated names, for error messages.
    pub fn names() -> String {
        Self::ALL.map(Self::name).join(", ")
    }

    /// Whether the bar runs top to bottom (colour changes along y).
    pub fn is_vertical(self) -> bool {
        matches!(self, Self::Right | Self::Left)
    }
}

/// A length that is either absolute or relative to the plot rect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    Px(f32),
    /// A fraction of the plot rect's extent in the direction the length runs.
    Fraction(f32),
}

impl Size {
    pub(crate) fn resolve(self, whole: f32) -> f32 {
        match self {
            Self::Px(p) => p,
            Self::Fraction(f) => f * whole,
        }
    }

    fn check(self, what: &str) -> Result<(), SeriesError> {
        let (value, hint) = match self {
            Self::Px(p) => (p, "a size in pixels such as 14"),
            Self::Fraction(f) => (f, "a percentage such as \"3%\""),
        };
        if !(value.is_finite() && value > 0.0) {
            return Err(SeriesError::InvalidColorbar(format!(
                "colorbar `{what}` must be positive and finite, got {value}; use {hint}"
            )));
        }
        Ok(())
    }
}

/// The user's description of a colorbar.
#[derive(Clone, Debug, PartialEq)]
pub struct Colorbar {
    /// The image or heatmap whose colours the bar shows. A bar whose source
    /// is gone, or is not a grid, takes no space and draws nothing.
    pub source: ArtistId,
    pub side: Side,
    /// Size across the bar: its width when vertical, its height when horizontal.
    pub thickness: Size,
    /// Size along the bar.
    pub length: Size,
    /// Gap between the parent's decorations and the bar, in pixels.
    pub pad: f32,
    pub label: String,
    /// Colormap and limits of the source, resolved by
    /// [`Axes2d::refresh_colorbars`](crate::axes::Axes2d::refresh_colorbars)
    /// whenever the source changes. Cached because resolving the limits of a
    /// large grid scans all of it, and layout runs on every redraw.
    pub(crate) clim: (f32, f32),
    pub(crate) cmap: Colormap,
}

impl Colorbar {
    pub fn new(source: ArtistId, side: Side) -> Self {
        Self {
            source,
            side,
            thickness: Size::Px(14.0),
            length: Size::Fraction(1.0),
            pad: 8.0,
            label: String::new(),
            clim: (0.0, 1.0),
            cmap: Colormap::default(),
        }
    }

    pub fn validate(&self) -> Result<(), SeriesError> {
        self.thickness.check("width")?;
        self.length.check("length")?;
        if !(self.pad.is_finite() && self.pad >= 0.0) {
            return Err(SeriesError::InvalidColorbar(format!(
                "colorbar `pad` must be zero or more pixels, got {}",
                self.pad
            )));
        }
        Ok(())
    }

    /// The colour limits the bar currently spans.
    pub fn clim(&self) -> (f32, f32) {
        self.clim
    }

    pub fn cmap(&self) -> Colormap {
        self.cmap
    }
}

/// Where one colorbar ended up, with everything a renderer needs to draw it.
#[derive(Clone, Debug, PartialEq)]
pub struct BarPlacement {
    pub id: ArtistId,
    pub side: Side,
    /// The colour strip, in figure pixels.
    pub strip: Rect,
    pub clim: (f32, f32),
    pub cmap: Colormap,
    /// Tick positions along the bar as figure pixels (y for a vertical bar, x
    /// for a horizontal one) with their labels.
    pub ticks: Vec<(f32, String)>,
    pub label: String,
    /// Centre of the label's block, and its thickness across the bar.
    pub label_center: (f32, f32),
}

/// Extent of everything a bar needs on its outer side, from the strip to the
/// far edge of its label, plus the widest tick label (vertical bars).
pub(crate) struct BarDecor {
    pub ticks: Vec<(f32, String)>,
    pub label_width: f32,
    pub total: f32,
}

impl BarDecor {
    /// Tick values with labels (not yet positioned) and how much room they
    /// and the axis label need beside the strip.
    pub(crate) fn measure(bar: &Colorbar) -> Self {
        let (ticks, labels) = crate::axes::axis_ticks(bar.clim.0, bar.clim.1);
        let (lo, hi) = bar.clim;
        let kept: Vec<(f32, String)> = ticks
            .into_iter()
            .zip(labels)
            .filter(|(v, _)| *v >= lo && *v <= hi)
            .collect();
        let vertical = bar.side.is_vertical();
        let label_width = kept
            .iter()
            .map(|(_, s)| crate::axes::text_width(s, crate::axes::TICK_FONT_SIZE))
            .fold(0.0, f32::max);
        let labels_extent = if vertical {
            label_width
        } else {
            crate::axes::line_height(crate::axes::TICK_FONT_SIZE)
        };
        let mut total = crate::axes::TICK_LENGTH + crate::axes::TICK_LABEL_GAP + labels_extent;
        if !bar.label.is_empty() {
            total += crate::axes::TICK_LABEL_GAP + crate::axes::line_height(crate::axes::AXIS_LABEL_FONT_SIZE);
        }
        Self { ticks: kept, label_width, total }
    }
}

/// Keep every `k`th tick, the smallest `k` for which neighbouring labels do
/// not touch. Tick values are chosen without knowing how long the bar turns
/// out to be, so a short bar must thin them here.
pub(crate) fn thin_ticks(ticks: Vec<(f32, String)>, vertical: bool) -> Vec<(f32, String)> {
    let font = crate::axes::TICK_FONT_SIZE;
    let gap = crate::axes::TICK_LABEL_GAP;
    // Centre-to-centre room two labels need, along the bar.
    let room = |a: &str, b: &str| {
        if vertical {
            crate::axes::line_height(font) + gap
        } else {
            (crate::axes::text_width(a, font) + crate::axes::text_width(b, font)) / 2.0 + 2.0 * gap
        }
    };
    for k in 1..=ticks.len().max(1) {
        let kept: Vec<_> = ticks.iter().step_by(k).collect();
        if kept.windows(2).all(|w| (w[1].0 - w[0].0).abs() >= room(&w[0].1, &w[1].1)) {
            return kept.into_iter().cloned().collect();
        }
    }
    ticks.into_iter().take(1).collect()
}
