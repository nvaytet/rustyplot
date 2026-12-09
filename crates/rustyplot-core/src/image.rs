//! A scalar image on a uniform grid: the `ax.image` artist.

use crate::scene::SeriesError;

/// Which end of the extent holds row 0 of `z`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Origin {
    /// Row 0 is at the bottom (smallest y), so y increases upward.
    #[default]
    Lower,
    /// Row 0 is at the top (largest y), as a photograph is stored.
    Upper,
}

/// Colormaps with a baked lookup table in the renderer. The order is the
/// order of the rows in that table, so only ever append.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Colormap {
    #[default]
    Viridis,
    Gray,
    Plasma,
    Magma,
    Inferno,
    Coolwarm,
}

impl Colormap {
    pub const ALL: [Colormap; 6] = [
        Self::Viridis,
        Self::Gray,
        Self::Plasma,
        Self::Magma,
        Self::Inferno,
        Self::Coolwarm,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Viridis => "viridis",
            Self::Gray => "gray",
            Self::Plasma => "plasma",
            Self::Magma => "magma",
            Self::Inferno => "inferno",
            Self::Coolwarm => "coolwarm",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    /// Row of this colormap in the renderer's lookup table.
    pub fn index(self) -> u32 {
        self as u32
    }

    /// Comma-separated names, for error messages.
    pub fn names() -> String {
        Self::ALL.map(Self::name).join(", ")
    }
}

/// The `(vmin, vmax)` actually mapped onto the colormap, resolving `None`
/// from the finite values of `z`. Never returns an empty range.
pub fn resolve_clim(z: &[f32], vmin: Option<f32>, vmax: Option<f32>) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    if vmin.is_none() || vmax.is_none() {
        for &v in z.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let lo = vmin.unwrap_or(if lo.is_finite() { lo } else { 0.0 });
    let hi = vmax.unwrap_or(if hi.is_finite() { hi } else { 1.0 });
    if lo < hi {
        (lo, hi)
    } else {
        // Wide enough to survive f32 rounding at large magnitudes.
        let d = (lo.abs() * 1e-3).max(0.5);
        (lo - d, lo + d)
    }
}

/// Checks shared by every scalar-field artist: finite, ordered colour limits.
pub(crate) fn check_clim(vmin: Option<f32>, vmax: Option<f32>) -> Result<(), String> {
    if [vmin, vmax].iter().flatten().any(|v| !v.is_finite()) {
        return Err("`vmin` and `vmax` must be finite".into());
    }
    if let (Some(lo), Some(hi)) = (vmin, vmax)
        && lo >= hi
    {
        return Err(format!("`vmin` ({lo}) must be less than `vmax` ({hi})"));
    }
    Ok(())
}

/// How masked cells, or points, are drawn instead of being hidden.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskStyle {
    /// One flat RGBA colour.
    Color([f32; 4]),
    /// The values underneath the mask, through another colormap and the
    /// same colour limits as the unmasked data.
    Cmap(Colormap),
}

/// The masked entries of a scalar field, for drawing in a [`MaskStyle`].
/// The main `z` (or `values`) holds NaN there, which is what hides them.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskedCells {
    /// Same length as the field: the data under the mask, NaN elsewhere.
    pub values: Vec<f32>,
    pub style: MaskStyle,
}

impl MaskedCells {
    /// Reports a length that does not match the field `n`.
    pub(crate) fn check_len(&self, n: usize) -> Result<(), String> {
        match self.values.len() == n {
            true => Ok(()),
            false => Err(format!(
                "masked values have {} entries but the data has {n}",
                self.values.len()
            )),
        }
    }
}

/// Scalar data on a regular grid, drawn as one textured quad.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageSeries {
    /// Row-major values, `ny` rows of `nx`.
    pub z: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
    /// `[x_left, x_right, y_bottom, y_top]` in data coordinates. Always
    /// ascending: the view cannot be inverted.
    pub extent: [f32; 4],
    pub origin: Origin,
    pub cmap: Colormap,
    /// Colour limits; `None` takes the finite min or max of `z`.
    pub vmin: Option<f32>,
    pub vmax: Option<f32>,
    pub masked: Option<MaskedCells>,
}

impl ImageSeries {
    /// Pixel centres at integer coordinates, as matplotlib's `imshow` does.
    pub fn default_extent(nx: usize, ny: usize) -> [f32; 4] {
        [-0.5, nx as f32 - 0.5, -0.5, ny as f32 - 0.5]
    }

    pub fn new(z: Vec<f32>, nx: usize, ny: usize) -> Self {
        Self {
            z,
            nx,
            ny,
            extent: Self::default_extent(nx, ny),
            origin: Origin::Lower,
            cmap: Colormap::Viridis,
            vmin: None,
            vmax: None,
            masked: None,
        }
    }

    pub fn validate(&self) -> Result<(), SeriesError> {
        let bad = |msg: String| Err(SeriesError::InvalidImage(msg));
        if self.nx == 0 || self.ny == 0 {
            return bad(format!(
                "image data is empty ({} rows x {} columns); it needs at least one pixel",
                self.ny, self.nx
            ));
        }
        if self.nx.checked_mul(self.ny) != Some(self.z.len()) {
            return bad(format!(
                "`z` has {} values but shape ({}, {}) does not match",
                self.z.len(),
                self.ny,
                self.nx,
            ));
        }
        let [x0, x1, y0, y1] = self.extent;
        if ![x0, x1, y0, y1].iter().all(|v| v.is_finite()) {
            return bad("`extent` must be four finite numbers".into());
        }
        if x0 >= x1 || y0 >= y1 {
            return bad(format!(
                "`extent` must be (left, right, bottom, top) with left < right and bottom < top, got {:?}; \
                 use `origin` to choose which end holds row 0, rather than reversing the extent",
                self.extent
            ));
        }
        if let Some(m) = &self.masked {
            m.check_len(self.z.len()).or_else(bad)?;
        }
        check_clim(self.vmin, self.vmax).or_else(bad)
    }

    /// The `(vmin, vmax)` actually mapped onto the colormap; see [`resolve_clim`].
    pub fn clim(&self) -> (f32, f32) {
        resolve_clim(&self.z, self.vmin, self.vmax)
    }

    /// `(left, right)` and `(bottom, top)` of the image in data coordinates.
    pub fn bounds(&self) -> ((f32, f32), (f32, f32)) {
        let [x0, x1, y0, y1] = self.extent;
        ((x0, x1), (y0, y1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_extent_puts_pixel_centres_on_integers() {
        let img = ImageSeries::new(vec![0.0; 6], 3, 2);
        assert_eq!(img.extent, [-0.5, 2.5, -0.5, 1.5]);
        assert_eq!(img.validate(), Ok(()));
    }

    #[test]
    fn validate_rejects_bad_shape_and_extent_with_advice() {
        let mut img = ImageSeries::new(vec![0.0; 5], 3, 2);
        let msg = img.validate().unwrap_err().to_string();
        assert!(msg.contains("5 values") && msg.contains("does not match"), "{msg}");

        img.z = vec![0.0; 6];
        img.extent = [1.0, 0.0, 0.0, 1.0];
        let msg = img.validate().unwrap_err().to_string();
        assert!(msg.contains("origin"), "{msg}");

        img.extent = [0.0, f32::NAN, 0.0, 1.0];
        assert!(img.validate().is_err());

        img.extent = [0.0, 1.0, 0.0, 1.0];
        img.vmin = Some(2.0);
        img.vmax = Some(1.0);
        assert!(img.validate().is_err());
        img.vmax = Some(f32::NAN);
        assert!(img.validate().is_err());
        assert!(ImageSeries::new(vec![], 0, 0).validate().is_err());
        assert!(ImageSeries::new(vec![], usize::MAX / 2 + 1, 2).validate().is_err());
    }

    #[test]
    fn clim_resolves_from_finite_values_and_never_collapses() {
        let mut img = ImageSeries::new(vec![2.0, f32::NAN, -1.0, f32::INFINITY], 2, 2);
        assert_eq!(img.clim(), (-1.0, 2.0));
        img.vmin = Some(0.0);
        assert_eq!(img.clim(), (0.0, 2.0));
        let flat = ImageSeries::new(vec![3.0; 4], 2, 2);
        assert_eq!(flat.clim(), (2.5, 3.5));
        let (lo, hi) = ImageSeries::new(vec![1e8; 4], 2, 2).clim();
        assert!(lo < 1e8 && hi > 1e8);
        let all_nan = ImageSeries::new(vec![f32::NAN; 4], 2, 2);
        assert_eq!(all_nan.clim(), (0.0, 1.0));
    }

    #[test]
    fn colormap_names_round_trip() {
        for c in Colormap::ALL {
            assert_eq!(Colormap::from_name(c.name()), Some(c));
            assert_eq!(Colormap::ALL[c.index() as usize], c);
        }
        assert_eq!(Colormap::from_name("jet"), None);
    }
}
