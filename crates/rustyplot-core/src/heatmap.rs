//! A scalar field on a rectilinear grid: the `ax.heatmap` artist.
//!
//! Cell edges may be spaced arbitrarily. Whatever the caller passes (edges or
//! centres, ascending or descending) is normalised here into ascending edges
//! plus a flip flag per axis, so the renderer only ever sees one form.

use crate::image::{Colormap, check_clim, resolve_clim};
use crate::scene::SeriesError;

/// One axis of a grid in canonical form.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisEdges {
    /// `n + 1` ascending, finite edges with a nonzero total extent. Equal
    /// neighbours are allowed and give a zero-width cell that never covers a
    /// pixel. Private so the only way to build one is `from_coords`, which
    /// establishes this: the renderer binary-searches it unchecked.
    edges: Vec<f32>,
    /// The caller's coordinates descended, so cell `i` of the ascending edges
    /// holds index `n - 1 - i` of `z` along this axis. Reversing the edges is
    /// a few kB; reversing `z` would copy the whole array.
    flip: bool,
}

impl AxisEdges {
    /// Normalise coordinates along an axis of `n` cells. `name` is `"x"` or
    /// `"y"`, for error messages.
    ///
    /// `coords` is read as cell edges when it has `n + 1` values and as cell
    /// centres when it has `n`. Centres give interior edges at the midpoints;
    /// the outer two extrapolate half a cell, as matplotlib's
    /// `shading="nearest"` does.
    pub fn from_coords(coords: &[f32], n: usize, name: &str) -> Result<Self, SeriesError> {
        let bad = |msg: String| Err(SeriesError::InvalidHeatmap(msg));
        if n == 0 {
            return bad(format!("`z` has no cells along {name}"));
        }
        let is_edges = coords.len() == n + 1;
        if !is_edges && coords.len() != n {
            return bad(format!(
                "`{name}` has {} values, but `z` has {n} cells along {name}: pass {n} values \
                 (cell centres) or {} values (cell edges)",
                coords.len(),
                n + 1
            ));
        }
        if !coords.iter().all(|v| v.is_finite()) {
            return bad(format!("`{name}` must be finite; it contains NaN or infinity"));
        }
        if !is_edges && n == 1 {
            return bad(format!(
                "`{name}` has one centre, which gives no cell width to infer; \
                 pass the 2 cell edges instead"
            ));
        }
        let ascending = coords.windows(2).all(|w| w[0] <= w[1]);
        let descending = coords.windows(2).all(|w| w[0] >= w[1]);
        if !ascending && !descending {
            return bad(format!(
                "`{name}` must be sorted, either ascending or descending; \
                 it goes up and down, which would draw overlapping cells"
            ));
        }
        let flip = !ascending;
        let mut c = coords.to_vec();
        if flip {
            c.reverse();
        }
        let edges = if is_edges {
            c
        } else {
            let mid = |a: f32, b: f32| ((a as f64 + b as f64) / 2.0) as f32;
            let first = c[0] as f64 - (c[1] as f64 - c[0] as f64) / 2.0;
            let last = c[n - 1] as f64 + (c[n - 1] as f64 - c[n - 2] as f64) / 2.0;
            let mut e = Vec::with_capacity(n + 1);
            e.push(first as f32);
            e.extend(c.windows(2).map(|w| mid(w[0], w[1])));
            e.push(last as f32);
            e
        };
        if !edges.iter().all(|v| v.is_finite()) {
            return bad(format!("`{name}` is too large: its cell edges overflow float32"));
        }
        if edges[0] == edges[n] {
            return bad(format!("`{name}` has no extent: every cell edge is {}", edges[0]));
        }
        Ok(Self { edges, flip })
    }

    pub fn edges(&self) -> &[f32] {
        &self.edges
    }

    pub fn flip(&self) -> bool {
        self.flip
    }

    pub fn range(&self) -> (f32, f32) {
        (self.edges[0], self.edges[self.edges.len() - 1])
    }
}

/// Scalar data on a rectilinear grid, drawn as one quad whose fragment shader
/// searches the edges for each pixel's cell.
#[derive(Clone, Debug, PartialEq)]
pub struct HeatmapSeries {
    /// Row-major values, `ny` rows of `nx`; row `j`, column `i` is the cell
    /// between `y` edges `j, j+1` and `x` edges `i, i+1` of the *caller's*
    /// coordinates.
    pub z: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
    pub x: AxisEdges,
    pub y: AxisEdges,
    pub cmap: Colormap,
    /// Colour limits; `None` takes the finite min or max of `z`.
    pub vmin: Option<f32>,
    pub vmax: Option<f32>,
}

impl HeatmapSeries {
    /// Build from `z` and the caller's coordinates, which are centres or edges
    /// per [`AxisEdges::from_coords`].
    pub fn new(z: Vec<f32>, nx: usize, ny: usize, x: &[f32], y: &[f32]) -> Result<Self, SeriesError> {
        let series = Self {
            x: AxisEdges::from_coords(x, nx, "x")?,
            y: AxisEdges::from_coords(y, ny, "y")?,
            z,
            nx,
            ny,
            cmap: Colormap::Viridis,
            vmin: None,
            vmax: None,
        };
        series.validate()?;
        Ok(series)
    }

    pub fn validate(&self) -> Result<(), SeriesError> {
        let bad = |msg: String| Err(SeriesError::InvalidHeatmap(msg));
        if self.nx == 0 || self.ny == 0 {
            return bad(format!(
                "heatmap data is empty ({} rows x {} columns); it needs at least one cell",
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
        if self.x.edges.len() != self.nx + 1 || self.y.edges.len() != self.ny + 1 {
            return bad("cell edges do not match the shape of `z`".into());
        }
        check_clim(self.vmin, self.vmax).or_else(bad)
    }

    /// See [`resolve_clim`].
    pub fn clim(&self) -> (f32, f32) {
        resolve_clim(&self.z, self.vmin, self.vmax)
    }

    /// `(left, right)` and `(bottom, top)` of the grid in data coordinates.
    pub fn bounds(&self) -> ((f32, f32), (f32, f32)) {
        (self.x.range(), self.y.range())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(coords: &[f32], n: usize) -> Result<AxisEdges, String> {
        AxisEdges::from_coords(coords, n, "x").map_err(|e| e.to_string())
    }

    #[test]
    fn edges_pass_through_and_descending_ones_are_reversed() {
        let a = axis(&[0.0, 1.0, 4.0], 2).unwrap();
        assert_eq!((a.edges(), a.flip()), (&[0.0, 1.0, 4.0][..], false));
        let d = axis(&[4.0, 1.0, 0.0], 2).unwrap();
        assert_eq!((d.edges(), d.flip()), (&[0.0, 1.0, 4.0][..], true));
    }

    #[test]
    fn centres_become_midpoints_with_extrapolated_ends() {
        let a = axis(&[0.0, 1.0, 3.0], 3).unwrap();
        assert_eq!(a.edges(), [-0.5, 0.5, 2.0, 4.0]);
        let d = axis(&[3.0, 1.0, 0.0], 3).unwrap();
        assert_eq!((d.edges(), d.flip()), (&[-0.5, 0.5, 2.0, 4.0][..], true));
    }

    #[test]
    fn wrong_length_names_both_shapes_that_would_work() {
        let msg = axis(&[0.0, 1.0, 2.0, 3.0, 4.0], 2).unwrap_err();
        assert!(msg.contains("2 values") && msg.contains("3 values"), "{msg}");
    }

    #[test]
    fn rejects_unsorted_nonfinite_and_degenerate_coordinates() {
        assert!(axis(&[0.0, 2.0, 1.0], 2).unwrap_err().contains("sorted"));
        assert!(axis(&[0.0, f32::NAN, 1.0], 2).unwrap_err().contains("finite"));
        assert!(axis(&[0.0, f32::INFINITY, 1.0], 2).unwrap_err().contains("finite"));
        assert!(axis(&[1.0, 1.0, 1.0], 2).unwrap_err().contains("no extent"));
        assert!(axis(&[5.0], 1).unwrap_err().contains("2 cell edges"));
        assert!(axis(&[f32::MAX, 0.0, -f32::MAX], 3).is_err());
    }

    #[test]
    fn duplicate_coordinates_are_zero_width_cells() {
        let a = axis(&[0.0, 1.0, 1.0, 2.0], 3).unwrap();
        assert_eq!(a.edges(), [0.0, 1.0, 1.0, 2.0]);
    }

    #[test]
    fn a_single_cell_needs_edges_not_a_centre() {
        let a = axis(&[2.0, 5.0], 1).unwrap();
        assert_eq!(a.range(), (2.0, 5.0));
    }

    #[test]
    fn series_validates_shape_and_reports_bounds() {
        let h = HeatmapSeries::new(vec![0.0; 6], 3, 2, &[0.0, 1.0, 2.0, 6.0], &[0.0, 1.0, 5.0]).unwrap();
        assert_eq!(h.bounds(), ((0.0, 6.0), (0.0, 5.0)));
        assert!(HeatmapSeries::new(vec![0.0; 5], 3, 2, &[0.0, 1.0, 2.0, 6.0], &[0.0, 1.0, 5.0]).is_err());
        assert!(HeatmapSeries::new(vec![], 0, 0, &[], &[]).is_err());
        let mut h = h;
        h.vmin = Some(2.0);
        h.vmax = Some(1.0);
        assert!(h.validate().is_err());
    }
}
