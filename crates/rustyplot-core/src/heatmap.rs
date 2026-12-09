//! A scalar field on a non-uniform grid: the `ax.heatmap` artist.
//!
//! Two kinds of grid share the artist. On a rectilinear grid the cell edges
//! may be spaced arbitrarily along each axis; whatever the caller passes
//! (edges or centres, ascending or descending) is normalised here into
//! ascending edges plus a flip flag per axis. On a curvilinear grid every
//! corner has its own position. The renderer only ever sees the normalised
//! forms.

use crate::image::{Colormap, MaskedCells, check_clim, resolve_clim};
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

/// Cell corners of a curvilinear grid, row-major with `ny + 1` rows of
/// `nx + 1`. Corner `(j, i)` is shared by the (up to four) cells around it, so
/// neighbouring cells meet exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct Corners {
    rows: usize,
    cols: usize,
    x: Vec<f32>,
    y: Vec<f32>,
}

impl Corners {
    /// Build corners for an `ny x nx` grid of cells from 2-D coordinate
    /// arrays of the given `(rows, cols)` shape, flattened row-major.
    ///
    /// The shape is `(ny + 1, nx + 1)` for cell corners, or `(ny, nx)` for
    /// cell centres. Centres give interior corners at the average of the four
    /// surrounding centres, and extrapolate half a cell outwards at the
    /// border, as matplotlib's `shading="nearest"` does; that needs at least
    /// two cells along each axis.
    pub fn from_coords(
        x: &[f32],
        y: &[f32],
        shape: (usize, usize),
        nx: usize,
        ny: usize,
    ) -> Result<Self, SeriesError> {
        let bad = |msg: String| Err(SeriesError::InvalidHeatmap(msg));
        let (rows, cols) = shape;
        if rows.checked_mul(cols) != Some(x.len()) || x.len() != y.len() {
            return bad(format!(
                "`x` and `y` must be 2-D arrays of the same shape; got {} and {} values for shape ({rows}, {cols})",
                x.len(),
                y.len()
            ));
        }
        let is_corners = (rows, cols) == (ny + 1, nx + 1);
        if !is_corners && (rows, cols) != (ny, nx) {
            return bad(format!(
                "`x` and `y` have shape ({rows}, {cols}), but `z` has shape ({ny}, {nx}): pass shape \
                 ({ny}, {nx}) (cell centres) or ({}, {}) (cell corners)",
                ny + 1,
                nx + 1
            ));
        }
        if !x.iter().chain(y).all(|v| v.is_finite()) {
            return bad("`x` and `y` must be finite; they contain NaN or infinity. \
                 To leave cells out, set their `z` to NaN"
                .into());
        }
        if !is_corners && (nx < 2 || ny < 2) {
            return bad(format!(
                "`x` and `y` are cell centres of a ({ny}, {nx}) grid, which has no spacing to infer \
                 along an axis with a single cell; pass the ({}, {}) cell corners instead",
                ny + 1,
                nx + 1
            ));
        }
        let (x, y) = if is_corners {
            (x.to_vec(), y.to_vec())
        } else {
            (centres_to_corners(x, ny, nx), centres_to_corners(y, ny, nx))
        };
        if !x.iter().chain(&y).all(|v| v.is_finite()) {
            return bad("`x` and `y` are too large: the cell corners inferred from them overflow float32".into());
        }
        Ok(Self { rows: ny + 1, cols: nx + 1, x, y })
    }

    pub fn x(&self) -> &[f32] {
        &self.x
    }

    pub fn y(&self) -> &[f32] {
        &self.y
    }

    fn range(v: &[f32]) -> (f32, f32) {
        v.iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    }
}

/// `n + 1` boundaries along a line of `n` centres: midpoints inside and a
/// half spacing extrapolated at each end.
fn boundaries(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    let mut e = Vec::with_capacity(n + 1);
    e.push(c[0] - (c[1] - c[0]) / 2.0);
    e.extend(c.windows(2).map(|w| (w[0] + w[1]) / 2.0));
    e.push(c[n - 1] + (c[n - 1] - c[n - 2]) / 2.0);
    e
}

/// `(ny, nx)` centres to `(ny + 1, nx + 1)` corners: boundaries along each
/// row, then along each column of the result. Needs `nx, ny >= 2`.
fn centres_to_corners(c: &[f32], ny: usize, nx: usize) -> Vec<f32> {
    let mut wide = Vec::with_capacity(ny * (nx + 1));
    for row in c.chunks_exact(nx) {
        let row: Vec<f64> = row.iter().map(|&v| v as f64).collect();
        wide.extend(boundaries(&row));
    }
    let mut out = vec![0.0f32; (ny + 1) * (nx + 1)];
    for i in 0..=nx {
        let col: Vec<f64> = (0..ny).map(|j| wide[j * (nx + 1) + i]).collect();
        for (j, v) in boundaries(&col).into_iter().enumerate() {
            out[j * (nx + 1) + i] = v as f32;
        }
    }
    out
}

/// Where a heatmap's cells are.
#[derive(Clone, Debug, PartialEq)]
pub enum Coords {
    /// Independent edges along each axis.
    Rectilinear { x: AxisEdges, y: AxisEdges },
    /// A position for every corner.
    Curvilinear(Corners),
}

/// Scalar data on a non-uniform grid. A rectilinear grid is drawn as one quad
/// whose fragment shader searches the edges for each pixel's cell; a
/// curvilinear one as one quad per cell.
#[derive(Clone, Debug, PartialEq)]
pub struct HeatmapSeries {
    /// Row-major values, `ny` rows of `nx`; row `j`, column `i` is the cell
    /// between corner rows `j, j+1` and columns `i, i+1` of the *caller's*
    /// coordinates.
    pub z: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
    pub coords: Coords,
    pub cmap: Colormap,
    /// Colour limits; `None` takes the finite min or max of `z`.
    pub vmin: Option<f32>,
    pub vmax: Option<f32>,
    pub masked: Option<MaskedCells>,
}

impl HeatmapSeries {
    fn with_coords(z: Vec<f32>, nx: usize, ny: usize, coords: Coords) -> Result<Self, SeriesError> {
        let series = Self {
            z,
            nx,
            ny,
            coords,
            cmap: Colormap::Viridis,
            vmin: None,
            vmax: None,
            masked: None,
        };
        series.validate()?;
        Ok(series)
    }

    /// Build a rectilinear heatmap from `z` and the caller's 1-D coordinates,
    /// which are centres or edges per [`AxisEdges::from_coords`].
    pub fn new(z: Vec<f32>, nx: usize, ny: usize, x: &[f32], y: &[f32]) -> Result<Self, SeriesError> {
        let coords = Coords::Rectilinear {
            x: AxisEdges::from_coords(x, nx, "x")?,
            y: AxisEdges::from_coords(y, ny, "y")?,
        };
        Self::with_coords(z, nx, ny, coords)
    }

    /// Build a curvilinear heatmap from 2-D coordinates of `shape`
    /// `(rows, cols)`, flattened; see [`Corners::from_coords`].
    pub fn curvilinear(
        z: Vec<f32>,
        nx: usize,
        ny: usize,
        x: &[f32],
        y: &[f32],
        shape: (usize, usize),
    ) -> Result<Self, SeriesError> {
        let coords = Coords::Curvilinear(Corners::from_coords(x, y, shape, nx, ny)?);
        Self::with_coords(z, nx, ny, coords)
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
        let fits = match &self.coords {
            Coords::Rectilinear { x, y } => x.edges.len() == self.nx + 1 && y.edges.len() == self.ny + 1,
            Coords::Curvilinear(c) => {
                (c.rows, c.cols) == (self.ny + 1, self.nx + 1)
                    && c.x.len() == c.rows * c.cols
                    && c.y.len() == c.x.len()
            }
        };
        if !fits {
            return bad("cell coordinates do not match the shape of `z`".into());
        }
        if let Some(m) = &self.masked {
            m.check_len(self.z.len()).or_else(bad)?;
        }
        check_clim(self.vmin, self.vmax).or_else(bad)
    }

    /// See [`resolve_clim`].
    pub fn clim(&self) -> (f32, f32) {
        resolve_clim(&self.z, self.vmin, self.vmax)
    }

    /// `(left, right)` and `(bottom, top)` of the grid in data coordinates.
    pub fn bounds(&self) -> ((f32, f32), (f32, f32)) {
        match &self.coords {
            Coords::Rectilinear { x, y } => (x.range(), y.range()),
            Coords::Curvilinear(c) => (Corners::range(&c.x), Corners::range(&c.y)),
        }
    }

    /// `"rectilinear"` or `"curvilinear"`: which lookup draws this heatmap.
    pub fn path(&self) -> &'static str {
        match self.coords {
            Coords::Rectilinear { .. } => "rectilinear",
            Coords::Curvilinear(_) => "curvilinear",
        }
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

    fn corners(x: &[f32], y: &[f32], shape: (usize, usize), nx: usize, ny: usize) -> Result<Corners, String> {
        Corners::from_coords(x, y, shape, nx, ny).map_err(|e| e.to_string())
    }

    #[test]
    fn corner_coordinates_pass_through() {
        let x = [0.0, 1.0, 5.0, 0.0, 2.0, 6.0];
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0];
        let c = corners(&x, &y, (2, 3), 2, 1).unwrap();
        assert_eq!((c.x(), c.y()), (&x[..], &y[..]));
    }

    #[test]
    fn centres_of_a_regular_grid_give_its_cell_corners() {
        // 2 x 3 cells with centres at integers: corners at half integers.
        let (mut x, mut y) = (vec![], vec![]);
        for j in 0..2 {
            for i in 0..3 {
                x.push(i as f32);
                y.push(j as f32);
            }
        }
        let c = corners(&x, &y, (2, 3), 3, 2).unwrap();
        assert_eq!(c.x().len(), 12);
        for j in 0..3 {
            for i in 0..4 {
                assert_eq!((c.x()[j * 4 + i], c.y()[j * 4 + i]), (i as f32 - 0.5, j as f32 - 0.5));
            }
        }
    }

    #[test]
    fn centres_of_a_sheared_grid_extrapolate_linearly() {
        // x = i + j (shear), y = j: corners follow the same affine map.
        let (mut x, mut y) = (vec![], vec![]);
        for j in 0..3 {
            for i in 0..3 {
                x.push((i + j) as f32);
                y.push(j as f32);
            }
        }
        let c = corners(&x, &y, (3, 3), 3, 3).unwrap();
        for j in 0..4 {
            for i in 0..4 {
                let (cx, cy) = (c.x()[j * 4 + i], c.y()[j * 4 + i]);
                assert!((cx - ((i + j) as f32 - 1.0)).abs() < 1e-6 && (cy - (j as f32 - 0.5)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn corner_errors_name_what_would_work() {
        let msg = corners(&[0.0; 12], &[0.0; 12], (3, 4), 2, 1).unwrap_err();
        assert!(msg.contains("(1, 2)") && msg.contains("(2, 3)"), "{msg}");
        let msg = corners(&[0.0; 6], &[0.0; 4], (2, 3), 2, 1).unwrap_err();
        assert!(msg.contains("same shape"), "{msg}");
        let msg = corners(&[0.0, f32::NAN], &[0.0, 0.0], (1, 2), 2, 1).unwrap_err();
        assert!(msg.contains("NaN") && msg.contains("`z`"), "{msg}");
        // Centres of a one-row grid have no spacing to infer.
        let msg = corners(&[0.0, 1.0], &[0.0, 0.0], (1, 2), 2, 1).unwrap_err();
        assert!(msg.contains("(2, 3)"), "{msg}");
        let big = f32::MAX;
        assert!(corners(&[-big, 0.0, big, -big, 0.0, big], &[0.0; 6], (2, 3), 3, 2).is_err());
    }

    #[test]
    fn curvilinear_series_reports_bounds_and_path() {
        let x = [0.0, 1.0, 2.0, 1.0, 2.0, 3.0];
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let h = HeatmapSeries::curvilinear(vec![0.0, 1.0], 2, 1, &x, &y, (2, 3)).unwrap();
        assert_eq!(h.bounds(), ((0.0, 3.0), (0.0, 1.0)));
        assert_eq!(h.path(), "curvilinear");
        assert_eq!(HeatmapSeries::new(vec![0.0], 1, 1, &[0.0, 1.0], &[0.0, 1.0]).unwrap().path(), "rectilinear");
        assert!(HeatmapSeries::curvilinear(vec![0.0], 2, 1, &x, &y, (2, 3)).is_err());
    }

    #[test]
    fn validation_rejects_corners_of_the_wrong_shape_with_the_right_count() {
        let x = [0.0, 1.0, 2.0, 1.0, 2.0, 3.0];
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        // (2, 3) corners fit a 2x1 grid of cells; (3, 2) corners hold as many values.
        let mut h = HeatmapSeries::curvilinear(vec![0.0, 1.0], 2, 1, &x, &y, (2, 3)).unwrap();
        h.coords = Coords::Curvilinear(Corners::from_coords(&x, &y, (3, 2), 1, 2).unwrap());
        assert!(h.validate().is_err());
    }
}
