//! Browser frontend: a thin JavaScript-facing shell around the shared core.
//!
//! JavaScript owns only the DOM event plumbing; every transform, hit test and
//! draw call happens here, so notebook interaction never round-trips to Python.

#![cfg(target_arch = "wasm32")]

use rustyplot_core::{
    Artist, ArtistId, Backend, Colorbar, Colormap, HeatmapSeries, ImageSeries, Interaction, Origin, Line, LineSeries, LineStyle, Marker, MarkerStyle, MaskStyle, MaskedCells, ErrorBars, ErrorRange, MaskedLine,
    Button, EventKind, Modifiers, Picker, PointerEvent, PointerInput,
    Scene, ScatterSeries, Side, Size, View2d, Viewport,
};
use std::collections::VecDeque;
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Warn);
}

fn pointer_input(px: f32, py: f32, button: u8, modifiers: u8, time_ms: f64) -> Option<PointerInput> {
    let button = match button {
        0 => Button::Left,
        1 => Button::Middle,
        2 => Button::Right,
        _ => return None,
    };
    Some(PointerInput { px, py, button, modifiers: Modifiers(modifiers), time_ms })
}

/// Most events held for `next_event` before the oldest are dropped.
const MAX_QUEUED_EVENTS: usize = 4096;
/// Subscription bits of press, release and click.
const BUTTON_MASK: u16 = 0b111;
/// Subscription bits of move, enter and leave.
const HOVER_MASK: u16 = 0b111000;

fn kind_code(kind: EventKind) -> u8 {
    match kind {
        EventKind::Press => 0,
        EventKind::Release => 1,
        EventKind::Click => 2,
        EventKind::Move => 3,
        EventKind::Enter => 4,
        EventKind::Leave => 5,
        EventKind::Scroll => 6,
        EventKind::KeyPress => 7,
        EventKind::KeyRelease => 8,
        EventKind::DragStart => 9,
        EventKind::Drag => 10,
        EventKind::DragEnd => 11,
    }
}

fn encode_event(e: &PointerEvent) -> Vec<f64> {
    let (x, y) = e.data.map_or((f64::NAN, f64::NAN), |(x, y)| (x as f64, y as f64));
    let mut v = vec![
        kind_code(e.kind) as f64,
        e.axes.map_or(-1.0, |a| a as f64),
        x,
        y,
        e.px as f64,
        e.py as f64,
        match e.button {
            Some(Button::Left) => 0.0,
            Some(Button::Middle) => 1.0,
            Some(Button::Right) => 2.0,
            None => -1.0,
        },
        e.modifiers.0 as f64,
        e.clicks as f64,
        e.hits.len() as f64,
        e.scroll.0 as f64,
        e.scroll.1 as f64,
    ];
    for h in &e.hits {
        v.extend([h.artist.0 as f64, h.index as f64, h.x as f64, h.y as f64]);
    }
    if let Some(key) = &e.key {
        v.extend(key.encode_utf16().map(f64::from));
    }
    v
}

#[wasm_bindgen]
pub struct Plot {
    renderer: rustyplot_render::Renderer,
    scene: Scene,
    interaction: Interaction,
    events: VecDeque<Vec<f64>>,
    /// Bit per event kind code (press 0 ... leave 5) someone listens to.
    subscribed: u16,
    /// Whether any artist is draggable, so a press needs the core.
    grabbable: bool,
    revision: u64,
}

/// Builds the style of masked cells or points: a flat colour (4 elements),
/// a colormap name, or neither (`None`, masked data stays hidden).
fn mask_style(color: &[f32], cmap: &str) -> Result<Option<MaskStyle>, JsError> {
    match (color.len(), cmap) {
        (0, "") => Ok(None),
        (4, "") => Ok(Some(MaskStyle::Color([color[0], color[1], color[2], color[3]]))),
        (0, name) => Colormap::from_name(name)
            .map(|c| Some(MaskStyle::Cmap(c)))
            .ok_or_else(|| JsError::new(&format!("unknown colormap {name:?}; available: {}", Colormap::names()))),
        _ => Err(JsError::new("give a masked colour (4 elements) or a masked colormap, not both")),
    }
}

/// The data under a mask, kept only when a style says to draw it.
fn masked_cells(values: &[f32], color: &[f32], cmap: &str) -> Result<Option<MaskedCells>, JsError> {
    if values.is_empty() {
        return Ok(None);
    }
    Ok(mask_style(color, cmap)?.map(|style| MaskedCells { values: values.to_vec(), style }))
}

fn axes_index(scene: &Scene, axes: usize) -> Result<usize, JsError> {
    if axes >= scene.axes.len() {
        return Err(JsError::new(&format!(
            "axes index {axes} out of range (figure has {})",
            scene.axes.len()
        )));
    }
    Ok(axes)
}

impl Plot {
    fn refresh_grabbable(&mut self) {
        self.grabbable = self.scene.axes.iter().any(|a| !a.draggables.is_empty());
    }

    fn set_artist(&mut self, axes: usize, id: u32, artist: Artist) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        artist.validate().map_err(|e| JsError::new(&e.to_string()))?;
        // Python replaced the data, so a point held from the old data is let go quietly.
        self.interaction.stop_point_drag(Some(ArtistId(id)), &self.scene);
        self.scene.axes[idx].set_artist(ArtistId(id), artist);
        self.revision += 1;
        self.renderer.upload(&self.scene, self.revision);
        Ok(())
    }
}

#[wasm_bindgen]
impl Plot {
    fn queue(&mut self, e: &PointerEvent) {
        if self.subscribed & (1 << kind_code(e.kind)) != 0 {
            // A consumer that stops draining loses the oldest events rather
            // than growing the queue without bound.
            // Only the latest position of a drag matters, so a slow consumer
            // never builds a backlog of them.
            let drag = kind_code(EventKind::Drag);
            if kind_code(e.kind) == drag && self.events.back().is_some_and(|b| b[0] == drag as f64) {
                self.events.pop_back();
            }
            if self.events.len() >= MAX_QUEUED_EVENTS {
                self.events.pop_front();
            }
            self.events.push_back(encode_event(e));
        }
    }

    /// Create a figure with an `nrows x ncols` grid of axes, bound to a canvas.
    /// Async because adapter selection is async on the web.
    ///
    /// `use_webgpu` must reflect what the page has already established is available:
    /// attaching binds the canvas to one context type permanently, so there is no
    /// second chance to try the other backend.
    pub async fn attach(
        canvas: HtmlCanvasElement,
        use_webgpu: bool,
        nrows: usize,
        ncols: usize,
    ) -> Result<Plot, JsError> {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);

        let backends = if use_webgpu {
            wgpu::Backends::BROWSER_WEBGPU
        } else {
            wgpu::Backends::GL
        };
        let instance = rustyplot_render::create_instance(backends);
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| {
                JsError::new(&format!(
                    "could not create a {} surface: {e}",
                    if use_webgpu { "WebGPU" } else { "WebGL2" }
                ))
            })?;
        let renderer = rustyplot_render::Renderer::new(&instance, surface, width, height)
            .await
            .map_err(|e| {
                JsError::new(&format!(
                    "{e} (requested backend: {})",
                    if use_webgpu { "WebGPU" } else { "WebGL2" }
                ))
            })?;

        let mut scene = Scene::grid(nrows, ncols);
        scene.layout(Viewport::new(width as f32, height as f32));

        Ok(Self {
            renderer,
            scene,
            interaction: Interaction::new(),
            events: VecDeque::new(),
            subscribed: 0,
            grabbable: false,
            revision: 0,
        })
    }

    /// Insert or replace the scatter artist `id` in one axes. `color` is a
    /// flat RGBA array of length `4 * n`. If `values` is non-empty (length
    /// `n`) the points are coloured by mapping it through `cmap` between
    /// `vmin` and `vmax` (`None` follows the data) and `color` is ignored.
    /// Replacing keeps the artist's draw order; the view is never touched
    /// (call `autoscale` for that).
    #[allow(clippy::too_many_arguments)]
    pub fn set_scatter(
        &mut self,
        axes: usize,
        id: u32,
        x: &[f32],
        y: &[f32],
        size: &[f32],
        color: &[f32],
        values: &[f32],
        cmap: &str,
        vmin: Option<f32>,
        vmax: Option<f32>,
        masked_values: &[f32],
        mask_color: &[f32],
        mask_cmap: &str,
    ) -> Result<(), JsError> {
        let n = x.len();
        let mapped = !values.is_empty();
        let colors_ok = if mapped { values.len() == n } else { color.len() == 4 * n };
        if y.len() != n || size.len() != n || !colors_ok {
            return Err(JsError::new(&format!(
                "inconsistent array lengths: x={n}, y={}, size={}, color={} (expected {}), values={}",
                y.len(),
                size.len(),
                color.len(),
                4 * n,
                values.len()
            )));
        }
        let cmap = Colormap::from_name(cmap).ok_or_else(|| {
            JsError::new(&format!("unknown colormap {cmap:?}; available: {}", Colormap::names()))
        })?;
        self.set_artist(
            axes,
            id,
            Artist::Scatter(ScatterSeries {
                x: x.to_vec(),
                y: y.to_vec(),
                size: size.to_vec(),
                color: if mapped {
                    Vec::new()
                } else {
                    color.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
                },
                values: mapped.then(|| values.to_vec()),
                masked: masked_cells(masked_values, mask_color, mask_cmap)?,
                cmap,
                vmin,
                vmax,
            }),
        )
    }

    /// Insert or replace the line artist `id` in one axes. `color` is one
    /// RGBA colour (4 elements). `line_style` is `""` for no line, `"solid"`
    /// or `"dashed"`; `marker` is `""` for none or `"o"` for a circle. At
    /// least one of the two should be non-empty for anything to be visible.
    #[allow(clippy::too_many_arguments)]
    pub fn set_line(
        &mut self,
        axes: usize,
        id: u32,
        x: &[f32],
        y: &[f32],
        color: &[f32],
        width: f32,
        line_style: &str,
        marker: &str,
        marker_size: f32,
        masked_active: bool,
        masked_style: &str,
        masked_width: Option<f32>,
        masked_color: &[f32],
        masked_marker: &str,
        under_x: &[f32],
        under_y: &[f32],
        xerr_lower: &[f32],
        xerr_upper: &[f32],
        yerr_lower: &[f32],
        yerr_upper: &[f32],
        errorbar_width: f32,
        errorbar_color: &[f32],
        errorbar_cap: f32,
    ) -> Result<(), JsError> {
        if color.len() != 4 {
            return Err(JsError::new(&format!(
                "`color` has {} elements but a line takes a single RGBA colour (4 elements)",
                color.len()
            )));
        }
        let line = match line_style {
            "" => None,
            "solid" => Some(Line {
                width,
                style: LineStyle::Solid,
            }),
            "dashed" => Some(Line {
                width,
                style: LineStyle::Dashed,
            }),
            other => {
                return Err(JsError::new(&format!(
                    "unsupported line style '{other}'; supported styles are: \"solid\", \"dashed\", or \"\" for no line"
                )));
            }
        };
        let marker = match marker {
            "" => None,
            "o" => Some(Marker {
                style: MarkerStyle::Circle,
                size: marker_size,
            }),
            other => {
                return Err(JsError::new(&format!(
                    "unsupported marker style '{other}'; supported styles are: \"o\" (circle), or \"\" for no marker"
                )));
            }
        };
        let masked = if masked_active {
            Some(MaskedLine {
                color: match masked_color.len() {
                    0 => None,
                    4 => Some([masked_color[0], masked_color[1], masked_color[2], masked_color[3]]),
                    n => return Err(JsError::new(&format!("a masked colour has 4 elements, got {n}"))),
                },
                width: masked_width,
                style: match masked_style {
                    "" => None,
                    "solid" => Some(LineStyle::Solid),
                    "dashed" => Some(LineStyle::Dashed),
                    other => {
                        return Err(JsError::new(&format!(
                            "unsupported masked line style '{other}'; supported styles are: \"solid\", \"dashed\""
                        )));
                    }
                },
                marker: match masked_marker {
                    "" => None,
                    "o" => Some(MarkerStyle::Circle),
                    other => {
                        return Err(JsError::new(&format!(
                            "unsupported masked marker style '{other}'; supported styles are: \"o\" (circle)"
                        )));
                    }
                },
                flags: Vec::new(),
            })
        } else {
            None
        };
        let range = |lower: &[f32], upper: &[f32]| {
            (!lower.is_empty() || !upper.is_empty())
                .then(|| ErrorRange { lower: lower.to_vec(), upper: upper.to_vec() })
        };
        let (x_range, y_range) = (range(xerr_lower, xerr_upper), range(yerr_lower, yerr_upper));
        let errors = if x_range.is_some() || y_range.is_some() {
            Some(ErrorBars {
                x: x_range,
                y: y_range,
                width: errorbar_width,
                color: match errorbar_color.len() {
                    0 => None,
                    4 => Some([errorbar_color[0], errorbar_color[1], errorbar_color[2], errorbar_color[3]]),
                    n => return Err(JsError::new(&format!("an error bar colour has 4 elements, got {n}"))),
                },
                cap: errorbar_cap,
            })
        } else {
            None
        };
        let mut series = LineSeries {
            errors,
            masked: None,
            x: x.to_vec(),
            y: y.to_vec(),
            color: [color[0], color[1], color[2], color[3]],
            line,
            marker,
        };
        if let Some(style) = masked {
            series.validate().map_err(|e| JsError::new(&e.to_string()))?;
            for (name, under) in [("under_x", under_x), ("under_y", under_y)] {
                if !under.is_empty() && under.len() != series.len() {
                    return Err(JsError::new(&format!(
                        "`{name}` has {} elements but the line has {} points",
                        under.len(),
                        series.len()
                    )));
                }
            }
            series.reveal_masked(under_x, under_y, style);
        }
        self.set_artist(
            axes,
            id,
            Artist::Line(series),
        )
    }

    /// Insert or replace the image artist `id` in one axes. `z` is `ny * nx`
    /// row-major values; `extent` is `[left, right, bottom, top]`; `origin`
    /// is `"lower"` or `"upper"`. `vmin`/`vmax` of `None` follow the data.
    #[allow(clippy::too_many_arguments)]
    pub fn set_image(
        &mut self,
        axes: usize,
        id: u32,
        z: &[f32],
        ny: usize,
        nx: usize,
        extent: &[f32],
        origin: &str,
        cmap: &str,
        vmin: Option<f32>,
        vmax: Option<f32>,
        masked_values: &[f32],
        mask_color: &[f32],
        mask_cmap: &str,
    ) -> Result<(), JsError> {
        let origin = match origin {
            "lower" => Origin::Lower,
            "upper" => Origin::Upper,
            other => {
                return Err(JsError::new(&format!(
                    "origin must be \"lower\" or \"upper\", got {other:?}"
                )));
            }
        };
        let cmap = Colormap::from_name(cmap).ok_or_else(|| {
            JsError::new(&format!(
                "unknown colormap {cmap:?}; available: {}",
                Colormap::names()
            ))
        })?;
        let extent: [f32; 4] = extent
            .try_into()
            .map_err(|_| JsError::new("extent must have 4 elements"))?;
        let max = self.renderer.max_image_dimension();
        if nx > max || ny > max {
            return Err(JsError::new(&format!(
                "a {ny} x {nx} image exceeds this GPU's texture limit of {max} pixels per side; \
                 reduce it first, for example by block-averaging with z.reshape(...).mean(...)"
            )));
        }
        self.set_artist(
            axes,
            id,
            Artist::Image(ImageSeries {
                z: z.to_vec(),
                nx,
                ny,
                extent,
                origin,
                cmap,
                vmin,
                vmax,
                masked: masked_cells(masked_values, mask_color, mask_cmap)?,
            }),
        )
    }

    /// Insert or replace the heatmap artist `id` in one axes. `z` is `ny * nx`
    /// row-major values. `x` and `y` are cell centres (`nx`, `ny` values) or
    /// edges (`nx + 1`, `ny + 1`), ascending or descending.
    #[allow(clippy::too_many_arguments)]
    pub fn set_heatmap(
        &mut self,
        axes: usize,
        id: u32,
        z: &[f32],
        ny: usize,
        nx: usize,
        x: &[f32],
        y: &[f32],
        cmap: &str,
        vmin: Option<f32>,
        vmax: Option<f32>,
        masked_values: &[f32],
        mask_color: &[f32],
        mask_cmap: &str,
    ) -> Result<(), JsError> {
        let cmap = Colormap::from_name(cmap).ok_or_else(|| {
            JsError::new(&format!(
                "unknown colormap {cmap:?}; available: {}",
                Colormap::names()
            ))
        })?;
        // Edge textures have one more texel than there are cells.
        let max = self.renderer.max_image_dimension();
        if nx >= max || ny >= max {
            return Err(JsError::new(&format!(
                "a {ny} x {nx} heatmap exceeds this GPU's texture limit of {max} texels per side; \
                 reduce it first, for example by block-averaging with z.reshape(...).mean(...)"
            )));
        }
        let mut heatmap = HeatmapSeries::new(z.to_vec(), nx, ny, x, y)?;
        heatmap.cmap = cmap;
        heatmap.vmin = vmin;
        heatmap.vmax = vmax;
        heatmap.masked = masked_cells(masked_values, mask_color, mask_cmap)?;
        self.set_artist(axes, id, Artist::Heatmap(heatmap))
    }

    /// Like `set_heatmap`, for a curvilinear grid: `x` and `y` are 2-D arrays
    /// of `(rows, cols)`, flattened row-major, either `(ny, nx)` cell centres
    /// or `(ny + 1, nx + 1)` cell corners.
    #[allow(clippy::too_many_arguments)]
    pub fn set_heatmap_mesh(
        &mut self,
        axes: usize,
        id: u32,
        z: &[f32],
        ny: usize,
        nx: usize,
        x: &[f32],
        y: &[f32],
        rows: usize,
        cols: usize,
        cmap: &str,
        vmin: Option<f32>,
        vmax: Option<f32>,
        masked_values: &[f32],
        mask_color: &[f32],
        mask_cmap: &str,
    ) -> Result<(), JsError> {
        let max = self.renderer.max_image_dimension();
        if nx >= max || ny >= max {
            return Err(JsError::new(&format!(
                "a {ny} x {nx} heatmap exceeds this GPU's texture limit of {max} texels per side; \
                 reduce it first, for example by block-averaging with z.reshape(...).mean(...)"
            )));
        }
        let mut heatmap = HeatmapSeries::curvilinear(z.to_vec(), nx, ny, x, y, (rows, cols))?;
        heatmap.cmap = Colormap::from_name(cmap).ok_or_else(|| {
            JsError::new(&format!(
                "unknown colormap {cmap:?}; available: {}",
                Colormap::names()
            ))
        })?;
        heatmap.vmin = vmin;
        heatmap.vmax = vmax;
        heatmap.masked = masked_cells(masked_values, mask_color, mask_cmap)?;
        self.set_artist(axes, id, Artist::Heatmap(heatmap))
    }

    /// Insert or replace the colorbar `id` on one axes. It shows the colours
    /// of artist `source`, which must be an image or heatmap on that axes
    /// (otherwise nothing is drawn). `side` is `"right"`, `"left"`, `"top"` or
    /// `"bottom"`. Sizes are pixels, or fractions of the plot rect when the
    /// matching `*_fraction` flag is set.
    #[allow(clippy::too_many_arguments)]
    pub fn set_colorbar(
        &mut self,
        axes: usize,
        id: u32,
        source: u32,
        side: &str,
        width: f32,
        width_fraction: bool,
        length: f32,
        length_fraction: bool,
        pad: f32,
        label: String,
    ) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        let side = Side::from_name(side).ok_or_else(|| {
            JsError::new(&format!("colorbar side must be one of {}, got {side:?}", Side::names()))
        })?;
        let size = |v, fraction| if fraction { Size::Fraction(v) } else { Size::Px(v) };
        let mut bar = Colorbar::new(ArtistId(source), side);
        bar.thickness = size(width, width_fraction);
        bar.length = size(length, length_fraction);
        bar.pad = pad;
        bar.label = label;
        bar.validate().map_err(|e| JsError::new(&e.to_string()))?;
        self.scene.axes[idx].set_colorbar(ArtistId(id), bar);
        self.revision += 1;
        self.renderer.upload(&self.scene, self.revision);
        Ok(())
    }

    /// Remove a colorbar. Unknown ids are ignored, as for `remove_artist`.
    pub fn remove_colorbar(&mut self, axes: usize, id: u32) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        if self.scene.axes[idx].remove_colorbar(ArtistId(id)) {
            self.revision += 1;
            self.renderer.upload(&self.scene, self.revision);
        }
        Ok(())
    }

    /// Remove an artist. Unknown ids are ignored, so a removal that races
    /// with a replay of the same state is harmless.
    pub fn remove_artist(&mut self, axes: usize, id: u32) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        self.interaction.stop_point_drag(Some(ArtistId(id)), &self.scene);
        if self.scene.axes[idx].remove_artist(ArtistId(id)) {
            self.refresh_grabbable();
            self.revision += 1;
            self.renderer.upload(&self.scene, self.revision);
        }
        Ok(())
    }

    pub fn set_title(&mut self, axes: usize, text: String) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        self.scene.axes[idx].title = text;
        Ok(())
    }

    pub fn set_xlabel(&mut self, axes: usize, text: String) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        self.scene.axes[idx].xlabel = text;
        Ok(())
    }

    pub fn set_ylabel(&mut self, axes: usize, text: String) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        self.scene.axes[idx].ylabel = text;
        Ok(())
    }

    pub fn set_background(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.scene.background = [r, g, b, a];
    }

    /// Fits the view to the current data and re-uploads.
    ///
    /// The re-upload matters for lines specifically: dash phase is baked
    /// into the instance buffer at upload time as a *screen-space* arc
    /// length (see `Renderer::upload`), computed from the axes' current
    /// view. `add_line`/`clear_lines` upload immediately, before the
    /// frontend calls `autoscale` to fit the view to the new data, so that
    /// baked arc length is wrong -- distances measured against the old
    /// (often default, unrelated-to-the-data) view -- and dash/gap spacing
    /// comes out wildly off. Re-uploading here, after the view is fitted,
    /// bakes the arc length against the view that will actually be
    /// rendered with. Scatter points have no such view-dependent baked
    /// state, so this only matters for lines, but re-uploading unconditionally
    /// is simplest and cheap enough not to bother skipping it otherwise.
    pub fn autoscale(&mut self, axes: usize) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        self.scene.axes[idx].autoscale(0.05);
        self.renderer.upload(&self.scene, self.revision);
        Ok(())
    }

    /// Resets every axes to fit its own current data: the toolbar's Home
    /// button. Equivalent to calling `autoscale` on each axes in turn (see
    /// its doc comment for why the re-upload matters for lines).
    pub fn home(&mut self) {
        for idx in 0..self.scene.axes.len() {
            self.scene.axes[idx].autoscale(0.05);
        }
        self.renderer.upload(&self.scene, self.revision);
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.renderer.resize(width, height);
    }

    /// A pointer button went down. `button` is the DOM `MouseEvent.button`
    /// (0 left, 1 middle, 2 right), `modifiers` a bitmask of shift 1, ctrl 2,
    /// alt 4, meta 8. Events for callbacks are queued for [`Plot::next_event`].
    pub fn press(&mut self, px: f32, py: f32, button: u8, modifiers: u8, time_ms: f64) {
        let Some(input) = pointer_input(px, py, button, modifiers, time_ms) else {
            return;
        };
        // With nobody listening only a tool's left button needs the core.
        let tool_press = input.button == Button::Left && self.interaction.mode().is_some();
        let grabbing = input.button == Button::Left && !tool_press && self.grabbable;
        if self.subscribed & BUTTON_MASK == 0 && !tool_press && !grabbing {
            return;
        }
        if let Some(e) = self.interaction.press(input, &self.scene) {
            self.queue(&e);
        }
    }

    /// A pointer button came up. Returns `true` if a tool drag ended, so the
    /// caller should sync the view and redraw.
    pub fn release(&mut self, px: f32, py: f32, button: u8, modifiers: u8, time_ms: f64) -> bool {
        let Some(input) = pointer_input(px, py, button, modifiers, time_ms) else {
            return false;
        };
        let was_dragging = self.interaction.is_dragging();
        if self.subscribed & BUTTON_MASK == 0 && !was_dragging && !self.interaction.has_point_drag() {
            return false;
        }
        for e in self.interaction.release(input, &mut self.scene) {
            self.queue(&e);
        }
        was_dragging
    }

    /// The pointer moved with no button handled by a tool. Reports move,
    /// enter and leave; cheap to call, but frontends should skip it when
    /// none of those are subscribed (`set_subscriptions`) and throttle it.
    pub fn hover(&mut self, px: f32, py: f32, modifiers: u8) {
        if self.subscribed & HOVER_MASK == 0 {
            return;
        }
        for e in self.interaction.hover(px, py, Modifiers(modifiers), &self.scene) {
            self.queue(&e);
        }
    }

    /// A key went down (`pressed`) or up, with the pointer's last position;
    /// `inside` says whether it is over the canvas. Queued like the pointer
    /// events, and does nothing unless a key event is subscribed.
    pub fn key(&mut self, pressed: bool, key: &str, px: f32, py: f32, inside: bool, modifiers: u8) {
        let kind = if pressed { EventKind::KeyPress } else { EventKind::KeyRelease };
        if self.subscribed & (1 << kind_code(kind)) == 0 {
            return;
        }
        let e = self.interaction.key(pressed, key.to_owned(), px, py, inside, Modifiers(modifiers), &self.scene);
        self.queue(&e);
    }

    /// The pointer left the canvas.
    pub fn pointer_leave(&mut self, px: f32, py: f32, modifiers: u8) {
        if let Some(e) = self.interaction.leave_canvas(px, py, Modifiers(modifiers), &self.scene) {
            self.queue(&e);
        }
    }

    /// Declare which events to queue: bit `n` for kind code `n` (press 0,
    /// release 1, click 2, move 3, enter 4, leave 5, scroll 6, key press 7,
    /// key release 8, drag start 9, drag 10, drag end 11).
    pub fn set_subscriptions(&mut self, mask: u16) {
        self.subscribed = mask;
        if mask & BUTTON_MASK == 0 {
            self.interaction.clear_gesture();
        }
        if mask & HOVER_MASK == 0 {
            self.interaction.clear_hover();
        }
        if mask == 0 {
            self.events.clear();
        }
    }

    /// Pops the oldest queued pointer event, flat-encoded as
    /// `[kind, axes, x, y, px, py, button, modifiers, clicks, n_hits,
    /// scroll_x, scroll_y, (artist, index, x, y) * n_hits, key...]` with kind
    /// 0 press, 1 release, 2 click, 3 move, 4 enter, 5 leave, 6 scroll, 7 key
    /// press, 8 key release, 9 drag start, 10 drag, 11 drag end; a key is its UTF-16 code units;
    /// `axes` -1 and `x`/`y` NaN outside every axes.
    pub fn next_event(&mut self) -> Option<Box<[f64]>> {
        self.events.pop_front().map(Vec::into_boxed_slice)
    }

    /// Make an artist hit-testable by mouse events. `radius` overrides the
    /// default tolerance (marker radius plus a few pixels).
    pub fn set_picker(&mut self, axes: usize, id: u32, enabled: bool, radius: Option<f32>) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        let picker = enabled.then_some(radius.map_or(Picker::Auto, Picker::Radius));
        self.scene.axes[idx].set_picker(ArtistId(id), picker);
        Ok(())
    }

    /// Returns `true` when the view, the box-zoom marquee or a dragged point
    /// changed and the caller should redraw.
    pub fn pointer_move(&mut self, px: f32, py: f32, modifiers: u8) -> bool {
        let moved = self.interaction.pointer_move(px, py, &mut self.scene);
        if !self.interaction.has_point_drag() {
            return moved;
        }
        let events = self.interaction.drag_points(px, py, Modifiers(modifiers), &mut self.scene);
        for e in &events {
            self.queue(e);
        }
        if events.is_empty() {
            return moved;
        }
        self.renderer.upload(&self.scene, self.revision);
        true
    }

    /// Let the left button drag this artist's points (see `set_picker`, which
    /// it also needs, to be found). The point moves here; callbacks only hear
    /// of it through `drag_start`, `drag` and `drag_end` events.
    pub fn set_draggable(&mut self, axes: usize, id: u32, enabled: bool) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        if !enabled {
            if let Some(e) = self.interaction.stop_point_drag(Some(ArtistId(id)), &self.scene) {
                self.queue(&e);
            }
        }
        self.scene.axes[idx].set_draggable(ArtistId(id), enabled);
        self.refresh_grabbable();
        Ok(())
    }

    /// Returns `true` if the gesture was a click rather than a drag.
    pub fn pointer_up(&mut self, px: f32, py: f32) -> bool {
        self.interaction.pointer_up(px, py, &mut self.scene)
    }

    /// Aborts a drag in progress (e.g. on `pointercancel`) without applying
    /// a box-zoom or counting it as a click.
    pub fn cancel(&mut self, px: f32, py: f32) {
        if let Some(e) = self.interaction.cancel(px, py, &self.scene) {
            self.queue(&e);
        }
    }

    /// The wheel scrolled by `(dx, dy)` pixels. Returns `true` if the pan/zoom
    /// tool zoomed with it (so the caller should redraw, sync the view and
    /// stop the page scrolling); otherwise a `scroll` event is queued if
    /// someone subscribed to it.
    pub fn scroll(&mut self, px: f32, py: f32, dx: f32, dy: f32, modifiers: u8) -> bool {
        let want = self.subscribed & (1 << kind_code(EventKind::Scroll)) != 0;
        let (zoomed, event) =
            self.interaction.scroll(px, py, (dx, dy), Modifiers(modifiers), want, &mut self.scene);
        if let Some(e) = event {
            self.queue(&e);
        }
        zoomed
    }

    /// Sets the active toolbar tool: `"pan_zoom"`, `"box_zoom"`,
    /// or `""` to clear it (no drag/scroll interaction, though clicking to
    /// pick a point still works).
    pub fn set_mode(&mut self, mode: &str) -> Result<(), JsError> {
        let mode = match mode {
            "" => None,
            "pan_zoom" => Some(rustyplot_core::InteractionMode::PanZoom),
            "box_zoom" => Some(rustyplot_core::InteractionMode::BoxZoom),
            other => {
                return Err(JsError::new(&format!(
                    "unknown interaction mode {other:?}; expected \"\", \"pan_zoom\" or \"box_zoom\""
                )));
            }
        };
        if let Some(e) = self.interaction.stop_point_drag(None, &self.scene) {
            self.queue(&e);
        }
        self.interaction.set_mode(mode);
        Ok(())
    }

    /// One axes' current view as `[x_min, x_max, y_min, y_max]`.
    pub fn view(&self, axes: usize) -> Result<Box<[f64]>, JsError> {
        let idx = axes_index(&self.scene, axes)?;
        let v = self.scene.axes[idx].view;
        Ok(Box::new([v.x_min as f64, v.x_max as f64, v.y_min as f64, v.y_max as f64]))
    }

    pub fn set_view(
        &mut self,
        axes: usize,
        x_min: f32,
        x_max: f32,
        y_min: f32,
        y_max: f32,
    ) -> Result<(), JsError> {
        let idx = axes_index(&self.scene, axes)?;
        self.scene.axes[idx].view = View2d::new(x_min, x_max, y_min, y_max);
        Ok(())
    }

    pub fn point_count(&self) -> u32 {
        self.scene.point_count() as u32
    }

    pub fn draw(&mut self) -> Result<(), JsError> {
        self.scene.layout(self.renderer.viewport());
        // Layout can change axes rects (canvas resize, e.g. the very first
        // resize as a notebook's CSS sizing settles after `attach`), and
        // dash phase is baked as *screen-space* arc length -- a function of
        // the rect, same as zoom. Rebaking here, unconditionally, covers
        // every case that can invalidate it (resize, zoom, pan does not
        // since it's a pure translation but rebaking anyway is cheap) in
        // one place, since `draw` itself only runs on discrete UI events,
        // not a continuous per-frame loop -- see `Renderer::rebake_dash_phase`.
        self.renderer.rebake_dash_phase(&self.scene);
        self.renderer.set_marquee(
            self.interaction
                .drag_rect()
                .map(|(_, x, y, w, h)| (x, y, w, h)),
        );
        self.renderer
            .draw(&self.scene)
            .map_err(|e| JsError::new(&e.to_string()))
    }
}
