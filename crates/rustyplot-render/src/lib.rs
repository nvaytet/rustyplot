//! wgpu implementation of [`rustyplot_core::Backend`].
//!
//! Runs unchanged on native (Vulkan/Metal/DX12) and in the browser (WebGPU, or
//! WebGL2 where WebGPU is unavailable).

mod chrome;
mod image;
mod text;

use bytemuck::{Pod, Zeroable};
use rustyplot_core::{ArtistId, Axes2d, Backend, Line, LineSeries, LineStyle, MaskStyle, Rect, Scene, ScatterSeries, View2d, Viewport};
use wgpu::util::DeviceExt;

use chrome::ChromeInstance;
use image::{Grid, ImageGpu, ImagePipeline, gradient_values};
use text::TextPipeline;

#[derive(Debug)]
pub enum RenderError {
    NoAdapter,
    NoDevice(wgpu::RequestDeviceError),
    SurfaceUnavailable,
    CreateSurface(wgpu::CreateSurfaceError),
}

impl core::fmt::Display for RenderError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoAdapter => write!(
                f,
                "no suitable GPU adapter found (on the web this means neither WebGPU nor WebGL2 is available)"
            ),
            Self::NoDevice(e) => write!(f, "could not create a GPU device: {e}"),
            Self::SurfaceUnavailable => {
                write!(f, "could not acquire a surface texture, even after reconfiguring")
            }
            Self::CreateSurface(e) => write!(f, "could not create a surface: {e}"),
        }
    }
}

impl core::error::Error for RenderError {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniforms {
    scale: [f32; 2],
    offset: [f32; 2],
    viewport: [f32; 2],
    _pad: [f32; 2],
}

impl Uniforms {
    fn new(view: &View2d, vp: Viewport) -> Self {
        Self {
            scale: view.scale(),
            offset: view.offset(),
            viewport: [vp.width, vp.height],
            _pad: [0.0; 2],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ChromeUniforms {
    viewport: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RotateInstance {
    /// Destination (already-rotated) rect in canvas-absolute pixels.
    rect: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PointInstance {
    center: [f32; 2],
    size: f32,
    color: [f32; 4],
    /// The scalar of a colormapped point; unused (zero) otherwise.
    value: f32,
    /// 1 for a masked point drawn in its mask style, whose `value` is the
    /// data under the mask; 0 otherwise.
    masked: f32,
}

/// How a run of scatter instances is coloured; see `scatter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ScatterParams {
    clim: [f32; 2],
    pre: f32,
    cmap: u32,
    mapped: u32,
    /// How masked points are coloured: 0 not at all, 1 `mcolor`, 2 `mcmap`.
    mmode: u32,
    mcmap: u32,
    _pad: u32,
    mcolor: [f32; 4],
}

/// A contiguous run of an axes' scatter instances drawn with one colouring.
/// `None` is the shared plain (per-instance colour) group.
struct ScatterDraw {
    range: std::ops::Range<u32>,
    params: Option<wgpu::BindGroup>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LineInstance {
    start: [f32; 2],
    end: [f32; 2],
    width: f32,
    dashed: f32,
    color: [f32; 4],
    /// Cumulative screen-space arc length (pixels) from the start of this
    /// polyline up to `start`/`end`, measured once at upload time. Used only
    /// for the dash phase, so it stays continuous along a whole polyline
    /// instead of restarting at every segment (which, for short segments --
    /// the common case with dense data -- meant most segments were shorter
    /// than one dash and the pattern barely showed). It goes stale in scale
    /// as the user zooms after upload (recomputing it every frame would mean
    /// re-uploading on every pan/zoom, not just on data changes); direction,
    /// width and the segment's own live length still use the current view,
    /// so line thickness and position stay exact even though the dash
    /// spacing may drift slightly until the next `upload`.
    start_t: f32,
    end_t: f32,
}

/// Per-axes GPU state for the scatter pipeline.
///
/// Each axes gets its own uniform buffer (rather than sharing one and
/// rewriting it between draws) because `queue.write_buffer` calls made before
/// a single `queue.submit()` all land before any of that submission's draw
/// calls execute, not interleaved with them; a shared buffer would end up
/// holding only the last axes' transform for every draw in the frame.
struct AxesGpu {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buffer: Option<wgpu::Buffer>,
    instance_count: u32,
    /// Instances the allocated `instance_buffer` can hold, which is `>=`
    /// `instance_count`: a buffer is reused (written in place) whenever the
    /// new data fits, and only reallocated when it grows past this. That
    /// matters for animated updates -- a slider redrawing the same series
    /// at the same length every frame -- where reallocating a GPU buffer
    /// per update would dominate the cost of the update itself.
    instance_capacity: usize,
    scatter_draws: Vec<ScatterDraw>,
    /// Line-segment instances. Uses the same uniform buffer/bind group as
    /// scatter above -- `Uniforms` (scale/offset/viewport) is identical for
    /// both pipelines, so no separate per-axes GPU resource is needed for it.
    line_instance_buffer: Option<wgpu::Buffer>,
    line_instance_count: u32,
    line_instance_capacity: usize,
    /// The `(view, rect)` last used to bake `line_instance_buffer`'s dash
    /// phase, so `rebake_dash_phase` (called on every `draw`, since draws
    /// happen only on discrete UI events, not a per-frame loop) can skip
    /// the rebuild-and-upload entirely when neither has changed -- e.g. a
    /// redraw triggered by an unrelated label/title update, or a pan (which
    /// changes neither: it's a pure translation, screen-space distances are
    /// unaffected).
    dash_phase_view: Option<(View2d, Rect)>,
    images: Vec<ImageGpu>,
    bars: Vec<BarGpu>,
}

/// One colorbar's strip: a gradient image with a transform of its own, since
/// it is drawn into the strip rather than the axes' plot area.
struct BarGpu {
    id: ArtistId,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    images: Vec<ImageGpu>,
}

impl AxesGpu {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("axes uniforms"),
            contents: bytemuck::bytes_of(&Uniforms::new(&View2d::default(), Viewport::default())),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("axes uniform bind group"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        Self {
            uniform_buffer,
            bind_group,
            instance_buffer: None,
            instance_count: 0,
            instance_capacity: 0,
            scatter_draws: Vec::new(),
            line_instance_buffer: None,
            line_instance_count: 0,
            line_instance_capacity: 0,
            dash_phase_view: None,
            images: Vec::new(),
            bars: Vec::new(),
        }
    }
}

/// Whether a point has a position to draw at. Masked data reaches the
/// renderer as NaN, which would otherwise corrupt the vertices around it.
fn is_plotted(x: f32, y: f32) -> bool {
    x.is_finite() && y.is_finite()
}

/// How the stroke touching point `i` of a line looks.
#[derive(Clone, Copy)]
struct Stroke {
    width: f32,
    dashed: bool,
    color: [f32; 4],
}

fn stroke_at(l: &LineSeries, line: &Line, i: usize) -> Stroke {
    let base = Stroke { width: line.width, dashed: matches!(line.style, LineStyle::Dashed), color: l.color };
    match &l.masked {
        Some(m) if l.is_masked(i) => Stroke {
            width: m.width.unwrap_or(base.width),
            dashed: m.style.map_or(base.dashed, |s| matches!(s, LineStyle::Dashed)),
            color: m.color.unwrap_or(base.color),
        },
        _ => base,
    }
}

/// Error bars as solid segments, caps included. A cap has a fixed length in
/// pixels, so everything is laid out in screen space at the view current
/// right now; `rebake_dash_phase` rebuilds it whenever the view changes, like
/// dashes. The count depends on the data alone, which that in-place rewrite
/// needs. Ends and caps are snapped to whole pixels, since a one-pixel stroke
/// straddling two pixels looks fainter and wider than one that does not, and
/// neighbouring bars would then differ.
fn push_error_bars(axes: &Axes2d, l: &LineSeries, out: &mut Vec<LineInstance>) {
    let Some(e) = &l.errors else { return };
    let (rect, view) = (&axes.rect, &axes.view);
    let width = e.width.round().max(1.0);
    // The centre of an odd-width stroke sits mid-pixel, an even one on an edge.
    let off = if width as u32 % 2 == 1 { 0.5 } else { 0.0 };
    let snap = |v: f32| (v - off).round() + off;
    let (sx, sy) = (view.width() / rect.width, view.height() / rect.height);
    let px = |x: f32| snap(rect.x + (x - view.x_min) / sx);
    let py = |y: f32| snap(rect.y + (view.y_max - y) / sy);
    let to_x = |p: f32| view.x_min + (p - rect.x) * sx;
    let to_y = |p: f32| view.y_max - (p - rect.y) * sy;
    // The whole length is quantised, so an odd cap stays odd.
    let half_cap = e.cap.round() / 2.0;
    let mut push = |a: [f32; 2], b: [f32; 2], color: [f32; 4]| {
        let ends = [[to_x(a[0]), to_y(a[1])], [to_x(b[0]), to_y(b[1])]];
        out.push(LineInstance { start: ends[0], end: ends[1], width, dashed: 0.0, color, start_t: 0.0, end_t: 0.0 });
    };
    for i in (0..l.len()).filter(|&i| is_plotted(l.x[i], l.y[i])) {
        let (x, y) = (px(l.x[i]), py(l.y[i]));
        let color = e.color.unwrap_or(l.color_at(i));
        if let Some((lo, hi)) = LineSeries::error_at(&e.x, i) {
            let (a, b) = (px(l.x[i] - lo), px(l.x[i] + hi));
            push([a, y], [b, y], color);
            if half_cap > 0.0 {
                for end in [a, b] {
                    push([end, y - half_cap], [end, y + half_cap], color);
                }
            }
        }
        if let Some((lo, hi)) = LineSeries::error_at(&e.y, i) {
            let (a, b) = (py(l.y[i] - lo), py(l.y[i] + hi));
            push([x, a], [x, b], color);
            if half_cap > 0.0 {
                for end in [a, b] {
                    push([x - half_cap, end], [x + half_cap, end], color);
                }
            }
        }
    }
}

/// Whether vertex `i` of a line gets a round join. Not where the style
/// changes: a disc there would paint over the neighbouring half-segment,
/// which belongs to the other style.
fn needs_join(l: &LineSeries, i: usize) -> bool {
    let differs = |n: usize| n < l.len() && is_plotted(l.x[n], l.y[n]) && l.is_masked(n) != l.is_masked(i);
    !(i > 0 && differs(i - 1) || differs(i + 1))
}

/// Write `instances` into `buffer`, reusing the existing allocation when it
/// is large enough and reallocating only when it is not. Returns the new
/// capacity (in instances).
///
/// Reuse is what makes repeated data updates cheap: re-uploading the same
/// number of points (an animated series driven by a slider) becomes a
/// `write_buffer` into memory the GPU already has, instead of a fresh
/// allocation whose old buffer then has to be reclaimed.
fn write_instances<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    buffer: &mut Option<wgpu::Buffer>,
    capacity: &mut usize,
    instances: &[T],
) {
    if instances.is_empty() {
        // Keep the allocation: an emptied series is usually about to be
        // refilled (a slider passing through a frame with no data), and
        // `*count = 0` already stops it being drawn.
        return;
    }
    let bytes: &[u8] = bytemuck::cast_slice(instances);
    match buffer {
        Some(existing) if *capacity >= instances.len() => {
            queue.write_buffer(existing, 0, bytes);
        }
        _ => {
            *buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            }));
            *capacity = instances.len();
        }
    }
}

/// GPU renderer bound to a single surface.
pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    scatter_pipeline: wgpu::RenderPipeline,
    scatter_bind_group_layout: wgpu::BindGroupLayout,
    scatter_params_layout: wgpu::BindGroupLayout,
    /// Colouring for runs that carry their own per-instance colour.
    plain_scatter_group: wgpu::BindGroup,
    axes_gpu: Vec<AxesGpu>,

    line_pipeline: wgpu::RenderPipeline,
    image: ImagePipeline,
    chrome_pipeline: wgpu::RenderPipeline,
    chrome_uniform_buffer: wgpu::Buffer,
    chrome_bind_group: wgpu::BindGroup,
    chrome_instance_buffer: Option<wgpu::Buffer>,
    chrome_instance_capacity: usize,
    chrome_instance_count: u32,

    rotate_pipeline: wgpu::RenderPipeline,
    rotate_texture_bind_group_layout: wgpu::BindGroupLayout,
    rotate_sampler: wgpu::Sampler,

    text: TextPipeline,

    /// Bumped whenever scene data changes, to avoid re-uploading on pan/zoom.
    uploaded_revision: Option<u64>,

    /// Box-zoom drag rectangle, in figure-absolute pixels, drawn as an
    /// overlay on the next `render` call. Set via [`Renderer::set_marquee`];
    /// unrelated to the scene, so it isn't gated by `uploaded_revision`.
    marquee: Option<[f32; 4]>,
}

/// Create an instance restricted to `backends`.
///
/// Restricting matters on the web: probing a backend binds the canvas to that
/// context type for good, so a failed WebGPU probe would block the WebGL2
/// fallback. Callers decide up front which one to use.
pub fn create_instance(backends: wgpu::Backends) -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    })
}

fn scatter_params_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    lut: &wgpu::TextureView,
    params: ScatterParams,
) -> wgpu::BindGroup {
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scatter params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scatter params bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(lut) },
        ],
    })
}

fn uniform_bind_group_layout(device: &wgpu::Device, label: &str) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

impl Renderer {
    pub async fn new(
        instance: &wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| RenderError::NoAdapter)?;

        log::info!("rustyplot adapter: {:?}", adapter.get_info());

        // WebGL2 supports far less than WebGPU, so ask only for what the shader needs.
        let limits = if cfg!(target_arch = "wasm32") {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
        } else {
            wgpu::Limits::default()
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rustyplot device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(RenderError::NoDevice)?;

        let caps = surface.get_capabilities(&adapter);
        // Colours in a scene are sRGB values, like every other plotting
        // library's. A plain target stores them as given; an sRGB one would
        // encode them a second time and wash everything out.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let (scatter_pipeline, scatter_bind_group_layout, scatter_params_layout) =
            Self::create_scatter_pipeline(&device, format);
        // Lines share the scatter pipeline's uniform bind group layout: both
        // read the same `Uniforms` (scale/offset/viewport) shape.
        let line_pipeline = Self::create_line_pipeline(&device, format, &scatter_bind_group_layout);
        let image = ImagePipeline::new(&device, &queue, format, &scatter_bind_group_layout);
        let plain_scatter_group = scatter_params_group(
            &device,
            &scatter_params_layout,
            image.lut_view(),
            ScatterParams { clim: [0.0; 2], pre: 1.0, cmap: 0, mapped: 0, mmode: 0, mcmap: 0, _pad: 0, mcolor: [0.0; 4] },
        );
        let (chrome_pipeline, chrome_bind_group_layout) =
            Self::create_chrome_pipeline(&device, format);

        let chrome_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chrome uniforms"),
            contents: bytemuck::bytes_of(&ChromeUniforms {
                viewport: [width as f32, height as f32],
                _pad: [0.0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let chrome_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("chrome uniform bind group"),
            layout: &chrome_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: chrome_uniform_buffer.as_entire_binding(),
            }],
        });

        let (rotate_pipeline, rotate_texture_bind_group_layout) =
            Self::create_rotate_pipeline(&device, format, &chrome_bind_group_layout);
        let rotate_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ylabel sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let text = TextPipeline::new(&device, &queue, format);

        Ok(Self {
            surface,
            device,
            queue,
            config,
            scatter_pipeline,
            scatter_bind_group_layout,
            scatter_params_layout,
            plain_scatter_group,
            axes_gpu: Vec::new(),
            line_pipeline,
            image,
            chrome_pipeline,
            chrome_uniform_buffer,
            chrome_bind_group,
            chrome_instance_buffer: None,
            chrome_instance_capacity: 0,
            chrome_instance_count: 0,
            rotate_pipeline,
            rotate_texture_bind_group_layout,
            rotate_sampler,
            text,
            uploaded_revision: None,
            marquee: None,
        })
    }

    fn create_scatter_pipeline(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout, wgpu::BindGroupLayout) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scatter.wgsl").into()),
        });

        let bind_group_layout = uniform_bind_group_layout(device, "scatter uniform layout");
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter params layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&params_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scatter pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<PointInstance>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2,
                        1 => Float32,
                        2 => Float32x4,
                        3 => Float32,
                        4 => Float32,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        (pipeline, bind_group_layout, params_layout)
    }

    /// Reuses `uniform_bind_group_layout` (and, at draw time, the same
    /// per-axes bind group) from the scatter pipeline: both read an
    /// identical `Uniforms` shape, so no second bind group layout is needed.
    fn create_line_pipeline(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        uniform_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> wgpu::RenderPipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("line shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("line.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line pipeline layout"),
            bind_group_layouts: &[Some(uniform_bind_group_layout)],
            immediate_size: 0,
        });

        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<LineInstance>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2,
                        1 => Float32x2,
                        2 => Float32,
                        3 => Float32,
                        4 => Float32x4,
                        5 => Float32,
                        6 => Float32,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    fn create_chrome_pipeline(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chrome shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("chrome.wgsl").into()),
        });

        let bind_group_layout = uniform_bind_group_layout(device, "chrome uniform layout");

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("chrome pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("chrome pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<ChromeInstance>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4,
                        1 => Float32x4,
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        (pipeline, bind_group_layout)
    }

    /// Rotated y-label pipeline. Shares its group(0) (uniform) layout with
    /// the chrome pipeline (`chrome_bind_group_layout`) since `RotateUniforms`
    /// and `ChromeUniforms` are structurally identical, so `chrome_bind_group`
    /// can be bound directly here too; only the texture+sampler group(1) is new.
    fn create_rotate_pipeline(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        uniform_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rotate shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rotate.wgsl").into()),
        });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ylabel texture layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rotate pipeline layout"),
            bind_group_layouts: &[Some(uniform_bind_group_layout), Some(&texture_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rotate pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<RotateInstance>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        (pipeline, texture_bind_group_layout)
    }

    /// Largest width or height an image can have, from the device's texture
    /// limit. Data larger than this has to be reduced before upload.
    pub fn max_image_dimension(&self) -> usize {
        self.device.limits().max_texture_dimension_2d as usize
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    pub fn viewport(&self) -> Viewport {
        Viewport::new(self.config.width as f32, self.config.height as f32)
    }

    /// Sets (or clears, with `None`) the box-zoom drag rectangle to draw as
    /// an overlay on the next `render`. `rect` is `(x, y, width, height)` in
    /// figure-absolute pixels, matching [`Interaction::drag_rect`].
    pub fn set_marquee(&mut self, rect: Option<(f32, f32, f32, f32)>) {
        self.marquee = rect.map(|(x, y, w, h)| [x, y, w, h]);
    }

    /// Upload point data for every axes. Call only when the data changes, not
    /// on every frame (pan/zoom only change the view, not the point buffers).
    pub fn upload(&mut self, scene: &Scene, revision: u64) {
        while self.axes_gpu.len() < scene.axes.len() {
            self.axes_gpu
                .push(AxesGpu::new(&self.device, &self.scatter_bind_group_layout));
        }
        self.axes_gpu.truncate(scene.axes.len());

        for (axes, gpu) in scene.axes.iter().zip(self.axes_gpu.iter_mut()) {
            self.image
                .sync(&self.device, &self.queue, &mut gpu.images, Grid::of_axes(axes));
            Self::sync_bars(&self.device, &self.queue, &self.image, &self.scatter_bind_group_layout, axes, gpu);

            let total: usize = axes.scatters().map(ScatterSeries::len).sum();
            let mut instances: Vec<PointInstance> = Vec::with_capacity(total);
            let mut draws: Vec<ScatterDraw> = Vec::new();
            // Extend the last run when both are plain; colormapped series
            // each get a run, and a bind group, of their own.
            let run = |draws: &mut Vec<ScatterDraw>, range: std::ops::Range<u32>, params: Option<wgpu::BindGroup>| {
                match draws.last_mut() {
                    Some(last) if params.is_none() && last.params.is_none() && last.range.end == range.start => {
                        last.range.end = range.end;
                    }
                    _ if range.is_empty() => {}
                    _ => draws.push(ScatterDraw { range, params }),
                }
            };
            for s in axes.scatters() {
                let start = instances.len() as u32;
                match &s.values {
                    Some(values) => {
                        for i in 0..s.len() {
                            // A point without a value is skipped by giving it no area,
                            // unless it is masked and has a style of its own.
                            let under_mask = s.masked.as_ref().map(|m| m.values[i]).filter(|v| v.is_finite());
                            let (shown, value, masked) = match (values[i].is_finite(), under_mask) {
                                (true, _) => (true, values[i], 0.0),
                                (false, Some(v)) => (true, v, 1.0),
                                (false, None) => (false, 0.0, 0.0),
                            };
                            instances.push(PointInstance {
                                center: [s.x[i], s.y[i]],
                                size: if shown && is_plotted(s.x[i], s.y[i]) { s.size[i] } else { 0.0 },
                                color: [0.0; 4],
                                value,
                                masked,
                            });
                        }
                    }
                    None => {
                        for i in 0..s.len() {
                            instances.push(PointInstance {
                                center: [s.x[i], s.y[i]],
                                size: if s.is_visible(i) { s.size[i] } else { 0.0 },
                                color: s.color[i],
                                value: 0.0,
                                masked: 0.0,
                            });
                        }
                    }
                }
                let params = s.clim().map(|clim| {
                    let (clim, pre) = image::clim_transform(clim);
                    let (mmode, mcmap, mcolor) = match s.masked.as_ref().map(|m| m.style) {
                        None => (0, 0, [0.0; 4]),
                        Some(MaskStyle::Color(c)) => (1, 0, c),
                        Some(MaskStyle::Cmap(c)) => (2, c.index(), [0.0; 4]),
                    };
                    scatter_params_group(
                        &self.device,
                        &self.scatter_params_layout,
                        self.image.lut_view(),
                        ScatterParams { clim, pre, cmap: s.cmap.index(), mapped: 1, mmode, mcmap, _pad: 0, mcolor },
                    )
                });
                run(&mut draws, start..instances.len() as u32, params);
            }
            let tail_start = instances.len() as u32;
            // Markers reuse the scatter pipeline entirely: append them to
            // the same per-axes instance buffer, so they get circular-disc
            // rendering for free instead of needing a pipeline of their own.
            for l in axes.lines() {
                for i in (0..l.len()).filter(|&i| is_plotted(l.x[i], l.y[i])) {
                    let Some(marker) = l.marker_at(i) else {
                        continue;
                    };
                    instances.push(PointInstance {
                        center: [l.x[i], l.y[i]],
                        size: marker.size,
                        color: l.color_at(i),
                        value: 0.0,
                        masked: 0.0,
                    });
                }
            }
            // Round joins: a solid stroke is drawn as a series of flush
            // (non-extended) rectangular segments (see `line.wgsl`), which
            // leaves a visible notch or overlap at every interior vertex
            // where two segments meet at an angle. A disc the same width as
            // the stroke, centred on each vertex, covers that seam with a
            // smooth round join/cap -- reusing the scatter pipeline again,
            // the same way markers do. Skipped for dashed lines: a solid
            // disc at every vertex would fill in the gaps the dash pattern
            // is meant to show.
            for l in axes.lines() {
                let Some(line) = &l.line else {
                    continue;
                };
                for i in (0..l.len()).filter(|&i| is_plotted(l.x[i], l.y[i])) {
                    let stroke = stroke_at(l, line, i);
                    if stroke.dashed || !needs_join(l, i) {
                        continue;
                    }
                    instances.push(PointInstance {
                        center: [l.x[i], l.y[i]],
                        size: stroke.width,
                        color: stroke.color,
                        value: 0.0,
                        masked: 0.0,
                    });
                }
            }
            run(&mut draws, tail_start..instances.len() as u32, None);
            gpu.scatter_draws = draws;
            gpu.instance_count = instances.len() as u32;
            write_instances(
                &self.device,
                &self.queue,
                "scatter instances",
                &mut gpu.instance_buffer,
                &mut gpu.instance_capacity,
                &instances,
            );

            let line_instances = Self::build_line_instances(axes);
            gpu.line_instance_count = line_instances.len() as u32;
            write_instances(
                &self.device,
                &self.queue,
                "line instances",
                &mut gpu.line_instance_buffer,
                &mut gpu.line_instance_capacity,
                &line_instances,
            );
            gpu.dash_phase_view = Some((axes.view, axes.rect));
        }

        self.uploaded_revision = Some(revision);
    }

    /// Bring one axes' colorbar strips in line with its colorbars. Only those
    /// whose source is a grid are drawable; the rest get nothing.
    fn sync_bars(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: &ImagePipeline,
        layout: &wgpu::BindGroupLayout,
        axes: &Axes2d,
        gpu: &mut AxesGpu,
    ) {
        let mut old = std::mem::take(&mut gpu.bars);
        for (id, bar) in &axes.colorbars {
            if !axes.has_colour_scale(bar.source) {
                continue;
            }
            let mut slot = match old.iter().position(|b| b.id == *id) {
                Some(i) => old.swap_remove(i),
                None => {
                    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("colorbar uniforms"),
                        contents: bytemuck::bytes_of(&Uniforms::new(&View2d::default(), Viewport::default())),
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("colorbar uniform bind group"),
                        layout: layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buffer.as_entire_binding(),
                        }],
                    });
                    BarGpu { id: *id, uniform_buffer, bind_group, images: Vec::new() }
                }
            };
            let z = gradient_values();
            let grid = Grid::gradient(&z, bar.side.is_vertical(), bar.cmap().index());
            image
                .sync(device, queue, &mut slot.images, [((*id, false), grid)].into_iter());
            gpu.bars.push(slot);
        }
    }

    /// Build every `LineInstance` for one axes, including the screen-space
    /// arc length (`start_t`/`end_t`) that drives dashing -- see
    /// `LineInstance`'s doc comment. A free function of `axes` alone (no
    /// `self`) so it can be reused both by `upload` (full rebuild, called
    /// when data changes) and `rebake_dash_phase` (view-only rebuild,
    /// called on zoom, where positions/widths/colors are unchanged but the
    /// screen-space arc length is not).
    fn build_line_instances(axes: &Axes2d) -> Vec<LineInstance> {
        let mut line_instances: Vec<LineInstance> = Vec::new();
        for l in axes.lines() {
            push_error_bars(axes, l, &mut line_instances);
            let Some(line) = &l.line else {
                continue;
            };
            // Cumulative screen-space arc length up to each point, at the
            // view current right now -- see `LineInstance::start_t`.
            let vp = axes.rect.viewport();
            let mut cumulative = 0.0f32;
            let mut screen: Vec<(f32, f32)> = Vec::with_capacity(l.len());
            for i in 0..l.len() {
                screen.push(axes.view.data_to_screen(l.x[i], l.y[i], vp));
            }
            let mut last_plotted = None;
            for i in 0..l.len() {
                if !is_plotted(l.x[i], l.y[i]) {
                    continue;
                }
                let previous = last_plotted.replace(i);
                let Some(j) = previous else { continue };
                // A NaN point leaves a gap: no segment touches it, and the
                // dash pattern starts afresh after it.
                if j + 1 != i {
                    cumulative = 0.0;
                    continue;
                }
                let (sx, sy) = screen[j];
                let (ex, ey) = screen[i];
                let length = ((ex - sx).powi(2) + (ey - sy).powi(2)).sqrt();
                let (from, to) = (stroke_at(l, line, j), stroke_at(l, line, i));
                let instance = |start: [f32; 2], end: [f32; 2], stroke: Stroke, start_t: f32, end_t: f32| {
                    LineInstance {
                        start,
                        end,
                        width: stroke.width,
                        dashed: if stroke.dashed { 1.0 } else { 0.0 },
                        color: stroke.color,
                        start_t,
                        end_t,
                    }
                };
                let (a, b) = ([l.x[j], l.y[j]], [l.x[i], l.y[i]]);
                if l.is_masked(j) == l.is_masked(i) {
                    line_instances.push(instance(a, b, from, cumulative, cumulative + length));
                } else {
                    // Each end owns the half of the segment nearest to it.
                    let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
                    let half = cumulative + length / 2.0;
                    line_instances.push(instance(a, mid, from, cumulative, half));
                    line_instances.push(instance(mid, b, to, half, cumulative + length));
                }
                cumulative += length;
            }
        }
        line_instances
    }

    /// Recompute just the dash phase (`start_t`/`end_t`) of every line
    /// instance already on the GPU, and write it back in place, without
    /// touching positions, widths, colors, or any scatter/marker/join
    /// instance -- call this after a view-only change (zoom) rather than
    /// `upload`, which rebuilds everything from the scene's data and is
    /// only meant to run when the data itself changes.
    ///
    /// Dash phase is screen-space arc length (see `LineInstance`'s doc
    /// comment), so it depends on the view's *scale*, which a wheel zoom
    /// changes on every tick -- unlike a pan/drag, which is a pure
    /// translation and leaves every screen-space distance, and so the dash
    /// phase, unchanged. Rebaking here keeps dashes pixel-accurate through
    /// zooming (matching matplotlib) at a fraction of a full re-upload's
    /// cost: no point data is re-walked for scatter/markers/joins, and the
    /// line buffer is overwritten in place rather than reallocated, since
    /// its length cannot change (the same series, same point count).
    pub fn rebake_dash_phase(&mut self, scene: &Scene) {
        for (axes, gpu) in scene.axes.iter().zip(self.axes_gpu.iter_mut()) {
            let Some(buffer) = &gpu.line_instance_buffer else {
                continue;
            };
            // A buffer can outlive the data that filled it (see
            // `write_instances`, which keeps the allocation when a series
            // empties), so the count -- not the buffer's existence -- is
            // what says whether there is anything to rebake.
            if gpu.line_instance_count == 0 {
                continue;
            }
            // Skip the rebuild-and-upload entirely when neither the view
            // nor the rect changed since the phase was last baked -- e.g. a
            // redraw triggered by an unrelated label update, or panning
            // (screen-space distances are unaffected by a pure translation).
            if gpu.dash_phase_view == Some((axes.view, axes.rect)) {
                continue;
            }
            let line_instances = Self::build_line_instances(axes);
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&line_instances));
            gpu.dash_phase_view = Some((axes.view, axes.rect));
        }
    }


    pub fn uploaded_revision(&self) -> Option<u64> {
        self.uploaded_revision
    }

    /// Acquire a frame, treating a suboptimal one as good enough to draw into.
    fn acquire(&self) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Some(frame),
            _ => None,
        }
    }

    /// Clamp a pixel rect to the surface bounds and round to integers, for
    /// `set_scissor_rect`, which rejects anything hanging outside the target.
    fn scissor_rect(&self, rect: Rect) -> (u32, u32, u32, u32) {
        let cw = self.config.width as f32;
        let ch = self.config.height as f32;
        let x = rect.x.clamp(0.0, cw);
        let y = rect.y.clamp(0.0, ch);
        let w = (rect.x + rect.width).clamp(0.0, cw) - x;
        let h = (rect.y + rect.height).clamp(0.0, ch) - y;
        (
            x.round() as u32,
            y.round() as u32,
            w.round().max(0.0) as u32,
            h.round().max(0.0) as u32,
        )
    }

    fn render(&mut self, scene: &Scene) -> Result<(), RenderError> {
        let frame = match self.acquire() {
            Some(frame) => frame,
            None => {
                self.surface.configure(&self.device, &self.config);
                self.acquire().ok_or(RenderError::SurfaceUnavailable)?
            }
        };

        while self.axes_gpu.len() < scene.axes.len() {
            self.axes_gpu
                .push(AxesGpu::new(&self.device, &self.scatter_bind_group_layout));
        }

        // Per-axes scatter transforms: see `AxesGpu`'s doc comment for why
        // each axes needs its own uniform buffer rather than a shared one.
        for (axes, gpu) in scene.axes.iter().zip(self.axes_gpu.iter()) {
            self.queue.write_buffer(
                &gpu.uniform_buffer,
                0,
                bytemuck::bytes_of(&Uniforms::new(&axes.view, axes.rect.viewport())),
            );
        }

        for (axes, gpu) in scene.axes.iter().zip(self.axes_gpu.iter()) {
            for placed in &axes.bars {
                let Some(bar) = gpu.bars.iter().find(|b| b.id == placed.id) else {
                    continue;
                };
                let view = View2d::new(0.0, 1.0, 0.0, 1.0);
                self.queue.write_buffer(
                    &bar.uniform_buffer,
                    0,
                    bytemuck::bytes_of(&Uniforms::new(&view, placed.strip.viewport())),
                );
            }
        }

        // Chrome (spines, ticks) for every axes, drawn with one instanced
        // buffer and one draw call: geometry is already in canvas-absolute
        // pixel coordinates, so a single "whole canvas" viewport covers it.
        let mut chrome_instances: Vec<ChromeInstance> = Vec::new();
        for axes in &scene.axes {
            chrome_instances.extend(chrome::build_chrome(axes));
            for placed in &axes.bars {
                chrome_instances.extend(chrome::build_colorbar_chrome(placed));
            }
        }
        if let Some([x, y, w, h]) = self.marquee {
            chrome_instances.extend(chrome::build_marquee(x, y, w, h));
        }
        self.chrome_instance_count = chrome_instances.len() as u32;
        if !chrome_instances.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(&chrome_instances);
            match &self.chrome_instance_buffer {
                Some(buffer) if self.chrome_instance_capacity >= chrome_instances.len() => {
                    self.queue.write_buffer(buffer, 0, bytes);
                }
                _ => {
                    self.chrome_instance_buffer = Some(self.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("chrome instances"),
                            contents: bytes,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        },
                    ));
                    self.chrome_instance_capacity = chrome_instances.len();
                }
            }
        }
        self.queue.write_buffer(
            &self.chrome_uniform_buffer,
            0,
            bytemuck::bytes_of(&ChromeUniforms {
                viewport: [self.config.width as f32, self.config.height as f32],
                _pad: [0.0; 2],
            }),
        );

        // Text labels: shaped fresh every frame. Tick positions and their
        // labels change continuously during pan/zoom, and the label count
        // is tiny, so there is no revision-gated caching here.
        let mut text_buffers: Vec<(glyphon::Buffer, f32, f32, f32)> = Vec::new();
        for axes in &scene.axes {
            self.text.queue_axes(axes, &mut text_buffers);
            self.text.queue_colorbars(axes, &mut text_buffers);
        }

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Rotated y-axis labels: each is shaped and rendered into its own
        // offscreen texture. `ylabel_viewport`/`ylabel_renderer` are shared
        // across axes (see the note on `ylabel_atlas` in `text.rs`), so each
        // axes' `prepare`+render pass is recorded into its *own* command
        // encoder and submitted immediately -- before the next axes'
        // `prepare` call overwrites the same buffers. Deferring all of these
        // to the single end-of-frame `submit()` (as the main and chrome
        // passes are) would reproduce exactly the ordering hazard that gave
        // `AxesGpu` its own uniform buffer: every `queue.write_buffer` call
        // made before a submission lands before any of that submission's
        // render passes execute, so a second axes' `prepare()` would corrupt
        // the first axes' pass before it ever ran.
        struct YLabelDraw {
            bind_group: wgpu::BindGroup,
            instance_buffer: wgpu::Buffer,
        }
        let mut ylabel_draws: Vec<YLabelDraw> = Vec::new();
        let mut ylabel_textures: Vec<wgpu::Texture> = Vec::new();
        // Where a rotated label goes: next to an axes' y axis, or centred on a point.
        enum LabelAt<'a> {
            YAxis(&'a Axes2d),
            Centre(f32, f32),
        }
        let mut rotated: Vec<(&str, LabelAt)> = Vec::new();
        for axes in &scene.axes {
            if !axes.ylabel.is_empty() {
                rotated.push((&axes.ylabel, LabelAt::YAxis(axes)));
            }
            for placed in axes.bars.iter().filter(|p| p.side.is_vertical() && !p.label.is_empty()) {
                rotated.push((&placed.label, LabelAt::Centre(placed.label_center.0, placed.label_center.1)));
            }
        }
        for (text, at) in rotated {
            let (buffer, w, h) = self.text.shape_ylabel(text);
            let mut ylabel_encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ylabel"),
                    });
            let (texture, texture_view) = self.text.render_ylabel(
                &self.device,
                &self.queue,
                &mut ylabel_encoder,
                &buffer,
                w,
                h,
                self.config.format,
            );
            self.queue.submit(Some(ylabel_encoder.finish()));
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ylabel texture bind group"),
                layout: &self.rotate_texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.rotate_sampler),
                    },
                ],
            });
            // Rotating 90° swaps width and height for the destination rect.
            let dest_width = h as f32;
            let dest_height = w as f32;
            let (x, y) = match at {
                LabelAt::YAxis(axes) => (
                    self.text.ylabel_x(axes, dest_width),
                    axes.rect.y + axes.rect.height / 2.0 - dest_height / 2.0,
                ),
                LabelAt::Centre(cx, cy) => (cx - dest_width / 2.0, cy - dest_height / 2.0),
            };
            let instance_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ylabel rotate instance"),
                contents: bytemuck::bytes_of(&RotateInstance {
                    rect: [x, y, dest_width, dest_height],
                }),
                usage: wgpu::BufferUsages::VERTEX,
            });
            ylabel_draws.push(YLabelDraw {
                bind_group,
                instance_buffer,
            });
            ylabel_textures.push(texture);
        }
        let _ylabel_textures = ylabel_textures;

        // The main frame pass is recorded into its own encoder, submitted
        // once at the end of `render` -- separately from the y-label
        // passes above, which are already complete (and their textures
        // fully written) by the time this pass samples them.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame"),
            });

        {
            let bg = scene.background;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("frame pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0] as f64,
                            g: bg[1] as f64,
                            b: bg[2] as f64,
                            a: bg[3] as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // Line and scatter data, clipped to each axes' own plot area so
            // points/segments outside the current view never bleed into a
            // neighbouring axes or its margins. Lines draw first so markers
            // (drawn by the scatter pipeline, see `upload`) layer on top of
            // their own line.
            for (axes, gpu) in scene.axes.iter().zip(self.axes_gpu.iter()) {
                let has_lines = gpu.line_instance_buffer.is_some() && gpu.line_instance_count > 0;
                let has_points = gpu.instance_buffer.is_some() && gpu.instance_count > 0;
                if !has_lines && !has_points && gpu.images.is_empty() {
                    continue;
                }
                let (x, y, w, h) = self.scissor_rect(axes.rect);
                if w == 0 || h == 0 {
                    continue;
                }
                pass.set_viewport(
                    axes.rect.x,
                    axes.rect.y,
                    axes.rect.width,
                    axes.rect.height,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(x, y, w, h);
                pass.set_bind_group(0, &gpu.bind_group, &[]);
                self.image.draw(&mut pass, &gpu.images);
                if let Some(buffer) = &gpu.line_instance_buffer
                    && gpu.line_instance_count > 0
                {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    pass.draw(0..4, 0..gpu.line_instance_count);
                }
                if let Some(buffer) = &gpu.instance_buffer
                    && gpu.instance_count > 0
                {
                    pass.set_pipeline(&self.scatter_pipeline);
                    pass.set_vertex_buffer(0, buffer.slice(..));
                    for d in &gpu.scatter_draws {
                        pass.set_bind_group(1, d.params.as_ref().unwrap_or(&self.plain_scatter_group), &[]);
                        pass.draw(0..4, d.range.clone());
                    }
                }
            }

            // Colorbar strips: each is its own small viewport.
            for (axes, gpu) in scene.axes.iter().zip(self.axes_gpu.iter()) {
                for placed in &axes.bars {
                    let Some(bar) = gpu.bars.iter().find(|b| b.id == placed.id) else {
                        continue;
                    };
                    let (x, y, w, h) = self.scissor_rect(placed.strip);
                    if w == 0 || h == 0 {
                        continue;
                    }
                    pass.set_viewport(placed.strip.x, placed.strip.y, placed.strip.width, placed.strip.height, 0.0, 1.0);
                    pass.set_scissor_rect(x, y, w, h);
                    pass.set_bind_group(0, &bar.bind_group, &[]);
                    self.image.draw(&mut pass, &bar.images);
                }
            }

            // Chrome and text both use canvas-absolute coordinates, so the
            // viewport/scissor set per axes above must be undone first.
            pass.set_viewport(
                0.0,
                0.0,
                self.config.width as f32,
                self.config.height as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(0, 0, self.config.width, self.config.height);

            if let Some(buffer) = &self.chrome_instance_buffer
                && self.chrome_instance_count > 0
            {
                pass.set_pipeline(&self.chrome_pipeline);
                pass.set_bind_group(0, &self.chrome_bind_group, &[]);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..4, 0..self.chrome_instance_count);
            }

            if !ylabel_draws.is_empty() {
                pass.set_pipeline(&self.rotate_pipeline);
                // Same uniform layout as chrome (see `create_rotate_pipeline`).
                pass.set_bind_group(0, &self.chrome_bind_group, &[]);
                for draw in &ylabel_draws {
                    pass.set_bind_group(1, &draw.bind_group, &[]);
                    pass.set_vertex_buffer(0, draw.instance_buffer.slice(..));
                    pass.draw(0..4, 0..1);
                }
            }

            self.text.render(
                &self.device,
                &self.queue,
                self.config.width,
                self.config.height,
                &text_buffers,
                &mut pass,
            );
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }
}

impl Backend for Renderer {
    type Error = RenderError;

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if width == self.config.width && height == self.config.height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    fn draw(&mut self, scene: &Scene) -> Result<(), Self::Error> {
        // Dash phases and error bar caps depend on the view and rect.
        self.rebake_dash_phase(scene);
        self.render(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustyplot_core::{Line, LineSeries, MaskedLine};

    /// Pipelines only exist once a surface does in the app, so build them on
    /// a headless device: this is what validates the shaders' layouts.
    #[test]
    fn scatter_and_line_pipelines_are_valid() {
        use crate::image::tests::pollster_block;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster_block(instance.request_adapter(&Default::default())) else {
            return;
        };
        let (device, _queue) = pollster_block(adapter.request_device(&Default::default())).unwrap();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (_, axes_layout, _) = Renderer::create_scatter_pipeline(&device, format);
        Renderer::create_line_pipeline(&device, format, &axes_layout);
        let error = pollster_block(scope.pop());
        assert!(error.is_none(), "{error:?}");
    }

    #[test]
    fn a_masked_point_leaves_a_gap_in_the_line() {
        let mut scene = Scene::new();
        scene.primary_mut().rect = rustyplot_core::Rect::new(10.3, 20.7, 400.0, 300.0);
        scene.primary_mut().view = rustyplot_core::View2d::new(-1.0, 3.0, 0.0, 10.0);
        let nan = f32::NAN;
        scene.primary_mut().push(LineSeries {
            errors: None,
            masked: None,
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![0.0, 1.0, nan, 3.0, 4.0],
            color: [0.0; 4],
            line: Some(Line { width: 2.0, style: LineStyle::Solid }),
            marker: None,
        });
        let segments = Renderer::build_line_instances(scene.primary());
        // 0-1 and 3-4 survive; 1-2 and 2-3 touch the masked point.
        assert_eq!(segments.len(), 2);
        assert!(segments.iter().all(|s| s.start.iter().chain(&s.end).all(|v| v.is_finite())));
        assert!(segments.iter().all(|s| s.start_t.is_finite() && s.end_t.is_finite()));
    }

    fn masked_series(y: Vec<f32>, flags: Vec<bool>, style: MaskedLine) -> LineSeries {
        LineSeries {
            errors: None,
            masked: Some(MaskedLine { flags, ..style }),
            x: (0..y.len()).map(|i| i as f32).collect(),
            y,
            color: [0.0, 0.0, 1.0, 1.0],
            line: Some(Line { width: 2.0, style: LineStyle::Solid }),
            marker: None,
        }
    }

    #[test]
    fn a_masked_stretch_is_styled_from_the_midpoints_of_its_segments() {
        let mut scene = Scene::new();
        let red = Some([1.0, 0.0, 0.0, 1.0]);
        let style = MaskedLine { color: red, width: None, style: Some(LineStyle::Dashed), marker: None, flags: vec![] };
        // Three points, the middle one masked: solid, dashed | dashed, solid.
        scene.primary_mut().push(masked_series(vec![0.0, 1.0, 0.0], vec![false, true, false], style));
        let s = Renderer::build_line_instances(scene.primary());
        assert_eq!(s.len(), 4);
        assert_eq!(s.iter().map(|i| i.dashed).collect::<Vec<_>>(), [0.0, 1.0, 1.0, 0.0]);
        assert_eq!(s[0].color, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(s[1].color, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!((s[0].end, s[1].start), ([0.5, 0.5], [0.5, 0.5]));
        // The dash phase runs on unbroken through the split.
        assert_eq!((s[0].end_t, s[1].start_t, s[2].start_t), (s[1].start_t, s[0].end_t, s[1].end_t));
    }

    #[test]
    fn no_round_join_is_drawn_where_the_style_changes() {
        let style = MaskedLine { color: None, width: Some(1.0), style: None, marker: None, flags: vec![] };
        let l = masked_series(vec![0.0; 5], vec![false, false, true, false, false], style);
        let joined: Vec<bool> = (0..5).map(|i| needs_join(&l, i)).collect();
        // Vertices 1 and 3 border the masked point, and 2 is the masked point
        // itself with unmasked neighbours: only the ends are in a uniform run.
        assert_eq!(joined, [true, false, false, false, true]);
    }

    #[test]
    fn error_bars_have_caps_of_fixed_pixel_size_and_skip_nan_errors() {
        use rustyplot_core::{ErrorBars, ErrorRange};
        let mut scene = Scene::new();
        scene.primary_mut().rect = rustyplot_core::Rect::new(10.3, 20.7, 400.0, 300.0);
        scene.primary_mut().view = rustyplot_core::View2d::new(-1.0, 3.0, 0.0, 10.0);
        let nan = f32::NAN;
        scene.primary_mut().push(LineSeries {
            errors: Some(ErrorBars {
                x: None,
                y: Some(ErrorRange { lower: vec![1.0, 1.0, nan], upper: vec![2.0, 0.0, nan] }),
                width: 1.0,
                color: None,
                cap: 8.0,
            }),
            masked: None,
            x: vec![0.0, 1.0, 2.0],
            y: vec![5.0, 5.0, 5.0],
            color: [0.0, 0.0, 1.0, 1.0],
            line: None,
            marker: None,
        });
        let axes = scene.primary();
        let bars = Renderer::build_line_instances(axes);
        // Point 0: bar and two caps; point 1: lower 1, upper 0, still a bar; point 2: NaN, none.
        assert_eq!(bars.len(), 6);
        let to_px = |dx: f32| dx / axes.view.width() * axes.rect.width;
        let cap_px = to_px(bars[1].end[0] - bars[1].start[0]);
        assert!((cap_px - 8.0).abs() < 1e-3, "{cap_px}");
        // Every cap is the same whole number of pixels, wherever the bar falls.
        for b in bars.iter().filter(|b| b.start[1] == b.end[1]) {
            assert!((to_px(b.end[0] - b.start[0]) - 8.0).abs() < 1e-3);
        }
        // Stems start and end on pixel centres.
        let screen_x = axes.rect.x + (bars[0].start[0] - axes.view.x_min) / axes.view.width() * axes.rect.width;
        assert!((screen_x.fract() - 0.5).abs() < 1e-3, "{screen_x}");
    }

    #[test]
    fn odd_cap_lengths_are_kept() {
        use rustyplot_core::{ErrorBars, ErrorRange};
        for cap in [1.0, 3.0] {
            let mut scene = Scene::new();
            scene.primary_mut().rect = rustyplot_core::Rect::new(10.0, 20.0, 400.0, 300.0);
            scene.primary_mut().view = rustyplot_core::View2d::new(0.0, 4.0, 0.0, 10.0);
            let series = LineSeries {
                errors: Some(ErrorBars {
                    x: None,
                    y: Some(ErrorRange { lower: vec![1.0], upper: vec![1.0] }),
                    width: 1.0,
                    color: None,
                    cap,
                }),
                masked: None,
                x: vec![2.0],
                y: vec![5.0],
                color: [0.0; 4],
                line: None,
                marker: None,
            };
            scene.primary_mut().push(series);
            let bars = Renderer::build_line_instances(scene.primary());
            let len = (bars[1].end[0] - bars[1].start[0]) * 100.0;
            assert!((len - cap).abs() < 1e-3, "cap {cap} drew {len} px");
        }
    }

    #[test]
    fn a_nan_point_still_breaks_a_styled_line() {
        let mut scene = Scene::new();
        let style = MaskedLine { color: None, width: None, style: Some(LineStyle::Dashed), marker: None, flags: vec![] };
        let y = vec![0.0, 1.0, f32::NAN, 3.0, 4.0];
        scene.primary_mut().push(masked_series(y, vec![false; 5], style));
        assert_eq!(Renderer::build_line_instances(scene.primary()).len(), 2);
    }
}
