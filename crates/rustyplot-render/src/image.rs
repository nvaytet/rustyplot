//! GPU side of `ImageSeries` and `HeatmapSeries`: the Z texture, the shared
//! colormap table and the pipeline that draws one quad per grid. The two differ
//! only in how a pixel finds its cell (see `image.wgsl`), so they share all of
//! this and a heatmap just adds two edge textures.

use bytemuck::{Pod, Zeroable};
use rustyplot_core::{
    Artist, ArtistId, Axes2d, Coords, HeatmapSeries, ImageSeries, MaskStyle, MaskedCells, Origin,
};
use wgpu::util::DeviceExt;

/// Rows of 256 sRGBA bytes, in the order of `Colormap::all()`. Regenerate with
/// `tools/gen_colormaps.py`.
const COLORMAPS: &[u8] = include_bytes!("colormaps.bin");
const LUT_WIDTH: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct ImageParams {
    extent: [f32; 4],
    clim: [f32; 2],
    size: [u32; 2],
    cmap: u32,
    flip_x: u32,
    flip_y: u32,
    /// `MODE_AFFINE`, `MODE_EDGES` or `MODE_CORNERS`.
    mode: u32,
    pre: f32,
    /// Non-zero: every visible cell is `flat` instead of a colormap lookup.
    flat_on: u32,
    _pad: [u32; 2],
    flat: [f32; 4],
}

/// Which draw of an artist: its data, or the cells it has masked.
pub(crate) type GridKey = (ArtistId, bool);

const MODE_AFFINE: u32 = 0;
const MODE_EDGES: u32 = 1;
const MODE_CORNERS: u32 = 2;

/// What the renderer needs from either kind of grid artist, borrowed.
pub(crate) struct Grid<'a> {
    z: &'a [f32],
    nx: usize,
    ny: usize,
    extent: [f32; 4],
    clim: (f32, f32),
    cmap: u32,
    flip: (bool, bool),
    coords: GridCoords<'a>,
    flat: Option<[f32; 4]>,
}

/// How a grid says where its cells are.
#[derive(Clone, Copy)]
enum GridCoords<'a> {
    /// Equal cells across the extent.
    Uniform,
    /// Ascending x and y cell edges.
    Edges(&'a [f32], &'a [f32]),
    /// Row-major `(ny + 1) x (nx + 1)` corner positions.
    Corners(&'a [f32], &'a [f32]),
}

impl GridCoords<'_> {
    fn mode(&self) -> u32 {
        match self {
            Self::Uniform => MODE_AFFINE,
            Self::Edges(..) => MODE_EDGES,
            Self::Corners(..) => MODE_CORNERS,
        }
    }
}

impl<'a> Grid<'a> {
    fn image(img: &'a ImageSeries) -> Self {
        Self {
            z: &img.z,
            nx: img.nx,
            ny: img.ny,
            extent: img.extent,
            clim: img.clim(),
            cmap: img.cmap.index(),
            flip: (false, matches!(img.origin, Origin::Upper)),
            coords: GridCoords::Uniform,
            flat: None,
        }
    }

    fn heatmap(h: &'a HeatmapSeries) -> Self {
        let ((x0, x1), (y0, y1)) = h.bounds();
        let (flip, coords) = match &h.coords {
            Coords::Rectilinear { x, y } => (
                (x.flip(), y.flip()),
                GridCoords::Edges(x.edges(), y.edges()),
            ),
            Coords::Curvilinear(c) => ((false, false), GridCoords::Corners(c.x(), c.y())),
        };
        Self {
            z: &h.z,
            nx: h.nx,
            ny: h.ny,
            extent: [x0, x1, y0, y1],
            clim: h.clim(),
            cmap: h.cmap.index(),
            flip,
            coords,
            flat: None,
        }
    }

    /// The same cells drawn from the data under a mask, in its style. The
    /// colour limits stay those of the unmasked data.
    fn masked_layer(&self, m: &'a MaskedCells) -> Self {
        let (cmap, flat) = match m.style {
            MaskStyle::Cmap(c) => (c.index(), None),
            MaskStyle::Color(rgba) => (self.cmap, Some(rgba)),
        };
        Self { z: &m.values, cmap, flat, coords: self.coords, ..*self }
    }

    /// The colour scale of a colorbar as a one-cell-wide grid: `z` holds
    /// [`gradient_values`], running up a vertical bar or along a horizontal one.
    pub(crate) fn gradient(z: &'a [f32], vertical: bool, cmap: u32) -> Self {
        let (nx, ny) = if vertical { (1, z.len()) } else { (z.len(), 1) };
        Self { z, nx, ny, extent: [0.0, 1.0, 0.0, 1.0], clim: (0.0, 1.0), cmap, flip: (false, false), coords: GridCoords::Uniform, flat: None }
    }

    /// The grid artists of one axes, in draw-list order.
    pub(crate) fn of_axes(axes: &'a Axes2d) -> impl Iterator<Item = (GridKey, Grid<'a>)> {
        axes.artists.iter().flat_map(|(id, a)| {
            let (main, masked) = match a {
                Artist::Image(i) => (Grid::image(i), i.masked.as_ref()),
                Artist::Heatmap(h) => (Grid::heatmap(h), h.masked.as_ref()),
                _ => return Vec::new(),
            };
            let layer = masked.map(|m| ((*id, true), main.masked_layer(m)));
            std::iter::once(((*id, false), main)).chain(layer).collect()
        })
    }

    /// Largest texture side this grid needs: edge and corner textures have
    /// one more texel than there are cells.
    fn texture_side(&self) -> usize {
        match self.coords {
            GridCoords::Uniform => self.nx.max(self.ny),
            _ => self.nx.max(self.ny) + 1,
        }
    }

}

/// Texels in a colorbar's gradient: the resolution of the colormap table.
const GRADIENT_STEPS: usize = LUT_WIDTH as usize;

/// Cell-centre values across `0..1`, so the gradient's cells map back to the
/// colours the table holds. The strip works in normalised units rather than
/// data units: a narrow range at a large offset (1e8 to 1e8 + 8) cannot be
/// sampled in f32, but its colours are the same as any other range's.
pub(crate) fn gradient_values() -> Vec<f32> {
    (0..GRADIENT_STEPS).map(|i| (i as f32 + 0.5) / GRADIENT_STEPS as f32).collect()
}

impl ImageParams {
    fn new(img: &Grid) -> Self {
        let (clim, pre) = clim_transform(img.clim);
        Self {
            extent: img.extent,
            clim,
            size: [img.nx as u32, img.ny as u32],
            cmap: img.cmap,
            flip_x: img.flip.0 as u32,
            flip_y: img.flip.1 as u32,
            mode: img.coords.mode(),
            pre,
            flat_on: img.flat.is_some() as u32,
            _pad: [0; 2],
            flat: img.flat.unwrap_or([0.0; 4]),
        }
    }
}

/// `([lo * pre, 1 / (span * pre)], pre)` such that `t = (v * pre - lo * pre) *
/// scale` maps `clim` onto `0..1`. The limit is subtracted before scaling, not
/// folded into a bias: near a large offset a rounded bias would swallow the
/// differences between neighbouring values.
pub(crate) fn clim_transform(clim: (f32, f32)) -> ([f32; 2], f32) {
    let (lo, hi) = clim;
    // Computed in f64 so a range wider than f32 can hold still normalises
    // instead of overflowing in the shader.
    let span = hi as f64 - lo as f64;
    // For a huge span the reciprocal is subnormal, which GPUs flush to
    // zero; pre-scaling the value by a power of two keeps it normal.
    let pre = if span > 1e30 { 2f64.powi(-64) } else { 1.0 };
    let scale = 1.0 / (span * pre);
    ([(lo as f64 * pre) as f32, scale as f32], pre as f32)
}

/// One image's resources. The texture is reused across updates of the same
/// shape, so an animated image costs a `write_texture`, not an allocation.
pub(crate) struct ImageGpu {
    id: GridKey,
    texture: wgpu::Texture,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    size: (usize, usize),
    /// What was last uploaded, to skip redundant work: `Renderer::upload`
    /// runs on every artist change, not only this image's.
    uploaded_z: Vec<f32>,
    uploaded_params: ImageParams,
    /// Present for a heatmap only: edge or corner positions, per `mode`.
    coords: Option<CoordsGpu>,
    mode: u32,
}

struct CoordsGpu {
    x: wgpu::Texture,
    y: wgpu::Texture,
    /// Texture widths (row lengths) of `x` and `y`.
    widths: (usize, usize),
    uploaded: (Vec<f32>, Vec<f32>),
}

pub(crate) struct ImagePipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    /// Draws one quad per cell from the corner textures, for curvilinear grids.
    mesh_pipeline: wgpu::RenderPipeline,
    lut: wgpu::TextureView,
    /// Bound in place of the edge textures by a uniform grid, which never
    /// reads them.
    no_edges: wgpu::TextureView,
}

impl ImagePipeline {
    /// The colormap table, shared with the scatter pipeline.
    pub(crate) fn lut_view(&self) -> &wgpu::TextureView {
        &self.lut
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        axes_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        // The coordinate textures (3, 4) are read in the vertex stage too, to
        // place the corners of a curvilinear grid's cells.
        let unfilterable = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("image layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                unfilterable(1),
                unfilterable(2),
                unfilterable(3),
                unfilterable(4),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("image shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("image.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("image pipeline layout"),
            bind_group_layouts: &[Some(axes_layout), Some(&layout)],
            immediate_size: 0,
        });
        let make = |label, vs, fs, topology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let pipeline = make("image pipeline", "vs_main", "fs_main", strip);
        let mesh_pipeline = make("mesh pipeline", "vs_mesh", "fs_mesh", strip);

        let rows = COLORMAPS.len() as u32 / (LUT_WIDTH * 4);
        let lut = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("colormap table"),
                    size: wgpu::Extent3d {
                        width: LUT_WIDTH,
                        height: rows,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    // The table holds sRGB-encoded bytes. An sRGB target
                    // encodes on write, so decode them on read to round-trip;
                    // a plain target wants them as they are.
                    format: if format.is_srgb() {
                        wgpu::TextureFormat::Rgba8UnormSrgb
                    } else {
                        wgpu::TextureFormat::Rgba8Unorm
                    },
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                COLORMAPS,
            )
            .create_view(&wgpu::TextureViewDescriptor::default());

        let no_edges = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("unused edges"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());

        Self { pipeline, mesh_pipeline, layout, lut, no_edges }
    }

    /// Bring `gpus` in line with the grid artists of one axes.
    pub(crate) fn sync<'a>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gpus: &mut Vec<ImageGpu>,
        images: impl Iterator<Item = (GridKey, Grid<'a>)>,
    ) {
        let mut old = std::mem::take(gpus);
        let max = device.limits().max_texture_dimension_2d as usize;
        for (id, img) in images {
            if img.texture_side() > max {
                // Callers that can report an error (the wasm entry point) check
                // first; this keeps any other caller from creating an invalid
                // texture.
                log::error!(
                    "skipping a {} x {} grid: the device's texture limit is {max} texels per side",
                    img.ny,
                    img.nx
                );
                continue;
            }
            let mut gpu = match old.iter().position(|g| g.id == id) {
                Some(i) => old.swap_remove(i),
                None => self.create(device, queue, id, &img),
            };
            if gpu.size != (img.nx, img.ny) || gpu.mode != img.coords.mode() {
                gpu = self.create(device, queue, id, &img);
            } else {
                // Bitwise, so a NaN texel does not make an unchanged image
                // look modified on every sync.
                let same_z = bits_equal(&gpu.uploaded_z, img.z);
                if !same_z {
                    write_texels(queue, &gpu.texture, img.z, img.nx, img.ny);
                    gpu.uploaded_z.clear();
                    gpu.uploaded_z.extend_from_slice(img.z);
                }
                if let (Some(on_gpu), Some((x, y))) = (&mut gpu.coords, coord_slices(&img)) {
                    let (xw, yw) = on_gpu.widths;
                    if !bits_equal(&on_gpu.uploaded.0, x) {
                        write_texels(queue, &on_gpu.x, x, xw, x.len() / xw);
                        on_gpu.uploaded.0 = x.to_vec();
                    }
                    if !bits_equal(&on_gpu.uploaded.1, y) {
                        write_texels(queue, &on_gpu.y, y, yw, y.len() / yw);
                        on_gpu.uploaded.1 = y.to_vec();
                    }
                }
                let params = ImageParams::new(&img);
                if params != gpu.uploaded_params {
                    queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));
                    gpu.uploaded_params = params;
                }
            }
            gpus.push(gpu);
        }
        // Whatever is left in `old` was removed; dropping it frees the textures.
    }

    fn create(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: GridKey,
        img: &Grid,
    ) -> ImageGpu {
        let texture = r32_texture(device, queue, "grid values", img.z, img.nx, img.ny);
        let coords = coord_slices(img).map(|(x, y)| {
            // Edges are two one-row textures of their own lengths; corners are
            // two grids of the same size.
            let (xw, yw) = match img.coords {
                GridCoords::Corners(..) => (img.nx + 1, img.nx + 1),
                _ => (x.len(), y.len()),
            };
            CoordsGpu {
                x: r32_texture(device, queue, "x coordinates", x, xw, x.len() / xw),
                y: r32_texture(device, queue, "y coordinates", y, yw, y.len() / yw),
                widths: (xw, yw),
                uploaded: (x.to_vec(), y.to_vec()),
            }
        });
        let coord_view = |pick: fn(&CoordsGpu) -> &wgpu::Texture| {
            coords
                .as_ref()
                .map(|e| pick(e).create_view(&wgpu::TextureViewDescriptor::default()))
        };
        let (xe_view, ye_view) = (coord_view(|e| &e.x), coord_view(|e| &e.y));
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("image params"),
            contents: bytemuck::bytes_of(&ImageParams::new(img)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("image bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.lut),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(xe_view.as_ref().unwrap_or(&self.no_edges)),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(ye_view.as_ref().unwrap_or(&self.no_edges)),
                },
            ],
        });
        ImageGpu {
            id,
            texture,
            params,
            bind_group,
            size: (img.nx, img.ny),
            uploaded_z: img.z.to_vec(),
            uploaded_params: ImageParams::new(img),
            coords,
            mode: img.coords.mode(),
        }
    }

    /// Draw every image of one axes. The caller has set the axes' viewport,
    /// scissor and bind group 0.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, gpus: &[ImageGpu]) {
        if gpus.is_empty() {
            return;
        }
        for gpu in gpus {
            pass.set_bind_group(1, &gpu.bind_group, &[]);
            if gpu.mode == MODE_CORNERS {
                pass.set_pipeline(&self.mesh_pipeline);
                pass.draw(0..4, 0..(gpu.size.0 * gpu.size.1) as u32);
            } else {
                pass.set_pipeline(&self.pipeline);
                pass.draw(0..4, 0..1);
            }
        }
    }
}

fn coord_slices<'a>(grid: &Grid<'a>) -> Option<(&'a [f32], &'a [f32])> {
    match grid.coords {
        GridCoords::Uniform => None,
        GridCoords::Edges(x, y) | GridCoords::Corners(x, y) => Some((x, y)),
    }
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    // Bitwise, so a NaN texel does not make unchanged data look modified.
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn r32_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[f32],
    width: usize,
    height: usize,
) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_texels(queue, &texture, data, width, height);
    texture
}

fn write_texels(queue: &wgpu::Queue, texture: &wgpu::Texture, data: &[f32], width: usize, height: usize) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width as u32 * 4),
            rows_per_image: Some(height as u32),
        },
        wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rustyplot_core::{Colormap, View2d, Viewport};

    #[test]
    fn clim_transform_separates_neighbouring_values_far_from_zero() {
        let lo = 100.0f32;
        let step = |k: u32| f32::from_bits(lo.to_bits() + k);
        let hi = step(3);
        let ([off, scale], pre) = clim_transform((lo, hi));
        // Evaluated in f32, as the shader does.
        let t = |v: f32| (v * pre - off) * scale;
        let ts: Vec<f32> = (0..4).map(|k| t(step(k))).collect();
        assert_eq!(ts[0], 0.0);
        assert!((ts[3] - 1.0).abs() < 1e-6);
        assert!(ts.windows(2).all(|w| w[0] < w[1]), "{ts:?}");
    }

    /// Draws `img` over `view` into a `w x h` RGBA target and reads it back.
    /// `None` when the machine has no adapter, so the test is skipped there.
    fn render(img: Grid, view: View2d, w: u32, h: u32, format: wgpu::TextureFormat) -> Option<Vec<[u8; 4]>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster_block(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster_block(adapter.request_device(&Default::default())).ok()?;

        let axes_layout = crate::uniform_bind_group_layout(&device, "test axes");
        let pipeline = ImagePipeline::new(&device, &queue, format, &axes_layout);
        let mut gpus = Vec::new();
        pipeline.sync(&device, &queue, &mut gpus, [((ArtistId(0), false), img)].into_iter());

        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&crate::Uniforms::new(&view, Viewport::new(w as f32, h as f32))),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let axes_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &axes_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() }],
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (w * h * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let tview = target.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &tview,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.0, b: 1.0, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &axes_group, &[]);
            pipeline.draw(&mut pass, &gpus);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = readback.slice(..).get_mapped_range().ok()?;
        Some(data.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect())
    }

    pub(crate) fn pollster_block<F: std::future::Future>(f: F) -> F::Output {
        use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
        fn noop(_: *const ()) {}
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut f = Box::pin(f);
        loop {
            if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
                return v;
            }
        }
    }

    fn lut(cmap: Colormap, t: usize) -> [u8; 4] {
        let o = (cmap.index() as usize * 256 + t) * 4;
        COLORMAPS[o..o + 4].try_into().unwrap()
    }

    #[test]
    fn the_table_has_a_row_per_colormap_and_reversals_mirror_their_map() {
        assert_eq!(COLORMAPS.len(), Colormap::all().count() * 256 * 4);
        let (greys, reversed) = (Colormap::from_name("Greys").unwrap(), Colormap::from_name("Greys_r").unwrap());
        assert!(close(lut(greys, 0), lut(reversed, 255)) && close(lut(greys, 255), lut(reversed, 0)));
    }

    fn close(a: [u8; 4], b: [u8; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 2)
    }

    // 2 columns x 2 rows, values 0,1 / 2,3; view = extent, so each pixel
    // quadrant is one data cell. Row 0 of the *image* is the lowest value row.
    fn quadrants(img: &ImageSeries, format: wgpu::TextureFormat) -> Option<[[u8; 4]; 4]> {
        let (w, h) = (64, 64);
        let px = render(Grid::image(img), View2d::new(0.0, 2.0, 0.0, 2.0), w, h, format)?;
        let at = |x: u32, y: u32| px[(y * w + x) as usize];
        // [top-left, top-right, bottom-left, bottom-right]; pixel y grows down.
        Some([at(16, 16), at(48, 16), at(16, 48), at(48, 48)])
    }

    #[test]
    fn origin_decides_which_row_is_drawn_at_the_top() {
        let mut img = ImageSeries::new(vec![0.0, 1.0, 2.0, 3.0], 2, 2);
        img.extent = [0.0, 2.0, 0.0, 2.0];
        let Some(lower) = quadrants(&img, wgpu::TextureFormat::Rgba8Unorm) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let c = |v: usize| lut(Colormap::Viridis, v * 255 / 3);
        // Row 0 (values 0, 1) at the bottom.
        assert!(close(lower[2], c(0)) && close(lower[3], c(1)), "{lower:?}");
        assert!(close(lower[0], c(2)) && close(lower[1], c(3)), "{lower:?}");

        img.origin = Origin::Upper;
        let upper = quadrants(&img, wgpu::TextureFormat::Rgba8Unorm).unwrap();
        assert!(close(upper[0], c(0)) && close(upper[1], c(1)), "{upper:?}");
        assert!(close(upper[2], c(2)) && close(upper[3], c(3)), "{upper:?}");
    }

    #[test]
    fn masked_layer_draws_only_the_masked_cells_in_its_style() {
        let nan = f32::NAN;
        let mut img = ImageSeries::new(vec![nan, 1.0, 2.0, 3.0], 2, 2);
        img.extent = [0.0, 2.0, 0.0, 2.0];
        let draw = |img: &ImageSeries| {
            let layer = Grid::image(img).masked_layer(img.masked.as_ref().unwrap());
            let px = render(layer, View2d::new(0.0, 2.0, 0.0, 2.0), 64, 64, wgpu::TextureFormat::Rgba8Unorm)?;
            Some([px[16 * 64 + 16], px[16 * 64 + 48], px[48 * 64 + 16], px[48 * 64 + 48]])
        };
        // Row 0 is at the bottom, so the masked cell is the bottom-left pixel.
        img.masked = Some(MaskedCells { values: vec![0.0, nan, nan, nan], style: MaskStyle::Color([1.0, 0.0, 0.0, 1.0]) });
        let Some(q) = draw(&img) else {
            return;
        };
        assert_eq!(q[2], [255, 0, 0, 255], "{q:?}");
        // Unmasked cells draw nothing, leaving the test target's magenta clear colour.
        assert!([q[0], q[1], q[3]].iter().all(|p| *p == [255, 0, 255, 255]), "{q:?}");

        // Through another colormap, with the limits of the unmasked data (1 to 3).
        img.masked = Some(MaskedCells { values: vec![3.0, nan, nan, nan], style: MaskStyle::Cmap(Colormap::Gray) });
        let q = draw(&img).unwrap();
        assert!(close(q[2], lut(Colormap::Gray, 255)), "{q:?}");
    }

    #[test]
    fn non_finite_values_are_transparent_and_wide_ranges_still_map() {
        let mut img = ImageSeries::new(vec![f32::NAN, 1.0, f32::INFINITY, 3.0e38], 2, 2);
        img.extent = [0.0, 2.0, 0.0, 2.0];
        img.vmin = Some(-3.0e38);
        img.vmax = Some(3.0e38);
        let Some(q) = quadrants(&img, wgpu::TextureFormat::Rgba8Unorm) else {
            return;
        };
        let clear = [255, 0, 255, 255];
        assert_eq!(q[2], clear, "{q:?}");
        assert_eq!(q[0], clear, "{q:?}");
        assert!(close(q[3], lut(Colormap::Viridis, 128)), "{q:?}");
        assert!(close(q[1], lut(Colormap::Viridis, 255)), "{q:?}");
    }

    #[test]
    fn colour_limits_and_colormap_apply_in_the_shader() {
        let mut img = ImageSeries::new(vec![0.0, 1.0, 2.0, 3.0], 2, 2);
        img.extent = [0.0, 2.0, 0.0, 2.0];
        img.cmap = Colormap::Gray;
        img.vmin = Some(1.0);
        img.vmax = Some(2.0);
        let Some(q) = quadrants(&img, wgpu::TextureFormat::Rgba8UnormSrgb) else {
            return;
        };
        // 0 clamps to the bottom of the map, 1 is its start, 2 and 3 clamp to the top.
        assert!(close(q[2], lut(Colormap::Gray, 0)), "{q:?}");
        assert!(close(q[3], lut(Colormap::Gray, 0)), "{q:?}");
        assert!(close(q[0], lut(Colormap::Gray, 255)), "{q:?}");
        assert!(close(q[1], lut(Colormap::Gray, 255)), "{q:?}");
    }

    /// Pixel columns of a 64 px wide render of `h` over `0..4` in x (one row).
    fn heatmap_row(h: &HeatmapSeries) -> Option<Vec<[u8; 4]>> {
        let px = render(Grid::heatmap(h), View2d::new(0.0, 4.0, 0.0, 1.0), 64, 4, wgpu::TextureFormat::Rgba8Unorm)?;
        Some(px[..64].to_vec())
    }

    #[test]
    fn heatmap_finds_cells_on_uneven_edges_and_honours_flips() {
        // Cells [0,1), [1,1) (zero width), [1,4): values 0, 5, 9.
        let mut h = HeatmapSeries::new(vec![0.0, 5.0, 9.0], 3, 1, &[0.0, 1.0, 1.0, 4.0], &[0.0, 1.0]).unwrap();
        h.vmin = Some(0.0);
        h.vmax = Some(9.0);
        let Some(row) = heatmap_row(&h) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let first = lut(Colormap::Viridis, 0);
        let last = lut(Colormap::Viridis, 255);
        assert!(close(row[8], first), "{:?}", row[8]);
        assert!(close(row[20], last), "{:?}", row[20]);
        assert!(close(row[60], last), "{:?}", row[60]);
        // The zero-width cell (value 5) never appears.
        let mid = lut(Colormap::Viridis, 142);
        assert!(!row.iter().any(|p| close(*p, mid)));

        // The same picture described with descending x, with z in that order.
        let mut d = HeatmapSeries::new(vec![9.0, 5.0, 0.0], 3, 1, &[4.0, 1.0, 1.0, 0.0], &[0.0, 1.0]).unwrap();
        d.vmin = Some(0.0);
        d.vmax = Some(9.0);
        assert_eq!(heatmap_row(&d).unwrap(), row);
    }

    #[test]
    fn a_pixel_on_the_last_edge_takes_the_last_cell_with_width() {
        // Edges 0, 33/32 .. exactly representable; with y in 0..2 over 64 rows,
        // pixel row 47 has its centre exactly on the top edge, which the
        // rasteriser's top-left rule covers.
        let mut h = HeatmapSeries::new(
            vec![0.0, 9.0],
            1,
            2,
            &[0.0, 2.0],
            &[0.0, 0.515625, 0.515625],
        )
        .unwrap();
        h.vmin = Some(0.0);
        h.vmax = Some(9.0);
        let Some(px) = render(Grid::heatmap(&h), View2d::new(0.0, 2.0, 0.0, 2.0), 64, 64, wgpu::TextureFormat::Rgba8Unorm)
        else {
            return;
        };
        let p = px[47 * 64 + 10];
        assert!(close(p, lut(Colormap::Viridis, 0)), "{p:?}");
    }

    fn draw(h: &HeatmapSeries, view: View2d) -> Option<Vec<[u8; 4]>> {
        render(Grid::heatmap(h), view, 64, 64, wgpu::TextureFormat::Rgba8Unorm)
    }

    #[test]
    fn curvilinear_path_matches_rectilinear_on_the_same_cells() {
        let (xe, ye) = ([0.0, 1.0, 1.0, 3.0, 4.0], [0.0, 0.5, 2.0]);
        let z = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, f32::NAN];
        let rect = HeatmapSeries::new(z.clone(), 4, 2, &xe, &ye).unwrap();
        let (mut cx, mut cy) = (vec![], vec![]);
        for y in ye {
            for x in xe {
                cx.push(x);
                cy.push(y);
            }
        }
        let curv = HeatmapSeries::curvilinear(z, 4, 2, &cx, &cy, (3, 5)).unwrap();
        let view = View2d::new(0.0, 4.0, 0.0, 2.0);
        let Some(a) = draw(&rect, view) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        assert_eq!(a, draw(&curv, view).unwrap());
        // Guard against both drawing nothing: the last cell is transparent
        // (NaN) but the rest is not.
        assert!(a.iter().filter(|p| **p != [255, 0, 255, 255]).count() > 64 * 40);
    }

    #[test]
    fn curvilinear_cells_follow_their_corners() {
        // Two cells sheared sideways: the bottom edge stays on y = 0, the top
        // edge is shifted right by 1, so a point near the top-left of the grid
        // lies outside the cells while one near its top-right lies inside.
        let x = [0.0, 1.0, 2.0, 1.0, 2.0, 3.0];
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut h = HeatmapSeries::curvilinear(vec![0.0, 1.0], 2, 1, &x, &y, (2, 3)).unwrap();
        h.vmin = Some(0.0);
        h.vmax = Some(1.0);
        let Some(px) = draw(&h, View2d::new(0.0, 3.0, 0.0, 1.0)) else {
            return;
        };
        let at = |x: f32, y: f32| px[((1.0 - y) * 64.0) as usize * 64 + (x / 3.0 * 64.0) as usize];
        let clear = [255, 0, 255, 255];
        assert_eq!(at(0.1, 0.9), clear);
        assert_eq!(at(2.9, 0.1), clear);
        assert!(close(at(0.4, 0.1), lut(Colormap::Viridis, 0)));
        assert!(close(at(2.6, 0.9), lut(Colormap::Viridis, 255)));
    }

    #[test]
    fn a_colorbar_gradient_runs_from_low_to_high_along_its_bar() {
        let z = gradient_values();
        let (lo, hi) = (lut(Colormap::Magma, 0), lut(Colormap::Magma, 255));
        let cmap = Colormap::Magma.index();

        // Vertical: low at the bottom, so the last pixel row is the first colour.
        let view = View2d::new(0.0, 1.0, 0.0, 1.0);
        let Some(px) = render(Grid::gradient(&z, true, cmap), view, 64, 512, wgpu::TextureFormat::Rgba8Unorm) else {
            return;
        };
        assert!(close(px[0], hi) && close(px[511 * 64], lo), "{:?} {:?}", px[0], px[511 * 64]);

        // Horizontal: low on the left.
        let view = View2d::new(0.0, 1.0, 0.0, 1.0);
        let px = render(Grid::gradient(&z, false, cmap), view, 512, 4, wgpu::TextureFormat::Rgba8Unorm).unwrap();
        assert!(close(px[0], lo) && close(px[511], hi), "{:?} {:?}", px[0], px[511]);
        // The middle of the bar is the middle of the colormap.
        assert!(close(px[256], lut(Colormap::Magma, 128)), "{:?}", px[256]);
    }
}
