// Instanced scatter points: one triangle-strip quad per point, shaped into a
// disc by an analytic SDF so that point size costs no extra geometry.

struct Uniforms {
    scale: vec2<f32>,
    offset: vec2<f32>,
    viewport: vec2<f32>,
    _pad: vec2<f32>,
};

// How the points are coloured: directly from the instance, or by mapping
// each point's `value` through the colormap. One bind group per series, so
// changing the colormap or the limits is a uniform write.
struct Params {
    // t = (value * pre - clim.x) * clim.y
    clim: vec2<f32>,
    pre: f32,
    cmap: u32,
    mapped: u32,
    // how masked points are coloured: 0 not at all, 1 `mcolor`, 2 `mcmap`
    mmode: u32,
    mcmap: u32,
    _p0: u32,
    mcolor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(1) @binding(0) var<uniform> p: Params;
@group(1) @binding(1) var lut_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) value: f32,
    @location(3) @interpolate(flat) masked: f32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) center: vec2<f32>,
    @location(1) size: f32,
    @location(2) color: vec4<f32>,
    @location(3) value: f32,
    @location(4) masked: f32,
) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vertex_index];

    let ndc = center * u.scale + u.offset;
    // Size is in pixels, so the quad is expanded in screen space, not data space.
    let half_extent_px = 0.5 * size * corner;
    let position = ndc + 2.0 * half_extent_px / u.viewport;

    var out: VsOut;
    out.clip_position = vec4<f32>(position, 0.0, 1.0);
    out.uv = corner;
    out.color = color;
    out.value = value;
    out.masked = masked;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let d = length(in.uv);
    // One-pixel-wide analytic edge, independent of point size.
    let edge = fwidth(d);
    let alpha = 1.0 - smoothstep(1.0 - edge, 1.0, d);
    if alpha <= 0.0 {
        discard;
    }
    var color = in.color;
    if p.mapped != 0u {
        if in.masked > 0.5 && p.mmode == 1u {
            color = p.mcolor;
        } else {
            let t = clamp((in.value * p.pre - p.clim.x) * p.clim.y, 0.0, 1.0);
            let row = select(p.cmap, p.mcmap, in.masked > 0.5);
            color = textureLoad(lut_tex, vec2<u32>(u32(t * 255.0 + 0.5), row), 0);
        }
    }
    return vec4<f32>(color.rgb, color.a * alpha);
}
