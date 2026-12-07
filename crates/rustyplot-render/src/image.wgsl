// A scalar image on a uniform grid: one quad in data space, with the cell
// lookup and colormapping done per fragment. The values stay in an R32Float
// texture and the colormap in a small LUT, so changing the colormap or the
// limits is a uniform write rather than a re-upload.
//
// Both textures are read with `textureLoad`: no sampler is involved, since
// linear filtering of R32Float is optional (and absent on some WebGL2 setups).

struct Uniforms {
    scale: vec2<f32>,
    offset: vec2<f32>,
    viewport: vec2<f32>,
    _pad: vec2<f32>,
};

struct Params {
    // left, right, bottom, top
    extent: vec4<f32>,
    // t = v * pre * clim.x + clim.y
    clim: vec2<f32>,
    size: vec2<u32>,
    cmap: u32,
    // 1 when row 0 is at the top of the extent
    flip: u32,
    // v is multiplied by this first, to keep the scale normal for huge ranges
    pre: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(1) @binding(0) var<uniform> p: Params;
@group(1) @binding(1) var z_tex: texture_2d<f32>;
@group(1) @binding(2) var lut_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    // 0..1 across the extent, y pointing up
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    let uv = vec2<f32>(f32(vertex_index & 1u), f32(vertex_index >> 1u));
    let world = mix(p.extent.xz, p.extent.yw, uv);
    var out: VsOut;
    out.clip_position = vec4<f32>(world * u.scale + u.offset, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let col = min(u32(in.uv.x * f32(p.size.x)), p.size.x - 1u);
    var row = min(u32(in.uv.y * f32(p.size.y)), p.size.y - 1u);
    // `uv.y` counts up from the bottom; texel row 0 is z's row 0.
    if p.flip == 1u {
        row = p.size.y - 1u - row;
    }
    let v = textureLoad(z_tex, vec2<u32>(col, row), 0).r;
    // NaN and infinity are transparent. Tested on the bits, since WGSL gives
    // no guarantee that a float comparison against NaN survives optimisation.
    if (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u {
        discard;
    }
    let t = clamp(v * p.pre * p.clim.x + p.clim.y, 0.0, 1.0);
    let idx = u32(t * 255.0 + 0.5);
    return textureLoad(lut_tex, vec2<u32>(idx, p.cmap), 0);
}
