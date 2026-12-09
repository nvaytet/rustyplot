// A scalar field on a grid: one quad in data space, with the cell lookup and
// colormapping done per fragment. `locate` is the only part that differs
// between a uniform image (affine) and a rectilinear heatmap (binary search
// over the cell edges); everything after it is shared. The values stay in an R32Float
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
    // t = (v * pre - clim.x) * clim.y
    clim: vec2<f32>,
    size: vec2<u32>,
    cmap: u32,
    // 1 when index 0 along that axis is at the high end of the extent
    flip_x: u32,
    flip_y: u32,
    // 0: uniform cells across the extent; 1: search the edge textures;
    // 2: cells drawn separately from the corner textures (see vs_mesh)
    mode: u32,
    // v is multiplied by this first, to keep the scale normal for huge ranges
    pre: f32,
    // non-zero: visible cells are `flat` rather than looked up
    flat_on: u32,
    flat: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(1) @binding(0) var<uniform> p: Params;
@group(1) @binding(1) var z_tex: texture_2d<f32>;
@group(1) @binding(2) var lut_tex: texture_2d<f32>;
// Mode 1: ascending cell edges as one-row textures, size.x + 1 and size.y + 1
// texels. Mode 2: x and y of every cell corner, (size.x + 1) x (size.y + 1).
@group(1) @binding(3) var x_edges: texture_2d<f32>;
@group(1) @binding(4) var y_edges: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    // 0..1 across the extent, y pointing up
    @location(0) uv: vec2<f32>,
    @location(1) world: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    let uv = vec2<f32>(f32(vertex_index & 1u), f32(vertex_index >> 1u));
    let world = mix(p.extent.xz, p.extent.yw, uv);
    var out: VsOut;
    out.clip_position = vec4<f32>(world * u.scale + u.offset, 0.0, 1.0);
    out.uv = uv;
    out.world = world;
    return out;
}

// Index of the cell holding `x`: the last edge <= x. 16 steps cover any
// texture up to 65536 texels, and a fixed count keeps the whole warp in
// step. Equal neighbouring edges resolve to the later cell, so a zero-width
// cell is never picked for a pixel inside the grid. A pixel exactly on the
// last edge belongs to the last cell with width, which needs a second search
// when trailing edges are duplicated.
fn search(tex: texture_2d<f32>, n: u32, x: f32) -> u32 {
    var lo = 0u;
    var hi = n;
    for (var step = 0u; step < 16u; step++) {
        if hi - lo <= 1u {
            break;
        }
        let mid = (lo + hi) / 2u;
        if textureLoad(tex, vec2<u32>(mid, 0u), 0).r <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let top = textureLoad(tex, vec2<u32>(n, 0u), 0).r;
    if x >= top {
        // First edge equal to the last one; the cell before it has width,
        // since the grid's total extent is nonzero.
        var a = 0u;
        var b = n;
        for (var step = 0u; step < 17u; step++) {
            if a >= b {
                break;
            }
            let mid = (a + b) / 2u;
            if textureLoad(tex, vec2<u32>(mid, 0u), 0).r < top {
                a = mid + 1u;
            } else {
                b = mid;
            }
        }
        return a - 1u;
    }
    return lo;
}

fn locate(in: VsOut) -> vec2<u32> {
    var cell: vec2<u32>;
    if p.mode == 1u {
        cell = vec2<u32>(search(x_edges, p.size.x, in.world.x), search(y_edges, p.size.y, in.world.y));
    } else {
        cell = vec2<u32>(
            min(u32(in.uv.x * f32(p.size.x)), p.size.x - 1u),
            min(u32(in.uv.y * f32(p.size.y)), p.size.y - 1u),
        );
    }
    if p.flip_x == 1u {
        cell.x = p.size.x - 1u - cell.x;
    }
    // Cells count up from the bottom; texel row 0 is z's row 0.
    if p.flip_y == 1u {
        cell.y = p.size.y - 1u - cell.y;
    }
    return cell;
}

// The shared tail: map a value through the colormap. NaN and infinity are
// transparent, tested on the bits since WGSL gives no guarantee that a float
// comparison against NaN survives optimisation.
fn shade(v: f32) -> vec4<f32> {
    if (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u {
        discard;
    }
    if p.flat_on != 0u {
        return p.flat;
    }
    let t = clamp((v * p.pre - p.clim.x) * p.clim.y, 0.0, 1.0);
    let idx = u32(t * 255.0 + 0.5);
    return textureLoad(lut_tex, vec2<u32>(idx, p.cmap), 0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return shade(textureLoad(z_tex, locate(in), 0).r);
}

// Curvilinear grids: one instance per cell, four corners each. Neighbouring
// cells read the same corner texels, so their shared edges rasterise
// without gaps.
struct MeshOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) @interpolate(flat) cell: vec2<u32>,
};

@vertex
fn vs_mesh(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance: u32) -> MeshOut {
    let cell = vec2<u32>(instance % p.size.x, instance / p.size.x);
    let corner = cell + vec2<u32>(vertex_index & 1u, vertex_index >> 1u);
    let world = vec2<f32>(textureLoad(x_edges, corner, 0).r, textureLoad(y_edges, corner, 0).r);
    var out: MeshOut;
    out.clip_position = vec4<f32>(world * u.scale + u.offset, 0.0, 1.0);
    out.cell = cell;
    return out;
}

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
    return shade(textureLoad(z_tex, in.cell, 0).r);
}
