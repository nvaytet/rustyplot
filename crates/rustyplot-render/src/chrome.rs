//! CPU-side geometry for axis chrome (spines, tick marks): turns an
//! [`Axes2d`]'s already-computed layout into pixel-space rectangles for the
//! chrome pipeline in `chrome.wgsl`.
//!
//! Kept in `rustyplot-render` rather than `rustyplot-core`: it deals in exact
//! pixel geometry for a specific rendering approach (filled quads), whereas
//! core only owns the backend-agnostic layout maths (margins, tick values).

use bytemuck::{Pod, Zeroable};
use rustyplot_core::{Axes2d, BarPlacement, Side};

/// Colour of spines and tick marks: a dark, neutral grey rather than pure
/// black, matching the restrained "minimal" style (open box, no gridlines).
pub const CHROME_COLOR: [f32; 4] = [0.25, 0.25, 0.25, 1.0];
pub const SPINE_WIDTH: f32 = 1.2;
pub const TICK_LENGTH: f32 = 4.0;
pub const TICK_WIDTH: f32 = 1.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ChromeInstance {
    pub rect: [f32; 4],
    pub color: [f32; 4],
}

impl ChromeInstance {
    fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            rect: [x, y, w, h],
            color: CHROME_COLOR,
        }
    }
}

/// Position of a data value along the plot's local x axis, in pixels from
/// the left edge of `axes.rect`.
fn local_x(axes: &Axes2d, value: f32) -> f32 {
    (value - axes.view.x_min) / axes.view.width() * axes.rect.width
}

/// Position of a data value along the plot's local y axis, in pixels from
/// the top edge of `axes.rect` (data y increases upward, pixels increase downward).
fn local_y(axes: &Axes2d, value: f32) -> f32 {
    (axes.view.y_max - value) / axes.view.height() * axes.rect.height
}

/// Build the spine and tick-mark rectangles for one axes, in figure-absolute
/// pixel coordinates (i.e. already offset by `axes.rect`'s origin).
pub fn build_chrome(axes: &Axes2d) -> Vec<ChromeInstance> {
    let rect = axes.rect;
    let mut instances = Vec::new();

    // Chrome is drawn without antialiasing, so a rect with fractional edges
    // is one or two pixels thick depending on where it happens to fall.
    // Whole-pixel widths at whole-pixel positions keep every edge the same.
    let w = SPINE_WIDTH.round().max(1.0);
    let tick_w = TICK_WIDTH.round().max(1.0);
    let snap = |v: f32| v.round();

    // A closed box, centred on the plot edge. Each side extends past the
    // corners so they are filled in.
    let (left, top) = (snap(rect.x - w / 2.0), snap(rect.y - w / 2.0));
    let (right, bottom) = (snap(rect.x + rect.width - w / 2.0), snap(rect.y + rect.height - w / 2.0));
    let (box_w, box_h) = (right - left + w, bottom - top + w);
    for (x, y, width, height) in [
        (left, top, w, box_h),
        (right, top, w, box_h),
        (left, top, box_w, w),
        (left, bottom, box_w, w),
    ] {
        instances.push(ChromeInstance::new(x, y, width, height));
    }

    let (xticks, _) = axes.xticks();
    for v in xticks {
        let x = rect.x + local_x(axes, v);
        if x < rect.x - 0.5 || x > rect.x + rect.width + 0.5 {
            continue;
        }
        instances.push(ChromeInstance::new(
            snap(x - tick_w / 2.0),
            bottom + w,
            tick_w,
            TICK_LENGTH,
        ));
    }

    let (yticks, _) = axes.yticks();
    for v in yticks {
        let y = rect.y + local_y(axes, v);
        if y < rect.y - 0.5 || y > rect.y + rect.height + 0.5 {
            continue;
        }
        instances.push(ChromeInstance::new(
            left - TICK_LENGTH,
            snap(y - tick_w / 2.0),
            TICK_LENGTH,
            tick_w,
        ));
    }

    instances
}

/// Outline and tick marks of one colorbar. Ticks point away from the plot,
/// to the side the tick labels are on.
pub fn build_colorbar_chrome(bar: &BarPlacement) -> Vec<ChromeInstance> {
    let s = bar.strip;
    let w = SPINE_WIDTH;
    // The outline sits just outside the strip so the gradient is not covered.
    let mut instances = vec![
        ChromeInstance::new(s.x - w, s.y - w, s.width + 2.0 * w, w),
        ChromeInstance::new(s.x - w, s.y + s.height, s.width + 2.0 * w, w),
        ChromeInstance::new(s.x - w, s.y, w, s.height),
        ChromeInstance::new(s.x + s.width, s.y, w, s.height),
    ];
    for (pos, _) in &bar.ticks {
        instances.push(match bar.side {
            Side::Right => ChromeInstance::new(s.x + s.width + w, pos - TICK_WIDTH / 2.0, TICK_LENGTH, TICK_WIDTH),
            Side::Left => ChromeInstance::new(s.x - w - TICK_LENGTH, pos - TICK_WIDTH / 2.0, TICK_LENGTH, TICK_WIDTH),
            Side::Top => ChromeInstance::new(pos - TICK_WIDTH / 2.0, s.y - w - TICK_LENGTH, TICK_WIDTH, TICK_LENGTH),
            Side::Bottom => ChromeInstance::new(pos - TICK_WIDTH / 2.0, s.y + s.height + w, TICK_WIDTH, TICK_LENGTH),
        });
    }
    instances
}

/// Absolute x position of a given x tick, for centring its label.
pub fn xtick_x(axes: &Axes2d, value: f32) -> f32 {
    axes.rect.x + local_x(axes, value)
}

/// Absolute y position of a given y tick, for vertically centring its label.
pub fn ytick_y(axes: &Axes2d, value: f32) -> f32 {
    axes.rect.y + local_y(axes, value)
}

const MARQUEE_BORDER_WIDTH: f32 = 1.0;
const MARQUEE_FILL_COLOR: [f32; 4] = [0.15, 0.45, 0.9, 0.15];
const MARQUEE_BORDER_COLOR: [f32; 4] = [0.15, 0.45, 0.9, 0.9];

/// Box-zoom drag rectangle overlay: a translucent fill plus a thin border,
/// reusing the chrome pipeline (a plain instanced-quad renderer) rather than
/// adding a whole new pipeline for one rectangle.
pub fn build_marquee(x: f32, y: f32, width: f32, height: f32) -> [ChromeInstance; 5] {
    [
        ChromeInstance {
            rect: [x, y, width, height],
            color: MARQUEE_FILL_COLOR,
        },
        // Border, drawn as four thin strips rather than a stroked outline
        // (the chrome pipeline only knows how to fill axis-aligned rects).
        ChromeInstance {
            rect: [x, y, width, MARQUEE_BORDER_WIDTH],
            color: MARQUEE_BORDER_COLOR,
        },
        ChromeInstance {
            rect: [x, y + height - MARQUEE_BORDER_WIDTH, width, MARQUEE_BORDER_WIDTH],
            color: MARQUEE_BORDER_COLOR,
        },
        ChromeInstance {
            rect: [x, y, MARQUEE_BORDER_WIDTH, height],
            color: MARQUEE_BORDER_COLOR,
        },
        ChromeInstance {
            rect: [x + width - MARQUEE_BORDER_WIDTH, y, MARQUEE_BORDER_WIDTH, height],
            color: MARQUEE_BORDER_COLOR,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustyplot_core::view::{Rect, View2d};

    fn axes() -> Axes2d {
        let mut a = Axes2d {
            view: View2d::new(0.0, 10.0, 0.0, 10.0),
            ..Default::default()
        };
        a.layout(Rect::new(0.0, 0.0, 400.0, 300.0));
        a
    }

    #[test]
    fn chrome_is_a_closed_box_with_ticks_on_the_bottom_and_left_only() {
        let a = axes();
        let instances = build_chrome(&a);
        assert!(instances.len() > 4);
        let r = a.rect;
        for inst in &instances[4..] {
            let [x, y, _, _] = inst.rect;
            assert!(x < r.x || y >= r.y + r.height - 1.0, "tick outside left/bottom: {:?}", inst.rect);
        }
        // Spines cover all four edges, corners included.
        let [x, y, w, h] = instances[1].rect;
        assert!(x + w >= r.x + r.width && y <= r.y && y + h >= r.y + r.height);
        // Whole pixels everywhere, so no edge is thicker than another.
        for inst in &instances[..4] {
            assert!(inst.rect.iter().all(|v| v.fract() == 0.0), "{:?}", inst.rect);
        }
    }

    #[test]
    fn ticks_stay_within_the_axes_rect() {
        let a = axes();
        for inst in build_chrome(&a) {
            let [x, y, w, h] = inst.rect;
            assert!(x >= a.rect.x - TICK_LENGTH - 1.0);
            assert!(y + h <= a.rect.y + a.rect.height + TICK_LENGTH + 1.0);
            assert!(w > 0.0 && h > 0.0);
        }
    }
}
