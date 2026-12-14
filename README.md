# rustyplot

GPU-accelerated plotting for Python, with a Rust core.

```python
import numpy as np
import rustyplot as rp

x = np.random.normal(size=1_000_000)
y = 0.6 * x + np.random.normal(size=1_000_000)

fig, ax = rp.subplots()
ax.scatter(x, y, size=2.0)
ax.xlabel = "x"
ax.title = "A million points"
fig
```

Renders in Jupyter and in a native desktop window from the same Rust code: the core is
compiled to WebAssembly for the notebook, where it draws through WebGPU (falling back to
WebGL2). Pan and zoom are handled inside the WebAssembly module, so navigating a figure
never round-trips to the kernel.

> **Status: early prototype.** Scatter and line plots, axes decorations and a pan/zoom
> toolbar. Images, heatmaps and colorbars (outside the axes), but no legends yet, and no 3D.

## Installing

```bash
pip install rustyplot
```

The wheel ships the prebuilt WebAssembly bundle, so no Rust toolchain is needed to use
it. To build from source instead, see [Development](#development).

## Usage

The API follows matplotlib's *object-oriented* interface: a `Figure` owns a grid of
`Axes`, and artists are created by methods on an `Axes`. There is no global current
figure — no `pyplot`, no `gca()`. Displaying a figure means ending a cell with it.

### Figures and axes

`subplots()` returns `(fig, ax)`, with `ax` a single `Axes` for a 1x1 figure or a
row-major tuple otherwise:

```python
fig, ax = rp.subplots(1, 2)
ax[0].scatter(x, y)
ax[1].plot(t, signal)
fig
```

For a one-liner, `rp.scatter(x, y)` and `rp.plot(x, y)` build a single-axes figure and
return it directly.

### Properties instead of getters and setters

Where matplotlib has `set_xlim()`/`get_xlim()`, rustyplot has a property. Reads return
immutable values, and `ax.xlim` reflects what you are *currently looking at*, so it
follows along as you pan and zoom:

```python
ax.title = "Measured response"
ax.xlabel = "time (s)"
ax.ylabel = "amplitude"
ax.xlim = (-1.0, 2.0)

ax.xlim          # -> (-1.0, 2.0), a tuple
```

### Lines

`plot()` draws a solid line of width 2 by default, and each call *adds* a line rather
than replacing the previous one. Lines take matplotlib's `C0`, `C1`, ... colours in turn
(counted per axes; an explicit `color` doesn't use up a step). `line=None` leaves the
line out, for markers only:

```python
ax.plot(t, raw, line={"style": "dashed", "width": 1.0}, color="#999999")
ax.plot(t, fitted, marker={"style": "o", "size": 4})
ax.plot(t, samples, line=None, marker={"style": "o"})
```

`scatter()` behaves the same way: every call adds a new scatter artist, and it shares
the colour cycle with `plot()`.

#### Step plots

```python
s = ax.step(x, y, where="post")     # "pre" (default), "post" or "mid", as in matplotlib
s = ax.step(edges, counts)          # one more x than y: bin edges, no `where`
s.y = new_counts                    # redraws; the handle keeps your x and y
```

## Toolbar

`fig.toolbar` controls the buttons beside the plot:

```python
fig.toolbar.position = "top"        # "left" (default), "right", "top", "bottom"
fig.toolbar.visible = False         # hide it; the tools keep working
fig.toolbar.mode = "box_zoom"       # "pan_zoom", "box_zoom" or None
fig.toolbar.home()                  # what the home button does
fig.toolbar.add_button("save", "<svg ...>", lambda: print("saved"), title="Save")
fig.toolbar.remove("box_zoom")      # built-in or custom; reset() restores
```

`mode` follows the buttons as they are clicked, so you can drive the plot from
your own ipywidgets and read back the tool the user picked. The figure is
itself a widget, so it also goes in any `VBox`/`HBox` next to other widgets.
`home()` acts in the browser and needs the figure on screen.

## Error bars

Error bars belong to the line, so they update with it:

```python
l = ax.plot(x, y, yerr=sigma, xerr=(lower, upper), errorbars={"cap": 4})
l.yerr = new_sigma          # a number, an array, or a (lower, upper) tuple
```

A number is the same error everywhere, an array gives one per point, and a
tuple is asymmetric. NaN draws no bar. `errorbars` takes `width`, `cap` (in
pixels, default 6; 0 for none) and `color` (default: the line's). The axes autoscale to
include the bars, and `line=None` draws bars alone.

## Masked data

Any array argument may be a `numpy.ma` masked array. Masked entries are hidden: a line
has a gap, a scatter point is skipped, and an image or heatmap cell is left empty.
Autoscaling and colour limits ignore them, and so does click picking. NaN behaves the same
way.

`masked=` says how to draw them instead:

```python
ax.plot(x, y_masked, masked={"style": "dashed", "color": "#808080"})   # line runs through, dashed
ax.scatter(x, y, color=values_masked, masked={"cmap": "gray"})        # data under the mask
ax.image(z_masked, masked={"color": "#ff0000"})                       # flat colour
```

Lines take any of `style`, `width`, `color` and `marker`; what you leave out follows the
line (`{}` is the same as `None`: a gap). The line is drawn through the data under the mask,
and each point owns the half of every adjacent segment nearest to it, so a masked stretch is
restyled from the midpoints of the segments around it. Markers on masked points appear only
when `color` or `marker` is given. Scatters, images and heatmaps take a `color`, or a `cmap` that
shows the data under the mask with the same limits. A scatter point with a masked `x` or `y`
is always hidden, and `masked=` on a scatter needs per-point values to restyle. Masked
entries whose underlying value is NaN stay hidden. It is also a property: `img.masked = None`.

### Images

`ax.image(z)` draws a 2-D array as equally sized pixels, like matplotlib's `imshow`:

```python
img = ax.image(z, extent=(0, 10, 0, 5), cmap="magma", vmin=0, vmax=1)
img.cmap = "gray"       # a uniform write on the GPU, no re-upload
img.z = next_frame      # re-uploads the values only
```

`z` is `(ny, nx)`. The default `origin="lower"` puts row 0 at the bottom with y pointing
up; `origin="upper"` puts it at the top. Neither inverts the axis. The default extent puts
pixel centres on integers. Colormaps: every matplotlib name (`"Greys"`, `"RdBu"`, `"turbo"`, ...) and its `_r`
reversal, regenerated from matplotlib by `tools/gen_colormaps.py`.
NaN and infinite values are drawn transparent. RGB(A) data and hover readout are not implemented yet, and an image
larger than the GPU's texture limit is rejected with a message.

### Heatmaps

`ax.heatmap(x, y, z)` is for cells of different sizes, like matplotlib's `pcolormesh`:

```python
hm = ax.heatmap(np.logspace(0, 3, 101), np.arange(41), z)   # z is (40, 100)
```

`x` and `y` are either cell centres (`nx` and `ny` values) or cell edges (`nx + 1` and
`ny + 1`), sorted ascending or descending. The spacing can vary freely. With centres the cell
borders sit halfway between neighbours; a single row or column needs edges. Colouring,
`cmap`, `vmin`/`vmax` and NaN handling are as for `image`, and `hm.z`, `hm.x`, `hm.y` can be
reassigned (`hm.set(z=..., x=..., y=...)` when the shape changes).

Pass 2-D `x` and `y` of one shape for a curvilinear grid, such as polar coordinates:

```python
r, theta = np.meshgrid(np.linspace(1, 2, 21), np.linspace(0, np.pi, 41))
ax.heatmap(r * np.cos(theta), r * np.sin(theta), z)   # z is (40, 20)
```

The shape is `(ny + 1, nx + 1)` for cell corners or `(ny, nx)` for centres. Each cell is drawn
as a quadrilateral between its four corners, so cells should be convex, and coordinates must
be finite; set a cell's `z` to NaN to leave it out. `hm.path` tells you which kind of grid
you got.

### Mutable artist handles

Both `scatter()` and `plot()` return a handle that stays live. Assigning to it updates
that one artist in place instead of rebuilding the plot, and `handle.remove()` takes it off
the axes:

```python
pts = ax.scatter(x, y)
pts.y = np.sin(x)                   # updates in place, no reframing of the axes
pts.set(color="#ff0000", size=10)   # several changes, one sync
```

Scatter handles expose `x`, `y`, `xy`, `size` and `color`; line handles expose `x`, `y`
and `xy`. Colours are `#rrggbb`/`#rrggbbaa` strings, HTML colour names (`"magenta"`), an RGB(A) tuple, or a per-point
array; named colours are not supported yet.

### Batching updates

Each assignment is normally one message to the browser. `fig.hold()` collapses a group
of them into a single sync and a single redraw:

```python
with fig.hold():
    ax.xlabel = "time"
    ax.ylabel = "value"
    ax.xlim = (0, 10)
```

### Mouse events

```python
def report(event):
    print(event.name, event.button, event.axes, event.x, event.y, event.hits)

cid = fig.connect("press", report)   # "press", "release", "click", "move", "enter", "leave", "scroll",
                                     # "key_press", "key_release"
fig.disconnect(cid)
```

The event is a frozen `Event`: the `axes` under the pointer (`None` in the margins),
its data coordinates `x`, `y`, the pixel position `px`, `py`, the `button` (`"left"`,
`"middle"`, `"right"`), `modifiers` (a set of `"shift"`, `"ctrl"`, `"alt"`, `"meta"`) and
`clicks`. A double-click is a press with `clicks == 2`: every event fires at once, so
single clicks never wait to see if a second follows.

**Dragging.** `ax.scatter(x, y, draggable=True)` lets the left button move points. The
point follows the pointer inside the plot, with no round trip to Python, so it stays
under the cursor however busy the kernel is; `pts.xy` is updated when it is let go.
`"drag_start"`, `"drag"` and `"drag_end"` events report it, each with one hit holding the
point's index and new position. A press that does not move stays a plain click. Dragging
uses the left button, so it is off while the pan or zoom tool is on.

**Keys.** `"key_press"` and `"key_release"` fire while the plot has focus (click it first)
and set `event.key` (`"d"`, `"Escape"`, ...). They carry the pointer's last position and
its `hits`, so a key can act on the artist under the pointer. Move and enter events carry
`hits` too.

**Picking.** Give an artist a `picker` (`True`, or a tolerance in pixels) and every event
carries `event.hits`, a tuple of `Hit(artist, index, x, y)` for the pickable artists under
the pointer, topmost first, empty when nothing was hit. There is no separate pick event,
so one press never fires twice.

```python
pts = ax.scatter(x, y, picker=True)
fig.connect("click", lambda e: e.hits and print(e.hits[0].index))
```

`move` is delivered at most once per animation frame, at the latest position; `enter` and
`leave` fire as the pointer crosses between axes (and out of the figure). They carry no
button, `clicks` is 0 and `hits` is empty. Nothing is sent to Python, and the browser does
no extra work, for events nobody connected.

`scroll` carries the wheel movement as `event.dx`, `event.dy` (pixels, positive `dy` is down).
Connecting it stops the page scrolling over the plot.

**Toolbar tools.** The pan and zoom-box tools use the left button, so while one is active
left presses, releases and clicks, moves during its drag, and the wheel over an axes in pan/zoom mode (it zooms), are not reported. The middle and right buttons still
are, which lets you add or delete markers while navigating. The browser's context menu is
suppressed over the plot while a `press`, `release` or `click` callback is connected.

## Layout

| Path | Contents |
| --- | --- |
| `crates/rustyplot-core` | Scene description, view maths, interaction. No GPU, no Python. |
| `crates/rustyplot-render` | `wgpu` renderer, WGSL shaders. |
| `crates/rustyplot-app` | Native window, for developing without a browser. |
| `crates/rustyplot-wasm` | WebAssembly bindings driven from JavaScript. |
| `python/rustyplot` | Python API and the anywidget frontend. |

`rustyplot-core` deliberately has no dependencies, so that a non-GPU backend (SVG output,
for instance) can be added later without disturbing it.

## Development

Building from source needs the Rust toolchain, the `wasm32-unknown-unknown` target and
`wasm-bindgen-cli`. The CLI version must match the `wasm-bindgen` crate version pinned in
`crates/rustyplot-wasm/Cargo.toml` exactly:

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli
```

Then build the WebAssembly bundle and install the package in editable mode:

```bash
./build.sh
pip install -e '.[test]'
```

`build.sh` writes the bundle into `python/rustyplot/static/`, which is git-ignored and
rebuilt rather than committed. Restart the Jupyter kernel after rebuilding, since the
bundle is cached in widget state.

```bash
cargo test --workspace     # Rust
python3 -m pytest          # Python and frontend syntax
cargo run -p rustyplot-app --release   # native window, RUSTYPLOT_POINTS=5000000 to stress it
```

There is no JavaScript build step: the frontend is a single hand-written ES module, and
no `npm` packages are involved. `node` is used only to syntax-check that file during
tests, and is optional.

`examples/demo.html` renders the same plot outside Jupyter; serve the repository over
HTTP and open it to check the browser path on its own.

## Licence

BSD-3-Clause.
