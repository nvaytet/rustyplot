// anywidget frontend. Deliberately thin: it forwards DOM events into the wasm
// module and does no plotting maths of its own.

/** The wasm-bindgen glue is shipped as source text, so import it as a module at runtime. */
async function importModuleFromSource(source) {
    const blob = new Blob([source], { type: "text/javascript" });
    const url = URL.createObjectURL(blob);
    try {
        return await import(/* webpackIgnore: true */ /* @vite-ignore */ url);
    } catch (err) {
        // Some notebook hosts block blob: imports under CSP; data: URLs usually survive.
        const dataUrl =
            "data:text/javascript;base64," +
            btoa(String.fromCharCode(...new TextEncoder().encode(source)));
        return await import(/* webpackIgnore: true */ /* @vite-ignore */ dataUrl);
    } finally {
        URL.revokeObjectURL(url);
    }
}

function asFloat32(value) {
    if (!value) return new Float32Array(0);
    const view = value instanceof DataView ? value : new DataView(value.buffer ?? value);
    return new Float32Array(view.buffer, view.byteOffset, view.byteLength / 4);
}

function showError(el, message) {
    const box = document.createElement("pre");
    box.className = "rustyplot-error";
    box.textContent = message;
    el.appendChild(box);
}

// Minimal inline SVGs (no npm/build step, see AGENTS.md) using `currentColor`
// so they pick up the button's text colour, including its active-state one.
const TOOLBAR_ICONS = {
    home: '<svg viewBox="0 0 24 24"><path fill="currentColor" d="M12 3.2 3 11h2.5v9H10v-6h4v6h4.5v-9H21z"/></svg>',
    // Move arrows with a magnifier, since this one tool does both.
    pan_zoom:
        '<svg viewBox="0 0 24 24"><path fill="currentColor" d="M9.5 3 12.5 6 11 6 11 8 13 8 13 6.5 16 9.5 13 12.5 13 11 11 11 11 13 12.5 13 9.5 16 6.5 13 8 13 8 11 6 11 6 12.5 3 9.5 6 6.5 6 8 8 8 8 6 6.5 6Z"/><circle cx="17.8" cy="17.8" r="3.2" fill="none" stroke="currentColor" stroke-width="1.6"/><line x1="20.1" y1="20.1" x2="22.4" y2="22.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
    box_zoom:
        '<svg viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="11" height="11" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="2.5,2"/><line x1="14" y1="14" x2="20.5" y2="20.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
};

/**
 * Decide which backend to use before the real canvas is touched.
 *
 * `navigator.gpu` existing does not mean WebGPU works: on many Linux setups an
 * adapter request still comes back empty. Probing here, on a throwaway canvas,
 * keeps the real one unbound so the WebGL2 fallback stays available.
 */
async function detectBackend() {
    if (navigator.gpu) {
        try {
            const adapter = await navigator.gpu.requestAdapter();
            if (adapter) return { useWebgpu: true, name: "WebGPU" };
        } catch (err) {
            console.warn("rustyplot: WebGPU probe failed, falling back to WebGL2", err);
        }
    }
    const probe = document.createElement("canvas");
    const gl = probe.getContext("webgl2");
    if (gl) {
        gl.getExtension("WEBGL_lose_context")?.loseContext();
        return { useWebgpu: false, name: "WebGL2" };
    }
    return null;
}

async function render({ model, el }) {
    el.classList.add("rustyplot-widget");

    const body = document.createElement("div");
    body.className = "rustyplot-body";

    const toolbar = document.createElement("div");
    toolbar.className = "rustyplot-toolbar";

    const container = document.createElement("div");
    container.className = "rustyplot-container";
    container.style.width = `${model.get("width")}px`;
    container.style.height = `${model.get("height")}px`;

    const canvas = document.createElement("canvas");
    canvas.className = "rustyplot-canvas";
    // Only while a key event is connected is it a tab stop that keeps keys
    // from JupyterLab's notebook shortcuts (such as "d d" deleting the cell);
    // `-1` still lets a click focus it.
    canvas.tabIndex = -1;
    container.appendChild(canvas);
    body.appendChild(toolbar);
    body.appendChild(container);
    el.appendChild(body);

    const dpr = () => window.devicePixelRatio || 1;
    const sizeCanvas = () => {
        const rect = container.getBoundingClientRect();
        const w = Math.max(1, Math.round(rect.width * dpr()));
        const h = Math.max(1, Math.round(rect.height * dpr()));
        if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
            return true;
        }
        return false;
    };
    sizeCanvas();

    let plot;
    let naxes;
    try {
        const backend = await detectBackend();
        if (!backend) {
            throw new Error(
                "this browser exposes neither a working WebGPU adapter nor WebGL2"
            );
        }
        const wasm = await importModuleFromSource(model.get("_wasm_js"));
        const binary = model.get("_wasm_binary");
        await wasm.default({ module_or_path: binary.buffer ?? binary });
        const nrows = model.get("nrows");
        const ncols = model.get("ncols");
        naxes = nrows * ncols;
        plot = await wasm.Plot.attach(canvas, backend.useWebgpu, nrows, ncols);
        console.debug(`rustyplot: rendering with ${backend.name}`);
    } catch (err) {
        showError(
            el,
            `rustyplot could not start the GPU renderer.\n\n${err}\n\n` +
            `navigator.gpu: ${navigator.gpu ? "present" : "absent"}\n` +
            `webgl2: ${document.createElement("canvas").getContext("webgl2") ? "available" : "unavailable"}`
        );
        return;
    }

    let frameRequested = false;
    const draw = () => {
        frameRequested = false;
        try {
            plot.draw();
        } catch (err) {
            console.error("rustyplot draw failed", err);
        }
    };
    const requestDraw = () => {
        if (!frameRequested) {
            frameRequested = true;
            requestAnimationFrame(draw);
        }
    };

    const applyLabels = () => {
        const titles = model.get("titles");
        const xlabels = model.get("xlabels");
        const ylabels = model.get("ylabels");
        for (let i = 0; i < naxes; i++) {
            plot.set_title(i, titles[i] ?? "");
            plot.set_xlabel(i, xlabels[i] ?? "");
            plot.set_ylabel(i, ylabels[i] ?? "");
        }
    };

    /** id -> {rev, axes, kind} of every artist already pushed into the wasm `Plot`. */
    const applied = new Map();

    const pickable = new Set();
    const draggables = new Set();
    const pushArtist = (spec) => {
        const b = spec.buffers;
        if (spec.kind === "scatter") {
            const p = spec.props;
            plot.set_scatter(
                spec.axes,
                spec.id,
                asFloat32(b.x),
                asFloat32(b.y),
                asFloat32(b.size),
                asFloat32(b.color),
                asFloat32(b.values),
                p.cmap,
                p.vmin ?? undefined,
                p.vmax ?? undefined,
                asFloat32(b.masked),
                Float32Array.from(p.masked.color),
                p.masked.cmap
            );
        } else if (spec.kind === "line") {
            const p = spec.props;
            plot.set_line(
                spec.axes,
                spec.id,
                asFloat32(b.x),
                asFloat32(b.y),
                asFloat32(b.color),
                p.width,
                p.style,
                p.marker,
                p.marker_size,
                p.masked.active,
                p.masked.style,
                p.masked.width ?? undefined,
                Float32Array.from(p.masked.color),
                p.masked.marker,
                asFloat32(b.under_x),
                asFloat32(b.under_y),
                asFloat32(b.xerr_lower),
                asFloat32(b.xerr_upper),
                asFloat32(b.yerr_lower),
                asFloat32(b.yerr_upper),
                p.errorbars.width,
                Float32Array.from(p.errorbars.color),
                p.errorbars.cap
            );
        } else if (spec.kind === "image") {
            const p = spec.props;
            plot.set_image(
                spec.axes,
                spec.id,
                asFloat32(b.z),
                p.ny,
                p.nx,
                Float32Array.from(p.extent),
                p.origin,
                p.cmap,
                p.vmin ?? undefined,
                p.vmax ?? undefined,
                asFloat32(b.masked),
                Float32Array.from(p.masked.color),
                p.masked.cmap
            );
        } else if (spec.kind === "heatmap") {
            const p = spec.props;
            if (p.coord_shape) {
                plot.set_heatmap_mesh(
                    spec.axes,
                    spec.id,
                    asFloat32(b.z),
                    p.ny,
                    p.nx,
                    asFloat32(b.x),
                    asFloat32(b.y),
                    p.coord_shape[0],
                    p.coord_shape[1],
                    p.cmap,
                    p.vmin ?? undefined,
                    p.vmax ?? undefined,
                    asFloat32(b.masked),
                    Float32Array.from(p.masked.color),
                    p.masked.cmap
                );
            } else {
                plot.set_heatmap(
                    spec.axes,
                    spec.id,
                    asFloat32(b.z),
                    p.ny,
                    p.nx,
                    asFloat32(b.x),
                    asFloat32(b.y),
                    p.cmap,
                    p.vmin ?? undefined,
                    p.vmax ?? undefined,
                    asFloat32(b.masked),
                    Float32Array.from(p.masked.color),
                    p.masked.cmap
                );
            }
        } else if (spec.kind === "colorbar") {
            const p = spec.props;
            plot.set_colorbar(
                spec.axes,
                spec.id,
                p.source,
                p.side,
                p.width,
                p.width_fraction,
                p.length,
                p.length_fraction,
                p.pad,
                p.label
            );
        } else {
            throw new Error(`unknown artist kind ${JSON.stringify(spec.kind)}`);
        }
        // Only touch the picker when it is, or just stopped being, set: the
        // renderer keeps it across in-place updates.
        if (spec.kind === "scatter" || spec.kind === "line") {
            // A draggable artist has to be found to be grabbed, so it is
            // pickable whether or not the caller asked for `picker`.
            const draggable = !!spec.props.draggable;
            const picker = spec.props.picker || (draggable ? { radius: null } : null);
            if (picker || pickable.has(spec.id)) {
                plot.set_picker(spec.axes, spec.id, !!picker, picker?.radius ?? undefined);
                if (picker) pickable.add(spec.id);
                else pickable.delete(spec.id);
            }
            if (draggable || draggables.has(spec.id)) {
                plot.set_draggable(spec.axes, spec.id, draggable);
                if (draggable) draggables.add(spec.id);
                else draggables.delete(spec.id);
            }
        }
    };

    /** Reconcile the wasm `Plot` with the model's `_artists` list: push new
     * artists, re-push those whose `rev` changed, drop those that vanished.
     *
     * Only a *new* artist reframes its axes (and not one with an explicit
     * view); an in-place update leaves the view alone, so a slider driving
     * `artist.y = ...` never makes the axes jump. Returns the axes that were
     * autoscaled, so callers can sync their fresh view back to the model.
     */
    const applyArtists = () => {
        const specs = model.get("_artists");
        const explicit = model.get("_view_explicit");
        const live = new Set(specs.map((spec) => spec.id));
        for (const [id, { axes, kind }] of applied) {
            if (live.has(id)) continue;
            try {
                // A colorbar is a decoration, not in the axes' draw list.
                if (kind === "colorbar") plot.remove_colorbar(axes, id);
                else plot.remove_artist(axes, id);
            } catch (err) {
                console.error("rustyplot could not remove an artist", err);
            }
            applied.delete(id);
        }
        const added = new Set();
        for (const spec of specs) {
            const prev = applied.get(spec.id);
            if (prev && prev.rev === spec.rev) continue;
            try {
                pushArtist(spec);
                applied.set(spec.id, { rev: spec.rev, axes: spec.axes, kind: spec.kind });
                // A colorbar adds no data, so it must not reframe the axes.
                if (!prev && spec.kind !== "colorbar") added.add(spec.axes);
            } catch (err) {
                console.error("rustyplot could not accept the artist data", err);
            }
        }
        const rescaled = [...added].filter((i) => !explicit[i]);
        for (const i of rescaled) plot.autoscale(i);
        return rescaled;
    };

    // Guards against the frontend's own `view` writes below feeding back
    // into `onViewChange`: `model.set()` fires its change event synchronously.
    let applyingLocalView = false;

    /** Push the model's `view` trait into the wasm `Plot`, for just `indices`. */
    const applyViewForAxes = (indices) => {
        if (applyingLocalView) return;
        const view = model.get("view");
        for (const i of indices) {
            const [xMin, xMax, yMin, yMax] = view[i];
            plot.set_view(i, xMin, xMax, yMin, yMax);
        }
    };

    /** Read the wasm `Plot`'s current view for just `indices` back into the
     * model's `view` trait, leaving every other axes' entry untouched. Used
     * after an autoscale, so `ax.xlim`/`ax.ylim` reflect what is actually on
     * screen instead of the stale pre-autoscale value. */
    const syncViewBackForAxes = (indices) => {
        if (indices.length === 0) return;
        applyingLocalView = true;
        try {
            const view = model.get("view").map((v, i) => (indices.includes(i) ? Array.from(plot.view(i)) : v));
            model.set("view", view);
        } finally {
            applyingLocalView = false;
        }
    };

    // Initial state: every trait is replayed in full when a widget is first
    // displayed (unlike a custom message, which needs a live browser-side
    // model to receive it), so this covers data set before `fig` was shown.
    // Data is pushed (and autoscaled) before any explicit view is applied,
    // so `ax.scatter(...)` followed by `ax.xlim = (...)` -- both before
    // display -- ends up showing the explicit limits, not the autoscale
    // they were meant to override. Axes that were *not* given an explicit
    // view instead have their freshly autoscaled range synced back to the
    // trait, so a first read of `ax.xlim` reflects it.
    const bg = model.get("background");
    plot.set_background(bg[0], bg[1], bg[2], bg[3]);
    applyLabels();
    const autoscaled = applyArtists();
    const notAutoscaled = [];
    for (let i = 0; i < naxes; i++) {
        if (!autoscaled.includes(i)) notAutoscaled.push(i);
    }
    applyViewForAxes(notAutoscaled);
    syncViewBackForAxes(autoscaled);
    requestDraw();

    // --- events -------------------------------------------------------------
    // Pointer coordinates are converted to physical pixels because that is the
    // space the Rust side works in.
    const toPixels = (event) => {
        const rect = canvas.getBoundingClientRect();
        const scale = dpr();
        return [(event.clientX - rect.left) * scale, (event.clientY - rect.top) * scale];
    };

    let viewSyncTimer = null;
    const syncView = () => {
        clearTimeout(viewSyncTimer);
        viewSyncTimer = setTimeout(() => {
            applyingLocalView = true;
            try {
                const view = [];
                for (let i = 0; i < naxes; i++) view.push(Array.from(plot.view(i)));
                model.set("view", view);
                model.save_changes();
            } finally {
                applyingLocalView = false;
            }
        }, 120);
    };

    // --- toolbar --------------------------------------------------------
    // Python owns the description (`_toolbar`: visible, position, mode and
    // the ordered button list); this only draws it. Home, pan_zoom and
    // box_zoom run here, with no kernel round trip; any other button sends
    // its name back. The two tools are mutually exclusive, matching the
    // mode-gating in `rustyplot-core::interaction`, and clicking the active
    // one turns it off (`""`, no tool), which hands the wheel back to the
    // page. Pan and wheel-zoom are one tool because homing in on a region
    // means alternating between them constantly.
    const goHome = () => {
        plot.home();
        applyingLocalView = true;
        try {
            const view = [];
            for (let i = 0; i < naxes; i++) view.push(Array.from(plot.view(i)));
            model.set("view", view);
            model.save_changes();
        } finally {
            applyingLocalView = false;
        }
        requestDraw();
    };

    // Declared before `applyMode`, which runs during setup.
    let pendingHover = null;
    let hoverFrame = 0;
    const dropPendingHover = () => {
        cancelAnimationFrame(hoverFrame);
        hoverFrame = 0;
        pendingHover = null;
    };

    // The mode is applied to wasm only when it really changes: `set_mode`
    // cancels any drag in progress.
    let appliedMode = null;
    const applyMode = () => {
        const mode = model.get("_toolbar_mode");
        for (const b of toolbar.querySelectorAll("[data-mode]")) {
            b.classList.toggle("active", b.dataset.mode === mode);
        }
        if (mode !== appliedMode) {
            appliedMode = mode;
            dropPendingHover();
            plot.set_mode(mode);
            requestDraw();
        }
    };

    // Python has already refused anything but a plain <svg>; this strips the
    // same things again and never goes through innerHTML for custom icons.
    const customIcon = (markup) => {
        // Parsed as XML, an <svg> without a namespace would not draw.
        const xml = /xmlns\s*=/.test(markup) ? markup : markup.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"');
        const root = new DOMParser().parseFromString(xml, "image/svg+xml").documentElement;
        if (!root || root.localName !== "svg") return document.createTextNode("?");
        for (const node of [root, ...root.querySelectorAll("*")]) {
            if (["script", "foreignobject", "iframe", "use", "image"].includes(node.localName.toLowerCase())) {
                node.remove();
                continue;
            }
            for (const attr of Array.from(node.attributes)) {
                const name = attr.localName.toLowerCase();
                if (name.startsWith("on") || name === "href") node.removeAttribute(attr.name);
            }
        }
        return document.importNode(root, true);
    };

    const buildItems = () => {
        toolbar.replaceChildren();
        let previousWasTool = null;
        for (const item of model.get("_toolbar").items) {
            const isTool = item.kind === "tool";
            if (previousWasTool !== null && previousWasTool !== isTool) {
                const separator = document.createElement("div");
                separator.className = "rustyplot-toolbar-separator";
                toolbar.appendChild(separator);
            }
            previousWasTool = isTool;
            const button = document.createElement("button");
            button.className = "rustyplot-tool";
            button.type = "button";
            button.title = item.title;
            if (item.kind === "custom") button.appendChild(customIcon(item.icon));
            else button.innerHTML = TOOLBAR_ICONS[item.icon];
            if (isTool) {
                button.dataset.mode = item.name;
                button.addEventListener("click", () => {
                    model.set("_toolbar_mode", model.get("_toolbar_mode") === item.name ? "" : item.name);
                    model.save_changes();
                });
            } else if (item.kind === "home") {
                button.addEventListener("click", goHome);
            } else {
                button.addEventListener("click", () => model.send({ type: "toolbar", id: item.id }));
            }
            toolbar.appendChild(button);
        }
        applyMode();
    };

    let builtItems = null;
    const applyToolbar = () => {
        const state = model.get("_toolbar");
        toolbar.hidden = !state.visible;
        for (const side of ["left", "right", "top", "bottom"]) {
            body.classList.toggle(`rustyplot-${side}`, side === state.position);
        }
        // Rebuilding replaces the buttons, so only do it when they changed.
        const items = JSON.stringify(state.items);
        if (items !== builtItems) {
            builtItems = items;
            buildItems();
        }
    };
    applyToolbar();
    model.on("change:_toolbar", applyToolbar);
    model.on("change:_toolbar_mode", applyMode);
    const onMessage = (msg) => {
        if (msg && msg.type === "home") goHome();
    };
    model.on("msg:custom", onMessage);

    const BUTTON_NAMES = ["left", "middle", "right"];
    const EVENT_KINDS = ["press", "release", "click", "move", "enter", "leave", "scroll", "key_press", "key_release", "drag_start", "drag", "drag_end"];
    const MODIFIER_BITS = [
        [1, "shift"],
        [2, "ctrl"],
        [4, "alt"],
        [8, "meta"],
    ];
    const modifierBits = (event) =>
        (event.shiftKey ? 1 : 0) | (event.ctrlKey ? 2 : 0) | (event.altKey ? 4 : 0) | (event.metaKey ? 8 : 0);

    /** Forward the events the wasm queued to Python, but only those someone
     * subscribed to: an unwatched event costs nothing past this loop. */
    const applySubscriptions = () => {
        const wanted = model.get("_events");
        plot.set_subscriptions(EVENT_KINDS.reduce((m, n, i) => m | (wanted.includes(n) ? 1 << i : 0), 0));
    };
    // Pointer moves are only forwarded to the wasm module when some hover
    // event is wanted; otherwise `pointermove` costs one boolean test here.
    let hoverWanted = false;
    // The pointer's last position is only tracked for key events, which
    // report what is under it.
    let keysWanted = false;
    // A dragged point moves in wasm; its events are forwarded at most once
    // per animation frame, and only if someone listens to them as it moves.
    let dragWanted = false;
    let dragFrame = 0;
    const scheduleDrain = () => {
        if (dragFrame) return;
        dragFrame = requestAnimationFrame(() => {
            dragFrame = 0;
            drainEvents();
        });
    };
    const pointer = { px: 0, py: 0, inside: false };
    const updateHoverWanted = () => {
        const wanted = model.get("_events");
        hoverWanted = ["move", "enter", "leave"].some((n) => wanted.includes(n));
        keysWanted = ["key_press", "key_release"].some((n) => wanted.includes(n));
        const keyAttr = keysWanted ? "true" : null;
        canvas.tabIndex = keysWanted ? 0 : -1;
        for (const attr of ["data-lm-suppress-shortcuts", "data-jp-suppress-shortcuts"]) {
            if (keyAttr) canvas.setAttribute(attr, keyAttr);
            else canvas.removeAttribute(attr);
        }
        dragWanted = ["drag_start", "drag"].some((n) => wanted.includes(n));
        if (!dragWanted) {
            cancelAnimationFrame(dragFrame);
            dragFrame = 0;
        }
        if (!hoverWanted) dropPendingHover();
    };
    updateHoverWanted();
    model.on("change:_events", updateHoverWanted);
    applySubscriptions();
    model.on("change:_events", applySubscriptions);

    // Hover is evaluated at most once per animation frame, at the latest
    // pointer position, so a fast mouse never floods the kernel. It is
    // flushed ahead of any press or release so events stay in order.
    const flushHover = () => {
        cancelAnimationFrame(hoverFrame);
        hoverFrame = 0;
        if (!pendingHover) return;
        const [px, py, mods] = pendingHover;
        pendingHover = null;
        plot.hover(px, py, mods);
        drainEvents();
    };
    const queueHover = (event) => {
        const [px, py] = toPixels(event);
        pendingHover = [px, py, modifierBits(event)];
        if (!hoverFrame) hoverFrame = requestAnimationFrame(flushHover);
    };

    const drainEvents = () => {
        for (let e = plot.next_event(); e !== undefined; e = plot.next_event()) {
            const name = EVENT_KINDS[e[0]];
            const hits = [];
            for (let i = 0; i < e[9]; i++) {
                const [artist, index, x, y] = e.slice(12 + 4 * i, 16 + 4 * i);
                // The revision lets Python discard a drop meant for data it has since replaced.
                hits.push({ artist, index, x, y, rev: applied.get(artist)?.rev });
            }
            const key = name.startsWith("key_") ? String.fromCharCode(...e.slice(12 + 4 * e[9])) : null;
            model.send({
                type: "event",
                name,
                axes: e[1] < 0 ? null : e[1],
                x: Number.isNaN(e[2]) ? null : e[2],
                y: Number.isNaN(e[3]) ? null : e[3],
                // CSS pixels, as the canvas is laid out; wasm works in device pixels.
                px: e[4] / dpr(),
                py: e[5] / dpr(),
                button: e[6] < 0 ? null : BUTTON_NAMES[e[6]],
                modifiers: MODIFIER_BITS.filter(([bit]) => e[7] & bit).map(([, n]) => n),
                clicks: e[8],
                dx: e[10],
                dy: e[11],
                key,
                hits,
            });
        }
    };

    const onPointerDown = (event) => {
        flushHover();
        canvas.setPointerCapture(event.pointerId);
        plot.press(...toPixels(event), event.button, modifierBits(event), event.timeStamp);
        drainEvents();
    };

    const onPointerMove = (event) => {
        if (plot.pointer_move(...toPixels(event), dragWanted ? modifierBits(event) : 0)) {
            requestDraw();
            if (dragWanted) scheduleDrain();
        }
        if (hoverWanted) queueHover(event);
        if (keysWanted) {
            [pointer.px, pointer.py] = toPixels(event);
            pointer.inside = true;
        }
    };

    const onKey = (pressed) => (event) => {
        if (event.repeat || !model.get("_events").includes(pressed ? "key_press" : "key_release")) return;
        plot.key(pressed, event.key, pointer.px, pointer.py, pointer.inside, modifierBits(event));
        drainEvents();
        // Keep the page from acting on keys the plot took (space and the
        // arrows scroll it), but leave browser and notebook shortcuts alone.
        if (!event.ctrlKey && !event.metaKey && event.key !== "Tab") {
            event.preventDefault();
        }
        event.stopPropagation();
    };
    const onKeyDown = onKey(true);
    const onKeyUp = onKey(false);

    const onPointerLeave = (event) => {
        pointer.inside = false;
        if (!hoverWanted) return;
        flushHover();
        plot.pointer_leave(...toPixels(event), modifierBits(event));
        drainEvents();
    };

    const onPointerUp = (event) => {
        flushHover();
        const [px, py] = toPixels(event);
        const viewChanged = plot.release(px, py, event.button, modifierBits(event), event.timeStamp);
        if (canvas.hasPointerCapture(event.pointerId)) {
            canvas.releasePointerCapture(event.pointerId);
        }
        drainEvents();
        // A pan has already moved the view; Python only learns of it here.
        if (viewChanged) syncView();
        // A box-zoom applies its new view only on release (not on every
        // move, unlike pan), and the marquee overlay needs to disappear
        // either way; redraw unconditionally to cover both.
        requestDraw();
    };

    // Replace the browser's context menu only when a callback wants the
    // right button, so the menu stays available otherwise.
    const onContextMenu = (event) => {
        const wanted = model.get("_events");
        if (wanted.includes("press") || wanted.includes("release") || wanted.includes("click")) {
            event.preventDefault();
        }
    };

    // Unlike `pointerup`, a `pointercancel` (the OS/browser interrupting the
    // gesture) must not commit anything: no box-zoom, no click. `Plot.cancel`
    // discards the in-progress drag outright.
    const onPointerCancel = (event) => {
        dropPendingHover();
        plot.cancel(...toPixels(event));
        drainEvents();
        if (canvas.hasPointerCapture(event.pointerId)) {
            canvas.releasePointerCapture(event.pointerId);
        }
        requestDraw();
    };

    const onWheel = (event) => {
        const [px, py] = toPixels(event);
        // deltaMode 1 is lines, 2 is pages; normalise both to pixels.
        const lines = event.deltaMode === 1;
        const pages = event.deltaMode === 2;
        const scaleX = lines ? 16 : pages ? canvas.clientWidth : 1;
        const scaleY = lines ? 16 : pages ? canvas.clientHeight : 1;
        flushHover();
        const zoomed = plot.scroll(px, py, event.deltaX * scaleX, event.deltaY * scaleY, modifierBits(event));
        drainEvents();
        // Only claim the wheel event (blocking the page/notebook from
        // scrolling under the cursor) when it did something: the pan/zoom
        // tool zoomed, or a `scroll` callback wants the wheel.
        if (zoomed) {
            event.preventDefault();
            requestDraw();
            syncView();
        } else if (model.get("_events").includes("scroll")) {
            event.preventDefault();
        }
    };


    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerCancel);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("contextmenu", onContextMenu);
    canvas.addEventListener("keydown", onKeyDown);
    canvas.addEventListener("keyup", onKeyUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    const observer = new ResizeObserver(() => {
        if (sizeCanvas()) {
            plot.resize(canvas.width, canvas.height);
            requestDraw();
        }
    });
    observer.observe(container);

    const onArtistsChange = () => {
        const rescaled = applyArtists();
        if (rescaled.length > 0) {
            syncViewBackForAxes(rescaled);
            model.save_changes();
        }
        requestDraw();
    };
    model.on("change:_artists", onArtistsChange);

    const onLabelsChange = () => {
        applyLabels();
        requestDraw();
    };
    model.on("change:titles", onLabelsChange);
    model.on("change:xlabels", onLabelsChange);
    model.on("change:ylabels", onLabelsChange);

    const allAxes = Array.from({ length: naxes }, (_, i) => i);
    const onViewChange = () => {
        applyViewForAxes(allAxes);
        requestDraw();
    };
    model.on("change:view", onViewChange);

    const onSizeChange = () => {
        container.style.width = `${model.get("width")}px`;
        container.style.height = `${model.get("height")}px`;
    };
    model.on("change:width", onSizeChange);
    model.on("change:height", onSizeChange);

    // Returned teardown stops the render loop and frees the GPU surface when the
    // cell is re-executed; without it every re-run leaks a WebGPU context.
    return () => {
        observer.disconnect();
        clearTimeout(viewSyncTimer);
        canvas.removeEventListener("pointerdown", onPointerDown);
        canvas.removeEventListener("pointermove", onPointerMove);
        canvas.removeEventListener("pointerup", onPointerUp);
        canvas.removeEventListener("pointercancel", onPointerCancel);
        canvas.removeEventListener("pointerleave", onPointerLeave);
        cancelAnimationFrame(hoverFrame);
        cancelAnimationFrame(dragFrame);
        canvas.removeEventListener("contextmenu", onContextMenu);
        canvas.removeEventListener("keydown", onKeyDown);
        canvas.removeEventListener("keyup", onKeyUp);
        canvas.removeEventListener("wheel", onWheel);
        model.off("change:_artists", onArtistsChange);
        model.off("change:titles", onLabelsChange);
        model.off("change:xlabels", onLabelsChange);
        model.off("change:ylabels", onLabelsChange);
        model.off("change:view", onViewChange);
        model.off("change:width", onSizeChange);
        model.off("change:height", onSizeChange);
        model.off("change:_toolbar", applyToolbar);
        model.off("change:_toolbar_mode", applyMode);
        model.off("msg:custom", onMessage);
        plot.free();
    };
}

export default { render };
