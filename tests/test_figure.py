import json

import numpy as np
import pytest

import rustyplot as rp
from rustyplot._data import from_bytes

NO_FIELD_MASK = {"color": [], "cmap": ""}
NO_LINE_MASK = {"active": False, "style": "", "width": None, "color": [], "marker": ""}


def artists(fig, kind=None):
    return [a for a in fig._artists if kind is None or a["kind"] == kind]


def f32(buf):
    return np.frombuffer(buf, dtype=np.float32)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    return rng.normal(size=100), rng.normal(size=100)


def test_subplots_returns_a_figure_and_single_axes():
    fig, ax = rp.subplots()
    assert isinstance(fig, rp.Figure)
    assert isinstance(ax, rp.Axes)
    assert fig.nrows == 1 and fig.ncols == 1


def test_subplots_grid_returns_a_tuple_of_axes():
    fig, axes = rp.subplots(1, 2)
    assert len(axes) == 2
    assert all(isinstance(a, rp.Axes) for a in axes)


def test_non_positive_grid_dimensions_are_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        rp.subplots(0, 2)
    with pytest.raises(ValueError, match="at least 1"):
        rp.subplots(1, -1)


def test_scatter_adds_an_artist_with_binary_buffers(data):
    x, y = data
    fig, ax = rp.subplots()
    ax.scatter(x, y)
    (spec,) = artists(fig)
    assert (spec["kind"], spec["axes"]) == ("scatter", 0)
    assert f32(spec["buffers"]["x"]).tolist() == x.astype(np.float32).tolist()
    assert f32(spec["buffers"]["y"]).tolist() == y.astype(np.float32).tolist()
    assert len(spec["buffers"]["color"]) == 4 * 4 * len(x)


def test_data_is_not_json_encoded(data):
    """Arrays must travel as raw bytes; JSON would dominate the transfer cost.

    Checked against the real widget serialiser: every buffer must be lifted
    out of the JSON state, wherever it is nested. This is also what makes
    the data survive being set before the widget is ever displayed: state
    held in traits (unlike a custom `send()` message) is replayed in full
    the first time a browser-side model is created.
    """
    from ipywidgets.widgets.widget import _remove_buffers

    x, y = data
    fig, ax = rp.subplots()
    ax.scatter(x, y)
    ax.plot(x, y, line={"style": "solid"})
    state, buffer_paths, buffers = _remove_buffers({"_artists": fig._artists})
    assert len(buffers) == 4 + 3
    assert all(path[0] == "_artists" for path in buffer_paths)
    json.dumps(state)  # raises if any raw bytes were left in the JSON state
    assert all(isinstance(b, (bytes, memoryview)) for b in buffers)


def test_scatter_on_one_axes_does_not_touch_another(data):
    x, y = data
    fig, (left, right) = rp.subplots(1, 2)
    left.scatter(x, y)
    assert [a["axes"] for a in artists(fig)] == [0]


def test_held_scatters_on_several_axes_all_land(data):
    x, y = data
    fig, (left, right) = rp.subplots(1, 2)
    with fig.hold():
        left.scatter(x, y)
        right.scatter(x, y)
    assert [a["axes"] for a in artists(fig)] == [0, 1]


def test_wasm_bundle_is_attached(data):
    fig, ax = rp.subplots()
    assert fig._wasm_binary[:4] == b"\x00asm"
    assert "Plot" in fig._wasm_js


def test_mismatched_lengths_are_rejected():
    fig, ax = rp.subplots()
    with pytest.raises(ValueError, match="has 3 elements but"):
        ax.scatter([1.0, 2.0, 3.0], [1.0, 2.0])


def test_repeated_scatter_calls_accumulate(data):
    """As in matplotlib, a second `scatter()` adds an artist rather than
    replacing the first."""
    fig, ax = rp.subplots()
    first = ax.scatter(*data)
    second = ax.scatter(*data)
    assert len(artists(fig)) == 2
    assert first._id != second._id


def test_title_and_labels_are_stored_per_axes():
    fig, (left, right) = rp.subplots(1, 2)
    left.title = "left plot"
    right.xlabel = "time"
    right.ylabel = "value"
    assert fig.titles == ["left plot", ""]
    assert fig.xlabels == ["", "time"]
    assert fig.ylabels == ["", "value"]
    assert left.title == "left plot"
    assert right.xlabel == "time"


def test_xlim_reads_back_the_synced_view():
    fig, ax = rp.subplots()
    fig.view = [[1.0, 2.0, 3.0, 4.0]]
    assert ax.xlim == (1.0, 2.0)
    assert ax.ylim == (3.0, 4.0)


def test_xlim_write_updates_only_that_axes_view():
    fig, (left, right) = rp.subplots(1, 2)
    left.xlim = (0.0, 5.0)
    assert fig.view[0] == [0.0, 5.0, 0.0, 1.0]
    assert fig.view[1] == [0.0, 1.0, 0.0, 1.0]


def test_xlim_write_marks_that_axes_view_explicit():
    """The frontend must not silently discard an explicit xlim/ylim under a
    fresh autoscale; it uses `_view_explicit` to tell the two apart."""
    fig, ax = rp.subplots()
    assert fig._view_explicit == [False]
    ax.xlim = (0.0, 5.0)
    assert fig._view_explicit == [True]


def test_scatter_clears_the_explicit_view_flag(data):
    """A fresh `scatter()` reframes the axes, so any previous explicit
    xlim/ylim must not immediately override the new autoscale."""
    fig, ax = rp.subplots()
    ax.xlim = (0.0, 5.0)
    assert fig._view_explicit == [True]
    ax.scatter(*data)
    assert fig._view_explicit == [False]


def test_plot_appends_a_line_artist(data):
    x, y = data
    fig, ax = rp.subplots()
    ax.plot(x, y, line={"style": "solid", "width": 2}, marker={"style": "o"})
    (spec,) = artists(fig, "line")
    assert spec["axes"] == 0
    assert f32(spec["buffers"]["x"]).tolist() == x.astype(np.float32).tolist()
    assert spec["props"] == {"width": 2.0, "style": "solid", "marker": "o", "marker_size": 6.0, "masked": NO_LINE_MASK,
                             "errorbars": {"width": 1.0, "cap": 6.0, "color": []}, "picker": None}


def test_repeated_plot_calls_accumulate_lines(data):
    x, y = data
    fig, ax = rp.subplots()
    ax.plot(x, y, line={"style": "solid"})
    ax.plot(x, y, line={"style": "dashed"})
    assert [a["props"]["style"] for a in artists(fig, "line")] == ["solid", "dashed"]


def test_plot_on_one_axes_does_not_touch_another(data):
    x, y = data
    fig, (left, right) = rp.subplots(1, 2)
    left.plot(x, y, line={"style": "solid"})
    assert [a["axes"] for a in artists(fig, "line")] == [0]


def test_plot_without_a_line_or_a_marker_is_an_error(data):
    x, y = data
    fig, ax = rp.subplots()
    with pytest.raises(ValueError, match="nothing to draw"):
        ax.plot(x, y, line=None)


def test_plot_defaults_to_a_solid_line_of_width_two(data):
    fig, ax = rp.subplots()
    ax.plot(*data)
    props = artists(fig)[0]["props"]
    assert (props["style"], props["width"], props["marker"]) == ("solid", 2.0, "")


def test_plot_with_line_none_draws_markers_only(data):
    fig, ax = rp.subplots()
    ax.plot(*data, line=None, marker={"style": "o"})
    assert artists(fig)[0]["props"]["style"] == ""


def test_successive_lines_cycle_through_the_default_colours(data):
    fig, ax = rp.subplots()
    for _ in range(11):
        ax.plot(*data)
    got = [f32(a["buffers"]["color"]).tolist() for a in artists(fig)]
    want = [rp._data.to_colors(c, 1).ravel().tolist() for c in rp._axes.COLOR_CYCLE]
    assert got[:10] == want
    assert got[10] == got[0]
    assert len({tuple(g) for g in got}) == 10


def test_an_explicit_colour_does_not_use_up_a_cycle_step(data):
    fig, ax = rp.subplots()
    ax.plot(*data)
    ax.plot(*data, color="#000000")
    ax.plot(*data, line={"color": "#000000"})
    ax.plot(*data)
    got = [f32(a["buffers"]["color"]).tolist() for a in artists(fig)]
    assert got[3] == rp._data.to_colors(rp._axes.COLOR_CYCLE[1], 1).ravel().tolist()


def test_scatters_and_lines_share_the_colour_cycle(data):
    fig, ax = rp.subplots()
    ax.scatter(*data)
    ax.plot(*data)
    pts = ax.scatter(*data, color="#000000")
    third = ax.scatter(*data)
    got = [f32(a["buffers"]["color"])[:4].tolist() for a in artists(fig)]
    want = [rp._data.to_colors(rp._axes.COLOR_CYCLE[i], 1).tolist() for i in (0, 1, 2)]
    assert [got[0], got[1], got[3]] == want
    # The default survives a change of point count.
    third.xy = np.zeros((3, 2))
    assert tuple(third.color[0]) == tuple(want[2])


def test_the_colour_cycle_is_per_axes(data):
    fig, ax = rp.subplots(1, 2)
    ax[0].plot(*data)
    ax[1].plot(*data)
    first, second = (f32(a["buffers"]["color"]).tolist() for a in artists(fig))
    assert first == second


def test_plot_rejects_an_unsupported_line_style(data):
    x, y = data
    fig, ax = rp.subplots()
    with pytest.raises(ValueError, match="unsupported line style"):
        ax.plot(x, y, line={"style": "dotted"})


def test_plot_rejects_an_unsupported_marker_style(data):
    x, y = data
    fig, ax = rp.subplots()
    with pytest.raises(ValueError, match="unsupported marker style"):
        ax.plot(x, y, marker={"style": "x"})


def test_plot_clears_the_explicit_view_flag(data):
    fig, ax = rp.subplots()
    ax.xlim = (0.0, 5.0)
    assert fig._view_explicit == [True]
    ax.plot(*data, line={"style": "solid"})
    assert fig._view_explicit == [False]


def test_plot_line_color_overrides_top_level_color(data):
    """`line["color"]` takes priority over the separate `color=` argument."""
    x, y = data
    fig, ax = rp.subplots()
    ax.plot(x, y, line={"style": "solid", "color": "#ff0000"}, color="#0000ff")
    got = f32(artists(fig)[0]["buffers"]["color"]).tolist()
    want = rp._data.to_colors("#ff0000", 1).ravel().tolist()
    assert got == want


def test_plot_line_color_falls_back_to_top_level_color(data):
    x, y = data
    fig, ax = rp.subplots()
    ax.plot(x, y, line={"style": "solid"}, color="#0000ff")
    got = f32(artists(fig)[0]["buffers"]["color"]).tolist()
    want = rp._data.to_colors("#0000ff", 1).ravel().tolist()
    assert got == want


def test_module_level_plot_creates_a_single_axes_figure(data):
    fig = rp.plot(*data, line={"style": "solid"})
    assert isinstance(fig, rp.Figure)
    assert len(artists(fig, "line")) == 1


def mouse(name="click", **kw):
    return {
        "type": "event", "name": name, "axes": 0, "x": 1.5, "y": -2.0, "px": 10.0, "py": 20.0,
        "button": "left", "modifiers": [], "clicks": 1, "hits": [], **kw,
    }


def test_click_callbacks_receive_a_mouse_event(data):
    fig, ax = rp.subplots()
    seen = []
    fig.on_click(seen.append)
    fig._handle_frontend_msg(fig, mouse(modifiers=["shift"], button="right"), [])
    (event,) = seen
    assert isinstance(event, rp.Event)
    assert event.axes is ax and (event.x, event.y) == (1.5, -2.0)
    assert event.button == "right" and event.modifiers == frozenset({"shift"})
    assert event.hits == ()


def test_key_events_carry_the_key_and_the_hits_under_the_pointer(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data, picker=True)
    seen = []
    cid = fig.connect("key_press", seen.append)
    hit = {"artist": pts._id, "index": 2, "x": 1.0, "y": 2.0}
    fig._handle_frontend_msg(fig, mouse("key_press", key="d", button=None, clicks=0, hits=[hit]), [])
    (event,) = seen
    assert event.key == "d" and event.button is None and event.axes is ax
    assert event.hits[0].artist is pts and event.hits[0].index == 2
    assert fig._events == ["key_press"]
    fig.disconnect(cid)


def test_a_dragged_point_updates_python_quietly_from_the_drop(data):
    fig, ax = rp.subplots()
    pts = ax.scatter([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], draggable=True)
    assert pts.draggable and fig._events == ["drag_end"]
    rev = fig._artists[0]["rev"]
    sent = []
    fig.observe(lambda change: sent.append(change), names="_artists")
    seen = []
    fig.connect("drag_end", seen.append)
    hit = {"artist": pts._id, "index": 1, "x": 5.0, "y": -3.0}
    fig._handle_frontend_msg(fig, mouse("drag_end", hits=[hit]), [])
    assert pts.xy.tolist() == [[0.0, 0.0], [5.0, -3.0], [2.0, 2.0]]
    assert seen[0].hits[0].index == 1
    assert sent == [] and fig._artists[0]["rev"] == rev


def test_a_drop_meant_for_replaced_data_is_ignored(data):
    fig, ax = rp.subplots()
    pts = ax.scatter([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], draggable=True)
    old = fig._artists[0]["rev"]
    pts.xy = [[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]]
    hit = {"artist": pts._id, "index": 1, "x": 7.0, "y": 8.0, "rev": old}
    fig._handle_frontend_msg(fig, mouse("drag_end", hits=[hit]), [])
    assert pts.xy.tolist()[1] == [20.0, 20.0]


def test_draggable_can_be_switched_off_and_keeps_the_artist_reachable(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data, draggable=True)
    assert pts.draggable and pts._id in fig._pinned
    pts.draggable = False
    assert fig._events == [] and pts._id not in fig._pinned


def test_margin_events_have_no_axes(data):
    fig, ax = rp.subplots()
    seen = []
    fig.connect("press", seen.append)
    fig._handle_frontend_msg(fig, mouse("press", axes=None, x=None, y=None), [])
    assert seen[0].axes is None and seen[0].x is None


def test_connect_filters_by_name_and_disconnect_stops_delivery(data):
    fig, ax = rp.subplots()
    seen = []
    cid = fig.connect("press", seen.append)
    assert list(fig._events) == ["press"]
    fig._handle_frontend_msg(fig, mouse("release"), [])
    assert seen == []
    fig._handle_frontend_msg(fig, mouse("press"), [])
    assert len(seen) == 1
    fig.disconnect(cid)
    assert list(fig._events) == []
    fig._handle_frontend_msg(fig, mouse("press"), [])
    assert len(seen) == 1
    with pytest.raises(KeyError, match="fig.connect"):
        fig.disconnect(cid)


def test_connect_rejects_unknown_events(data):
    fig, ax = rp.subplots()
    with pytest.raises(ValueError, match="'press'.*'release'.*'click'"):
        fig.connect("hover", print)


def test_hover_events_are_connectable_and_carry_no_button(data):
    fig, ax = rp.subplots()
    seen = []
    for name in ("move", "enter", "leave"):
        fig.connect(name, seen.append)
    assert list(fig._events) == ["enter", "leave", "move"]
    fig._handle_frontend_msg(fig, mouse("enter", button=None, clicks=0), [])
    assert seen[0].name == "enter" and seen[0].button is None and seen[0].clicks == 0


def test_scroll_events_carry_the_wheel_delta(data):
    fig, ax = rp.subplots()
    seen = []
    fig.connect("scroll", seen.append)
    fig._handle_frontend_msg(fig, mouse("scroll", button=None, clicks=0, dx=1.5, dy=-40.0), [])
    assert (seen[0].dx, seen[0].dy) == (1.5, -40.0)
    fig._handle_frontend_msg(fig, mouse("press"), [])
    assert len(seen) == 1


def test_hits_resolve_to_handles_and_stale_ones_are_dropped(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data, picker=True)
    seen = []
    fig.connect("press", seen.append)
    hit = {"artist": pts._id, "index": 3, "x": 0.5, "y": 0.25}
    ghost = {"artist": 999, "index": 0, "x": 0.0, "y": 0.0}
    fig._handle_frontend_msg(fig, mouse("press", hits=[hit, ghost]), [])
    (h,) = seen[0].hits
    assert h.artist is pts and h.index == 3 and (h.x, h.y) == (0.5, 0.25)


def test_a_pickable_artist_is_found_without_keeping_its_handle(data):
    import gc

    fig, ax = rp.subplots()
    ax.scatter(*data, picker=True)
    ax.scatter(*data)
    gc.collect()
    assert len(fig._handles) == 1


def test_pickable_artists_are_pinned_only_while_pickable(data):
    fig, ax = rp.subplots()
    ax.plot(*data, picker=True)
    assert len(fig._pinned) == 1
    line = ax.plot(*data)
    assert len(fig._pinned) == 1
    line.picker = True
    assert len(fig._pinned) == 2
    line.picker = None
    line.remove()
    assert len(fig._pinned) == 1


def test_picker_property_round_trips_and_validates(data):
    fig, ax = rp.subplots()
    line = ax.plot(*data, marker={"style": "o"})
    assert line.picker is None
    line.picker = True
    assert line.picker is True and line._spec()["props"]["picker"] == {"radius": None}
    line.picker = 12
    assert line.picker == 12.0
    line.picker = None
    assert line.picker is None
    with pytest.raises(ValueError, match="tolerance in pixels"):
        line.picker = -1
    with pytest.raises(ValueError, match="tolerance in pixels"):
        ax.scatter(*data, picker="yes")


def test_unrelated_messages_are_ignored(data):
    fig, ax = rp.subplots()
    seen = []
    fig.on_click(seen.append)
    fig._handle_frontend_msg(fig, {"type": "something_else"}, [])
    assert seen == []


# --- artist handles and in-place data updates -------------------------------


def test_scatter_returns_a_mutable_handle(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    assert isinstance(pts, rp.ScatterArtist)
    np.testing.assert_allclose(pts.x, np.float32(data[0]))
    np.testing.assert_allclose(pts.y, np.float32(data[1]))


def test_plot_returns_a_mutable_handle(data):
    fig, ax = rp.subplots()
    line = ax.plot(*data, line={"style": "solid"})
    assert isinstance(line, rp.LineArtist)
    np.testing.assert_allclose(line.y, np.float32(data[1]))


def test_assigning_y_replaces_only_y(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    new_y = np.arange(100, dtype=np.float64)
    pts.y = new_y
    np.testing.assert_allclose(pts.y, new_y)
    np.testing.assert_allclose(pts.x, np.float32(data[0]))


def test_returned_arrays_are_read_only(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    with pytest.raises(ValueError):
        pts.y[0] = 1.0
    with pytest.raises(ValueError):
        pts.xy[0, 0] = 1.0


def test_xy_accepts_a_packed_point_array(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    points = np.random.default_rng(0).random((250, 2))
    pts.xy = points
    np.testing.assert_allclose(pts.x, np.float32(points[:, 0]))
    np.testing.assert_allclose(pts.y, np.float32(points[:, 1]))
    assert pts.xy.shape == (250, 2)


def test_xy_accepts_a_pair_of_arrays(data):
    fig, ax = rp.subplots()
    line = ax.plot(*data, line={"style": "solid"})
    line.xy = (np.arange(5), np.arange(5) * 2.0)
    np.testing.assert_allclose(line.x, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(line.y, [0, 2, 4, 6, 8])


def test_changing_only_one_coordinate_cannot_change_the_point_count(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    with pytest.raises(ValueError, match="pass both at once"):
        pts.y = np.arange(7)


def test_a_scalar_size_rebroadcasts_when_the_point_count_changes(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data, size=4.0)
    pts.xy = np.zeros((5, 2))
    np.testing.assert_allclose(pts.size, [4.0] * 5)
    assert pts.color.shape == (5, 4)


def test_per_point_style_of_the_old_length_asks_for_a_new_one(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data, size=np.full(100, 3.0))
    with pytest.raises(ValueError, match="per-point array of the old length"):
        pts.xy = np.zeros((5, 2))
    pts.set(xy=np.zeros((5, 2)), size=np.full(5, 2.0))
    np.testing.assert_allclose(pts.size, [2.0] * 5)


def test_updates_do_not_reframe_an_explicitly_limited_axes(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    ax.xlim = (-1.0, 1.0)
    assert fig._view_explicit == [True]
    pts.y = np.arange(100, dtype=np.float64)
    assert fig._view_explicit == [True]
    assert fig.view[0][:2] == [-1.0, 1.0]


def test_an_update_bumps_only_that_artists_rev(data):
    fig, ax = rp.subplots(1, 2)
    a = ax[0].scatter(*data)
    b = ax[1].scatter(*data)
    before = {s["id"]: s["rev"] for s in fig._artists}
    a.y = np.arange(100, dtype=np.float64)
    after = {s["id"]: s["rev"] for s in fig._artists}
    assert after[a._id] != before[a._id]
    assert after[b._id] == before[b._id]
    assert [s["id"] for s in fig._artists] == [a._id, b._id]


def test_an_update_never_clears_the_explicit_view(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    ax.xlim = (-1.0, 1.0)
    pts.y = np.arange(100, dtype=np.float64)
    assert fig._view_explicit == [True]


def test_remove_drops_the_artist_and_invalidates_the_handle(data):
    fig, ax = rp.subplots()
    keep = ax.scatter(*data)
    gone = ax.plot(*data, line={"style": "solid"})
    gone.remove()
    assert [s["id"] for s in fig._artists] == [keep._id]
    with pytest.raises(ValueError, match="has been removed"):
        gone.y = np.arange(100, dtype=np.float64)


def test_setting_both_xy_and_x_is_rejected(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    with pytest.raises(ValueError, match="not both"):
        pts.set(xy=np.zeros((5, 2)), x=np.zeros(5))


def test_unknown_keywords_are_rejected(data):
    fig, ax = rp.subplots()
    line = ax.plot(*data, line={"style": "solid"})
    with pytest.raises(TypeError, match="unexpected keyword"):
        line.set(colour="red")


def test_artists_keep_independent_styles(data):
    fig, ax = rp.subplots()
    first = ax.scatter(*data, size=1.0)
    second = ax.scatter(*data, size=5.0)
    first.y = np.arange(100, dtype=np.float64)
    np.testing.assert_allclose(first.size, [1.0] * 100)
    np.testing.assert_allclose(second.size, [5.0] * 100)


def test_a_rejected_style_leaves_the_artist_usable(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data, size=4.0)
    with pytest.raises(ValueError):
        pts.color = "not-a-colour"
    np.testing.assert_allclose(pts.color[0], [0x1F / 255, 0x77 / 255, 0xB4 / 255, 1.0], atol=1e-6)
    pts.y = np.arange(100, dtype=np.float64)
    np.testing.assert_allclose(pts.y, np.arange(100))


def test_an_unsupported_colour_is_not_reported_as_a_length_problem(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    with pytest.raises(ValueError, match="unknown colour"):
        pts.set(xy=np.zeros((5, 2)), color="not-a-colour")


def test_returned_arrays_cannot_be_made_writeable(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    for array in (pts.x, pts.xy, pts.size, pts.color):
        with pytest.raises(ValueError):
            array.flags.writeable = True


def test_a_two_by_two_array_is_two_points_not_a_pair():
    fig, ax = rp.subplots()
    pts = ax.scatter([0.0, 1.0], [0.0, 1.0])
    pts.xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(pts.x, [1.0, 3.0])
    np.testing.assert_allclose(pts.y, [2.0, 4.0])
    pts.xy = (np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    np.testing.assert_allclose(pts.x, [1.0, 2.0])
    np.testing.assert_allclose(pts.y, [3.0, 4.0])


def test_updates_inside_hold_land_together(data):
    fig, ax = rp.subplots()
    pts = ax.scatter(*data)
    line = ax.plot(*data, line={"style": "solid"})
    with fig.hold():
        pts.y = np.arange(100, dtype=np.float64)
        line.y = np.arange(100, dtype=np.float64)
        with fig.hold():
            line.y = np.arange(100, dtype=np.float64) * 2
    np.testing.assert_allclose(line.y, np.arange(100) * 2)
    np.testing.assert_allclose(pts.y, np.arange(100))


def test_line_handles_survive_later_plot_calls(data):
    fig, ax = rp.subplots(1, 2)
    first = ax[1].plot(*data, line={"style": "solid"})
    ax[0].plot(*data, line={"style": "solid"})
    ax[1].plot(*data, line={"style": "solid"})
    first.y = np.arange(100, dtype=np.float64)
    np.testing.assert_allclose(first.y, np.arange(100))
    assert [a["axes"] for a in artists(fig)] == [1, 0, 1]


def test_image_adds_an_artist_with_default_extent_and_binary_z():
    z = np.arange(6, dtype=np.float64).reshape(2, 3)
    fig, ax = rp.subplots()
    ax.image(z)
    (spec,) = artists(fig, "image")
    assert spec["buffers"]["z"] == z.astype(np.float32).tobytes()
    assert spec["props"] == {
        "nx": 3,
        "ny": 2,
        "extent": [-0.5, 2.5, -0.5, 1.5],
        "origin": "lower",
        "cmap": "viridis",
        "vmin": None,
        "vmax": None,
        "masked": NO_FIELD_MASK,
    }


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"z": np.zeros(4)}, "two-dimensional"),
        ({"z": np.zeros((2, 2, 3))}, "RGB"),
        ({"z": np.zeros((0, 3))}, "empty"),
        ({"z": np.zeros((2, 2)), "extent": (1, 0, 0, 1)}, "origin='upper'"),
        ({"z": np.zeros((2, 2)), "origin": "top"}, "lower, upper"),
        ({"z": np.zeros((2, 2)), "cmap": "nope"}, "viridis"),
        ({"z": np.zeros((2, 2)), "vmin": 2, "vmax": 1}, "less than"),
    ],
)
def test_image_rejects_bad_input_with_advice(kwargs, match):
    _, ax = rp.subplots()
    with pytest.raises(ValueError, match=match):
        ax.image(**kwargs)


def test_image_handle_updates_in_place_without_reframing():
    fig, ax = rp.subplots()
    img = ax.image(np.zeros((2, 3)))
    rev = artists(fig)[0]["rev"]
    img.set(z=np.ones((4, 5)), cmap="magma", vmax=3)
    (spec,) = artists(fig, "image")
    assert spec["rev"] != rev
    assert (spec["props"]["ny"], spec["props"]["nx"]) == (4, 5)
    # No explicit extent was given, so it follows the new shape.
    assert img.extent == (-0.5, 4.5, -0.5, 3.5)
    assert (img.cmap, img.vmin, img.vmax) == ("magma", None, 3.0)
    assert img.z.shape == (4, 5)
    with pytest.raises(ValueError):
        img.z[0, 0] = 1


def test_image_rejected_update_leaves_artist_unchanged():
    fig, ax = rp.subplots()
    img = ax.image(np.zeros((2, 2)), vmin=0, vmax=1)
    before = artists(fig)[0]
    with pytest.raises(ValueError):
        img.vmin = 5
    assert artists(fig)[0] is before


def test_image_explicit_extent_survives_a_new_shape():
    _, ax = rp.subplots()
    img = ax.image(np.zeros((2, 2)), extent=(0, 10, 0, 5))
    img.z = np.zeros((3, 3))
    assert img.extent == (0.0, 10.0, 0.0, 5.0)


def test_image_rejected_set_does_not_leak_into_later_updates():
    fig, ax = rp.subplots()
    img = ax.image(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        img.set(extent=(0, 10, 0, 5), cmap="nope")
    img.cmap = "magma"
    assert img.extent == (-0.5, 1.5, -0.5, 1.5)
    img.z = np.zeros((3, 3))
    assert img.extent == (-0.5, 2.5, -0.5, 2.5)


def test_image_validates_extent_and_limits_in_float32():
    _, ax = rp.subplots()
    with pytest.raises(ValueError, match="left < right"):
        ax.image(np.zeros((2, 2)), extent=(16777216, 16777217, 0, 1))
    with pytest.raises(ValueError, match="finite"):
        ax.image(np.zeros((2, 2)), vmax=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ax.image(np.zeros((2, 2)), vmin=1e300)


def test_heatmap_adds_an_artist_with_coordinates_as_binary_buffers():
    z = np.arange(6, dtype=np.float64).reshape(2, 3)
    x = np.array([0, 1, 10, 100.0])
    fig, ax = rp.subplots()
    hm = ax.heatmap(x, [0, 5, 6], z)
    (spec,) = artists(fig, "heatmap")
    assert spec["buffers"]["z"] == z.astype(np.float32).tobytes()
    assert spec["buffers"]["x"] == x.astype(np.float32).tobytes()
    assert spec["props"] == {
        "nx": 3,
        "ny": 2,
        "coord_shape": None,
        "cmap": "viridis",
        "vmin": None,
        "vmax": None,
        "masked": NO_FIELD_MASK,
    }
    assert hm.path == "rectilinear"
    np.testing.assert_array_equal(hm.y, [0, 5, 6])


def test_heatmap_accepts_centres_and_descending_coordinates():
    _, ax = rp.subplots()
    z = np.zeros((2, 3))
    ax.heatmap([0, 1, 3], [0, 1], z)
    ax.heatmap([3, 2, 1, 0], [1, 0, -1], z)
    ax.heatmap([1, 1, 2, 3], [0, 1], z)


@pytest.mark.parametrize(
    "x, y, match",
    [
        ([0, 1, 2, 3, 4], [0, 1], r"3 values.*4 values"),
        ([0, 1, 3], [0, 1, 2, 3], r"2 values.*3 values"),
        ([0, 2, 1], [0, 1], "sorted"),
        ([0, np.nan, 1], [0, 1], "finite"),
        ([1, 1, 1], [0, 1], "no extent"),
        ([0, 1, 2], np.zeros((2, 2)), "1-D.*2-D"),
    ],
)
def test_heatmap_rejects_bad_coordinates_with_advice(x, y, match):
    _, ax = rp.subplots()
    with pytest.raises(ValueError, match=match):
        ax.heatmap(x, y, np.zeros((2, 3)))


def test_heatmap_single_cell_needs_edges():
    _, ax = rp.subplots()
    ax.heatmap([0, 2], [0, 1], np.zeros((1, 1)))
    with pytest.raises(ValueError, match="2 cell edges"):
        ax.heatmap([1], [0.5], np.zeros((1, 1)))


def test_heatmap_update_checks_coordinates_against_the_new_shape():
    fig, ax = rp.subplots()
    hm = ax.heatmap([0, 1, 3], [0, 1], np.zeros((2, 3)))
    before = artists(fig)[0]
    with pytest.raises(ValueError, match="x"):
        hm.z = np.zeros((2, 5))
    assert artists(fig)[0] is before
    hm.set(z=np.zeros((3, 2)), x=[0, 4], y=[0, 1, 2])
    assert (hm.z.shape, hm.x.tolist(), hm.y.tolist()) == ((3, 2), [0, 4], [0, 1, 2])
    hm.cmap = "magma"
    assert hm.cmap == "magma"
    assert hm.z.shape == (3, 2)


def test_heatmap_rejects_centres_whose_inferred_edges_overflow_float32():
    fig, ax = rp.subplots()
    with pytest.raises(ValueError, match="overflow"):
        ax.heatmap([2e38, 3e38], [0, 1], np.zeros((1, 2)))
    hm = ax.heatmap([0, 1], [0, 1], np.zeros((1, 2)))
    before = artists(fig)[0]
    with pytest.raises(ValueError, match="overflow"):
        hm.set(x=[2e38, 3e38], cmap="magma")
    assert artists(fig)[0] is before
    assert hm.cmap == "viridis"


def polar(ny, nx):
    r, theta = np.meshgrid(np.linspace(1, 2, nx), np.linspace(0, np.pi, ny))
    return r * np.cos(theta), r * np.sin(theta)


def test_heatmap_with_2d_coordinates_is_curvilinear():
    x, y = polar(5, 4)  # corners of a (4, 3) grid
    fig, ax = rp.subplots()
    hm = ax.heatmap(x, y, np.zeros((4, 3)))
    (spec,) = artists(fig, "heatmap")
    assert spec["props"]["coord_shape"] == [5, 4]
    assert spec["buffers"]["x"] == x.astype(np.float32).tobytes()
    assert hm.path == "curvilinear"
    assert hm.x.shape == (5, 4)
    # Centres of the same grid are accepted too.
    cx, cy = polar(4, 3)
    assert ax.heatmap(cx, cy, np.zeros((4, 3))).y.shape == (4, 3)


@pytest.mark.parametrize(
    "zshape, x, y, match",
    [
        ((3, 3), np.zeros((5, 5)), np.zeros((5, 5)), r"\(3, 3\).*\(4, 4\)"),
        ((3, 3), np.zeros((3, 3)), np.zeros((3, 4)), "same shape"),
        ((3, 3), np.zeros((3, 3)), np.zeros(3), "1-D.*2-D"),
        ((3, 3), np.full((3, 3), np.nan), np.zeros((3, 3)), "NaN.*`z`"),
        ((1, 1), np.zeros((1, 1)), np.zeros((1, 1)), r"\(2, 2\)"),
        ((2, 2), np.array([[-3e38, 0], [3e38, -3e38]]), np.zeros((2, 2)), "overflow"),
    ],
)
def test_curvilinear_heatmap_rejects_bad_coordinates_with_advice(zshape, x, y, match):
    _, ax = rp.subplots()
    with pytest.raises(ValueError, match=match):
        ax.heatmap(x, y, np.zeros(zshape))


def test_heatmap_switches_between_grid_kinds_in_place():
    fig, ax = rp.subplots()
    hm = ax.heatmap([0, 1, 2, 3], [0, 1, 2], np.zeros((2, 3)))
    before = artists(fig)[0]
    with pytest.raises(ValueError, match="1-D.*2-D"):
        hm.x = np.zeros((3, 4))
    assert artists(fig)[0] is before
    x, y = polar(3, 4)
    hm.set(x=x, y=y)
    assert hm.path == "curvilinear" and hm.x.shape == (3, 4)
    # A reshaped z needs coordinates of the new shape.
    with pytest.raises(ValueError, match="shape"):
        hm.z = np.zeros((4, 4))
    hm.set(x=[0, 1, 2], y=[0, 1], cmap="magma")
    assert hm.path == "rectilinear"


def test_style_only_heatmap_updates_leave_the_coordinate_buffers_alone():
    fig, ax = rp.subplots()
    x, y = polar(5, 4)
    hm = ax.heatmap(x, y, np.zeros((4, 3)))
    before = artists(fig)[0]["buffers"]
    hm.set(cmap="magma", vmin=0, vmax=2)
    after = artists(fig)[0]
    assert after["buffers"]["x"] is before["x"] and after["props"]["coord_shape"] == [5, 4]
    hm.z = np.ones((4, 3))
    assert artists(fig)[0]["buffers"]["x"] is before["x"]


def _hm_axes():
    fig, ax = rp.subplots()
    return fig, ax, ax.image(np.random.default_rng(0).random((4, 5)))


def test_colorbar_adds_a_bufferless_artist_that_references_its_source():
    fig, ax, img = _hm_axes()
    cb = ax.colorbar(img, label="T [K]")
    (spec,) = artists(fig, "colorbar")
    assert spec["buffers"] == {}
    assert spec["props"]["source"] == artists(fig, "image")[0]["id"]
    assert (cb.loc, cb.orientation, cb.label, cb.width, cb.length, cb.pad) == (
        "right", "vertical", "T [K]", 14, "100%", 8,
    )


def test_colorbar_sizes_accept_pixels_and_percentages():
    fig, ax, img = _hm_axes()
    cb = ax.colorbar(img, loc="bottom", width="3%", length=120)
    props = artists(fig, "colorbar")[0]["props"]
    assert props["width"] == pytest.approx(0.03) and props["width_fraction"]
    assert props["length"] == 120 and not props["length_fraction"]
    assert cb.width == "3%" and cb.orientation == "horizontal"
    cb.set(width=20, label="x")
    assert (cb.width, cb.label) == (20, "x")


@pytest.mark.parametrize("bad", ["wide", 0, -3, "0%", float("nan")])
def test_colorbar_rejects_bad_sizes(bad):
    _, ax, img = _hm_axes()
    with pytest.raises(ValueError, match="width"):
        ax.colorbar(img, width=bad)


def test_colorbar_rejects_bad_placement_with_advice():
    _, ax, img = _hm_axes()
    with pytest.raises(ValueError, match="not supported yet"):
        ax.colorbar(img, loc="upper right")
    with pytest.raises(ValueError, match="loc='bottom'"):
        ax.colorbar(img, loc="right", orientation="horizontal")
    ax.colorbar(img, loc="top", orientation="horizontal")


def test_colorbar_needs_a_grid_artist_on_this_axes():
    fig, ax = rp.subplots(1, 2)
    line = ax[0].plot([0, 1], [0, 1], line={"style": "solid"})
    with pytest.raises(TypeError, match="ax.image"):
        ax[0].colorbar(line)
    img = ax[1].image(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="different axes"):
        ax[0].colorbar(img)


def test_colorbar_keeps_an_explicit_view_and_can_be_removed():
    fig, ax, img = _hm_axes()
    ax.xlim = (0, 1)
    cb = ax.colorbar(img)
    assert fig._view_explicit == [True]
    cb.remove()
    assert not artists(fig, "colorbar")


def test_colorbar_rejects_an_artist_from_another_figure():
    _, ax1, img1 = _hm_axes()
    _, ax2, _ = _hm_axes()
    with pytest.raises(ValueError, match="different figure"):
        ax2.colorbar(img1)


def test_scatter_colour_by_value_sends_values_not_colours():
    fig, ax = rp.subplots()
    v = np.array([1.0, 5.0, 3.0, 9.0], dtype=np.float32)
    pts = ax.scatter([0, 1, 2, 3], [0, 1, 2, 3], color=v, cmap="magma", vmin=0)
    (spec,) = artists(fig, "scatter")
    assert set(spec["buffers"]) == {"x", "y", "size", "values"}
    assert spec["props"] == {"cmap": "magma", "vmin": 0.0, "vmax": None, "masked": NO_FIELD_MASK, "picker": None, "draggable": False}
    assert np.array_equal(pts.color, v) and (pts.cmap, pts.vmin) == ("magma", 0.0)
    # Changing the mapping alone does not touch the data.
    pts.vmax = 7
    assert artists(fig, "scatter")[0]["props"]["vmax"] == 7.0
    # Back to a plain colour: values are dropped, and so are the limits.
    pts.color = "#ff0000"
    spec = artists(fig, "scatter")[0]
    assert "values" not in spec["buffers"] and spec["props"]["vmin"] is None
    assert pts.color.shape == (4, 4)


@pytest.mark.parametrize(
    "color, n, mapped",
    [
        ((1, 0, 0), 3, False),
        ([1, 0, 0, 1], 4, False),
        (np.arange(3.0), 3, True),
        (np.arange(4.0), 4, True),
        (list(range(5)), 5, True),
        ("#ff0000", 5, False),
    ],
)
def test_scatter_color_container_decides_between_colour_and_values(color, n, mapped):
    _, ax = rp.subplots()
    pts = ax.scatter(np.arange(n), np.arange(n), color=color)
    assert (pts.color.ndim == 1) == mapped


def test_scatter_value_errors_say_what_to_do():
    _, ax = rp.subplots()
    with pytest.raises(ValueError, match="one value per point"):
        ax.scatter([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], color=np.arange(3.0))
    with pytest.raises(ValueError, match="plain colour"):
        ax.scatter([0, 1], [0, 1], color="#ff0000", vmin=0)
    with pytest.raises(ValueError, match="unknown colormap"):
        ax.scatter([0, 1], [0, 1], color=np.arange(2.0), cmap="nope")


def test_colorbar_follows_a_scatter_coloured_by_value_only():
    fig, ax = rp.subplots()
    plain = ax.scatter([0, 1], [0, 1])
    with pytest.raises(ValueError, match="coloured directly"):
        ax.colorbar(plain)
    pts = ax.scatter([0, 1], [0, 1], color=np.arange(2.0))
    cb = ax.colorbar(pts)
    assert artists(fig, "colorbar")[0]["props"]["source"] == artists(fig, "scatter")[1]["id"]
    assert cb.orientation == "vertical"


def test_changing_only_the_mapping_keeps_the_values_already_sent():
    fig, ax = rp.subplots()
    values = np.arange(5, dtype=np.float32)
    pts = ax.scatter(np.arange(5), np.arange(5), color=values)
    values[:] = 99  # the caller reuses their array
    pts.vmax = 10
    np.testing.assert_allclose(pts.color, np.arange(5))
    pts.y = np.zeros(5)
    np.testing.assert_allclose(pts.color, np.arange(5))


def test_masked_arrays_reach_the_renderer_as_nan():
    fig, ax = rp.subplots()
    y = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
    line = ax.plot([0, 1, 2], y)
    pts = ax.scatter([0, 1, 2], y)
    img = ax.image(np.ma.masked_array(np.arange(6.0).reshape(2, 3), mask=[[0, 0, 1], [0, 0, 0]]))
    np.testing.assert_array_equal(np.isnan(line.y), [False, True, False])
    np.testing.assert_array_equal(np.isnan(pts.y), [False, True, False])
    np.testing.assert_array_equal(np.isnan(img.z), [[False, False, True], [False] * 3])


def test_masked_integer_arrays_are_accepted():
    fig, ax = rp.subplots()
    values = np.ma.masked_array([1, 2, 3], mask=[False, True, False])
    pts = ax.scatter([0, 1, 2], [0, 1, 2], color=values)
    np.testing.assert_array_equal(np.isnan(pts.color), [False, True, False])


def test_masked_line_style_is_validated_and_inherits_what_is_left_out():
    fig, ax = rp.subplots()
    y = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
    line = ax.plot([0, 1, 2], y)
    assert line.masked is None
    line.masked = {}  # same as None: masked points stay hidden
    assert line.masked is None
    line.masked = {"style": "dashed"}
    assert line.masked == {"style": "dashed", "width": None, "color": None, "marker": None}
    line.masked = {"style": "solid", "width": 1, "color": "red", "marker": "o"}
    assert line.masked == {"style": "solid", "width": 1.0, "color": (1.0, 0.0, 0.0, 1.0), "marker": "o"}
    line.masked = None
    assert line.masked is None
    with pytest.raises(ValueError, match="masked line style"):
        ax.plot([0, 1], [0, 1], masked={"style": "dotted"})
    with pytest.raises(ValueError, match="masked marker style"):
        ax.plot([0, 1], [0, 1], masked={"marker": "^"})
    with pytest.raises(TypeError, match="style"):
        ax.plot([0, 1], [0, 1], masked={"colour": "#ff0000"})


def test_masked_line_sends_the_data_under_the_mask_only_when_there_is_some():
    fig, ax = rp.subplots()
    x = np.ma.masked_array([0.0, 1.0, 2.0], mask=[0, 0, 1])
    y = np.ma.masked_array([5.0, 6.0, 7.0], mask=[0, 1, 0])
    line = ax.plot(x, y, masked={"color": "red"})
    buffers = artists(fig, "line")[0]["buffers"]
    np.testing.assert_array_equal(from_bytes(buffers["under_x"]), [np.nan, np.nan, 2.0])
    np.testing.assert_array_equal(from_bytes(buffers["under_y"]), [np.nan, 6.0, np.nan])
    np.testing.assert_array_equal(from_bytes(buffers["y"]), [5.0, np.nan, 7.0])
    line.set(x=[0, 1, 2], y=[1, 2, 3])
    buffers = artists(fig, "line")[0]["buffers"]
    assert "under_x" not in buffers and "under_y" not in buffers
    plain = ax.plot([0, 1], [0, 1])
    assert "under_y" not in artists(fig, "line")[1]["buffers"]


def test_masked_cmap_or_color_restyles_scatter_values():
    fig, ax = rp.subplots()
    values = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False])
    pts = ax.scatter([0, 1, 2], [0, 1, 2], color=values, masked={"cmap": "gray"})
    assert pts.masked == {"cmap": "gray"}
    spec = artists(fig, "scatter")[0]
    np.testing.assert_array_equal(from_bytes(spec["buffers"]["masked"]), [np.nan, 2.0, np.nan])
    np.testing.assert_array_equal(np.isnan(pts.color), [False, True, False])
    pts.y = [3, 2, 1]  # the data under the mask survives an update that leaves colour alone
    assert "masked" in artists(fig, "scatter")[0]["buffers"]
    pts.masked = {"color": "#00ff00"}
    assert pts.masked == {"color": (0.0, 1.0, 0.0, 1.0)}
    pts.color = np.arange(3.0)  # no mask any more
    assert "masked" not in artists(fig, "scatter")[0]["buffers"]
    with pytest.raises(ValueError, match="not both"):
        pts.masked = {"color": "#00ff00", "cmap": "gray"}
    with pytest.raises(ValueError, match="plain colour"):
        ax.scatter([0, 1], [0, 1], color="#ff0000", masked={"cmap": "gray"})


def test_masked_image_and_heatmap_keep_the_data_under_the_mask():
    fig, ax = rp.subplots()
    z = np.ma.masked_array(np.arange(6.0).reshape(2, 3), mask=[[0, 0, 1], [0, 0, 0]])
    img = ax.image(z, masked={"color": "#ff0000"})
    hm = ax.heatmap(np.arange(3), np.arange(2), z)
    np.testing.assert_array_equal(
        from_bytes(artists(fig, "image")[0]["buffers"]["masked"]).reshape(2, 3),
        [[np.nan, np.nan, 2.0], [np.nan] * 3],
    )
    assert img.masked == {"color": (1.0, 0.0, 0.0, 1.0)} and hm.masked is None
    hm.masked = {"cmap": "gray"}
    assert artists(fig, "heatmap")[0]["props"]["masked"] == {"color": [], "cmap": "gray"}
    img.z = np.arange(6.0).reshape(2, 3)
    assert "masked" not in artists(fig, "image")[0]["buffers"]
    assert img.masked == {"color": (1.0, 0.0, 0.0, 1.0)}


def test_any_matplotlib_colormap_and_its_reversal_is_accepted():
    fig, ax = rp.subplots()
    img = ax.image(np.arange(4.0).reshape(2, 2), cmap="Greys")
    img.cmap = "viridis_r"
    ax.scatter([0, 1], [0, 1], color=np.arange(2.0), cmap="RdBu_r", masked={"cmap": "Greys"})
    with pytest.raises(ValueError, match="Did you mean 'viridis'"):
        img.cmap = "Viridis"
    with pytest.raises(ValueError, match="append `_r`"):
        ax.image(np.zeros((2, 2)), cmap="nope")


def test_a_masked_line_style_needs_a_line():
    _, ax = rp.subplots()
    with pytest.raises(ValueError, match="no line"):
        ax.plot([0, 1], [0, 1], line=None, marker={"style": "o"}, masked={"width": 1})
    markers = ax.plot([0, 1], [0, 1], line=None, marker={"style": "o"}, masked={"color": "red"})
    with pytest.raises(ValueError, match="no line"):
        markers.masked = {"style": "dashed"}
    markers.masked = None


def test_matplotlib_alias_names_are_accepted():
    _, ax = rp.subplots()
    assert ax.image(np.zeros((2, 2)), cmap="grey").cmap == "grey"


def test_html_colour_names_are_accepted_wherever_a_colour_is():
    fig, ax = rp.subplots()
    line = ax.plot([0, 1, 2], [0, 1, 2], color="Magenta", masked={"color": "rebeccapurple"})
    assert line.masked["color"][:3] == pytest.approx((0.4, 0.2, 0.6))
    pts = ax.scatter([0, 1], [0, 1], color="red")
    np.testing.assert_allclose(pts.color, [[1, 0, 0, 1]] * 2)
    with pytest.raises(ValueError, match="HTML colour name"):
        ax.scatter([0, 1], [0, 1], color="mageta")
    with pytest.raises(ValueError, match="#rrggbb"):
        ax.scatter([0, 1], [0, 1], color="#12")


def _drawn(fig, artist):
    buffers = fig._artist_spec(artist._id)["buffers"]
    return from_bytes(buffers["x"]), from_bytes(buffers["y"])


@pytest.mark.parametrize(
    "where, xs, ys",
    [
        ("pre", [0, 0, 1, 1, 2], [1, 2, 2, 3, 3]),
        ("post", [0, 1, 1, 2, 2], [1, 1, 2, 2, 3]),
        ("mid", [0, 0.5, 0.5, 1.5, 1.5, 2], [1, 1, 2, 2, 3, 3]),
    ],
)
def test_step_where_matches_matplotlib(where, xs, ys):
    fig, ax = rp.subplots()
    s = ax.step([0, 1, 2], [1, 2, 3], where=where)
    x2, y2 = _drawn(fig, s)
    np.testing.assert_allclose(x2, xs)
    np.testing.assert_allclose(y2, ys)


def test_step_with_bin_edges_needs_no_where():
    fig, ax = rp.subplots()
    s = ax.step([0, 1, 3, 4], [5, 6, 7])
    x2, y2 = _drawn(fig, s)
    np.testing.assert_allclose(x2, [0, 1, 1, 3, 3, 4])
    np.testing.assert_allclose(y2, [5, 5, 6, 6, 7, 7])
    assert s.where is None
    with pytest.raises(ValueError, match="bin edges"):
        ax.step([0, 1, 3, 4], [5, 6, 7], where="post")
    with pytest.raises(ValueError, match="3 x values"):
        ax.step([0, 1, 2, 3, 4], [5, 6, 7])


def test_step_handle_keeps_user_data_and_redraws_on_assignment():
    fig, ax = rp.subplots()
    s = ax.step([0, 1, 2], [1, 2, 3], where="post")
    s.y = [3, 2, 1]
    np.testing.assert_allclose(s.y, [3, 2, 1])
    np.testing.assert_allclose(_drawn(fig, s)[1], [3, 3, 2, 2, 1])
    s.set(x=[0, 1, 2, 4], y=[1, 2, 3])
    assert s.where is None
    np.testing.assert_allclose(_drawn(fig, s)[0], [0, 1, 1, 2, 2, 4])
    s.set(x=[0, 1, 2], where="pre")
    assert s.where == "pre"
    with pytest.raises(ValueError, match="needs 1 x values"):
        s.y = [1]
    with pytest.raises(ValueError):
        s.x[0] = 5


def test_step_uses_the_colour_cycle_and_masked_gaps():
    fig, ax = rp.subplots()
    ax.plot([0, 1], [0, 1])
    s = ax.step([0, 1, 2], np.ma.masked_array([1.0, 2.0, 3.0], mask=[0, 1, 0]))
    assert np.isnan(_drawn(fig, s)[1]).sum() == 2
    with pytest.raises(ValueError, match="only a line"):
        ax.step([0, 1], [0, 1], line=None)


def test_step_snapshots_its_input_and_handles_xy_and_missing_x():
    fig, ax = rp.subplots()
    y = np.array([4, 5], dtype=np.float32)
    s = ax.step(np.array([0, 1], dtype=np.float32), y)
    y[0] = 9
    assert s.y[0] == 4
    s.y = y
    y[0] = 7
    assert s.y[0] == 9 and _drawn(fig, s)[1][0] == 9

    s.xy = np.array([[0, 4], [1, 5]])
    np.testing.assert_allclose(s.xy, [[0, 4], [1, 5]])
    edges = ax.step([0, 1, 2], [4, 5])
    with pytest.raises(ValueError, match="read `x` and `y`"):
        edges.xy

    spiky = ax.step([0, np.nan, 2], [1, 1000, 3], where="pre")
    ys = _drawn(fig, spiky)[1]
    assert not np.any(ys[np.isfinite(_drawn(fig, spiky)[0])] == 1000)


def test_masked_step_carries_the_staircase_of_the_data_under_the_mask():
    fig, ax = rp.subplots()
    y = np.ma.masked_array([1.0, 2.0, 3.0], mask=[0, 1, 0])
    s = ax.step([0, 1, 2, 3], y, masked={"style": "dashed"})
    buffers = artists(fig, "line")[0]["buffers"]
    np.testing.assert_array_equal(from_bytes(buffers["y"]), [1, 1, np.nan, np.nan, 3, 3])
    np.testing.assert_array_equal(from_bytes(buffers["under_y"]), [1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(from_bytes(buffers["under_x"]), [0, 1, 1, 2, 2, 3])
    s.y = [1, 2, 3]
    assert "under_y" not in artists(fig, "line")[0]["buffers"]


def test_packed_masked_xy_keeps_the_data_under_the_mask():
    fig, ax = rp.subplots()
    line = ax.plot([0, 1, 2], [0, 1, 2], masked={"color": "red"})
    step = ax.step([0, 1, 2], [0, 1, 2], masked={"color": "red"})
    points = np.ma.masked_array([[0, 1], [1, 99], [2, 3]], mask=[[0, 0], [0, 1], [0, 0]])
    for artist in (line, step):
        artist.xy = points
    assert 99.0 in from_bytes(artists(fig, "line")[0]["buffers"]["under_y"])
    assert 99.0 in from_bytes(artists(fig, "line")[1]["buffers"]["under_y"])


def test_error_bars_travel_as_buffers_and_read_back():
    fig, ax = rp.subplots()
    line = ax.plot([0, 1, 2], [1, 2, 3], yerr=0.5, xerr=([1, 1, 1], [2, 2, 2]))
    assert np.array_equal(line.yerr, [0.5, 0.5, 0.5])
    lower, upper = line.xerr
    assert list(lower) == [1, 1, 1] and list(upper) == [2, 2, 2]
    assert not line.yerr.flags.writeable
    assert line.errorbars == {"width": 1.0, "cap": 6.0, "color": None}


def test_errorbars_style_is_read_only():
    fig, ax = rp.subplots()
    line = ax.plot([0, 1], [1, 2], yerr=1)
    with pytest.raises(TypeError):
        line.errorbars["cap"] = 0


def test_error_bars_update_and_remove():
    fig, ax = rp.subplots()
    line = ax.plot([0, 1, 2], [1, 2, 3], yerr=[1, 2, 3])
    line.yerr = [3, 2, 1]
    assert list(line.yerr) == [3, 2, 1]
    line.errorbars = {"cap": 4, "color": "red"}
    assert line.errorbars["cap"] == 4 and line.errorbars["color"] == (1.0, 0.0, 0.0, 1.0)
    line.yerr = None
    assert line.yerr is None
    # Resizing the points needs the errors resized in the same call.
    line.yerr = 1
    with pytest.raises(ValueError, match="same `set"):
        line.xy = np.zeros((5, 2))
    line.set(xy=np.zeros((5, 2)), yerr=np.ones(5))
    assert line.yerr.size == 5


@pytest.mark.parametrize(
    "bad, match",
    [
        (np.zeros((2, 3)), "tuple"),
        ((1, 2, 3), "2 elements"),
        ([1, 2], "one error per point"),
        ([-1, 1, 1], "non-negative"),
        ([np.inf, 1, 1], "non-negative"),
    ],
)
def test_bad_error_sizes_are_rejected_with_advice(bad, match):
    with pytest.raises(ValueError, match=match):
        rp.subplots()[1].plot([0, 1, 2], [1, 2, 3], yerr=bad)


def test_error_bars_alone_are_enough_to_draw_and_steps_have_none():
    fig, ax = rp.subplots()
    ax.plot([0, 1], [1, 2], line=None, yerr=1)
    with pytest.raises(ValueError, match="nothing to draw"):
        ax.plot([0, 1], [1, 2], line=None)
    with pytest.raises(TypeError, match="unexpected"):
        ax.step([0, 1], [1, 2]).set(yerr=1)
