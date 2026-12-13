import pytest

import rustyplot as rp
from rustyplot._toolbar import ICONS


def test_default_toolbar_and_properties():
    fig, _ = rp.subplots()
    tb = fig.toolbar
    assert tb.visible and tb.position == "left" and tb.mode is None
    assert tb.buttons == ("home", "pan_zoom", "box_zoom")


def test_visibility_position_and_mode_sync_to_the_frontend():
    fig, _ = rp.subplots()
    fig.toolbar.visible = False
    fig.toolbar.position = "bottom"
    fig.toolbar.mode = "box_zoom"
    assert fig._toolbar["visible"] is False
    assert fig._toolbar["position"] == "bottom"
    assert fig._toolbar_mode == "box_zoom"
    fig.toolbar.mode = None
    assert fig.toolbar.mode is None


def test_a_mode_set_by_the_frontend_reads_back():
    fig, _ = rp.subplots()
    fig.toolbar.add_button("x", "home", lambda: None)
    fig._toolbar_mode = "pan_zoom"
    # A mode written by the frontend never touches the buttons Python owns.
    assert fig.toolbar.mode == "pan_zoom" and "x" in fig.toolbar.buttons


@pytest.mark.parametrize("attr, value", [("position", "middle"), ("mode", "lasso")])
def test_bad_values_are_rejected_with_the_choices(attr, value):
    fig, _ = rp.subplots()
    with pytest.raises(ValueError, match="must be one of"):
        setattr(fig.toolbar, attr, value)


def test_custom_buttons_call_back_and_can_be_removed():
    fig, _ = rp.subplots()
    calls = []
    fig.toolbar.add_button("hello", "<svg viewBox='0 0 1 1'/>", lambda: calls.append(1), title="Hi", index=1)
    assert fig.toolbar.buttons == ("home", "hello", "pan_zoom", "box_zoom")
    ident = fig._toolbar["items"][1]["id"]
    fig._handle_frontend_msg(fig, {"type": "toolbar", "id": ident}, [])
    assert calls == [1]
    fig.toolbar.remove("hello")
    fig._handle_frontend_msg(fig, {"type": "toolbar", "id": ident}, [])
    assert calls == [1]
    fig.toolbar.remove("box_zoom")
    assert fig.toolbar.buttons == ("home", "pan_zoom")
    fig.toolbar.reset()
    assert fig.toolbar.buttons == ("home", "pan_zoom", "box_zoom")


def test_button_mistakes_say_what_to_do():
    fig, _ = rp.subplots()
    with pytest.raises(ValueError, match="built-in"):
        fig.toolbar.add_button("home", "home", lambda: None)
    fig.toolbar.remove("home")
    with pytest.raises(ValueError, match="built-in"):
        fig.toolbar.add_button("home", "home", lambda: None)
    with pytest.raises(ValueError, match="<svg"):
        fig.toolbar.add_button("x", "star", lambda: None)
    with pytest.raises(TypeError, match="callable"):
        fig.toolbar.add_button("x", "home", None)
    with pytest.raises(KeyError, match="no button named"):
        fig.toolbar.remove("nope")


def test_home_sends_a_message_to_the_frontend():
    fig, _ = rp.subplots()
    sent = []
    fig.send = sent.append
    fig.toolbar.home()
    assert sent == [{"type": "home"}]


def test_every_named_icon_exists_in_the_frontend():
    from pathlib import Path

    js = (Path(rp.__file__).parent / "static" / "widget.js").read_text()
    for name in ICONS:
        assert f"    {name}:" in js


def test_a_click_on_a_replaced_button_does_not_reach_the_new_callback():
    fig, _ = rp.subplots()
    calls = []
    fig.toolbar.add_button("b", "home", lambda: calls.append("old"))
    old_id = fig._toolbar["items"][-1]["id"]
    fig.toolbar.remove("b")
    fig.toolbar.add_button("b", "home", lambda: calls.append("new"))
    fig._handle_frontend_msg(fig, {"type": "toolbar", "id": old_id}, [])
    assert calls == []


@pytest.mark.parametrize(
    "svg",
    [
        "<svg><script>alert(1)</script></svg>",
        "<svg onload='x()'><path d='M0 0'/></svg>",
        "<svg><a href='javascript:x()'><path d='M0 0'/></a></svg>",
        "<svg><foreignObject/></svg>",
        "<svg><path d='M0 0'/></svg><img src=x onerror=x()>",
        "<svg><path",
    ],
)
def test_active_or_malformed_svg_icons_are_refused(svg):
    fig, _ = rp.subplots()
    with pytest.raises(ValueError, match="plain, self-contained"):
        fig.toolbar.add_button("x", svg, lambda: None)
    assert fig.toolbar.buttons == ("home", "pan_zoom", "box_zoom")


def test_a_plain_svg_icon_is_accepted():
    fig, _ = rp.subplots()
    fig.toolbar.add_button("x", "<svg viewBox='0 0 24 24'><path d='M0 0h24v24z' fill='currentColor'/></svg>", lambda: None)
    assert "x" in fig.toolbar.buttons
