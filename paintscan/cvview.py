"""
cvview.py -- distortion-free, resizable OpenCV HighGUI windows.

Generic: no paintscan imports, so it can be lifted into another project.

The problem it solves
---------------------
A ``cv2.WINDOW_NORMAL`` window stretches whatever image it is given to fill
its client area, so dragging a border (or a window larger than the screen,
which Windows clamps) distorts the picture.  ``cv2.WINDOW_AUTOSIZE`` cannot
be resized at all and runs off a small screen.

How
---
Callers keep drawing their *logical* frame at whatever fixed size they like.
``View.show(frame)`` renders it onto a canvas exactly the size of the
window's client area, so HighGUI never stretches anything:

  * FIT mode    -- the frame is scaled uniformly (up or down) to fit, and
                   centred with a dark letterbox.  Never distorted.
  * SCROLL mode -- the frame is shown 1:1; mouse wheel scrolls vertically,
                   Shift+wheel horizontally, and the drawn scroll bars can be
                   dragged.

The mouse callback the caller registers receives *logical frame*
coordinates, so existing hit-testing code needs no change.

``Z`` (via ``View.handle_key``) or a click on the small badge in the
top-right corner toggles the mode.  The mode is shared by every View in the
process; ``set_mode_store`` lets the application persist it.

Main window and dialogs
-----------------------
A View created with ``role=MAIN`` sets the geometry the others follow; its
scale, client size and position are remembered for the rest of the process,
so a main window that is closed and opened again comes back as it was.

A ``role=DIALOG`` View opens at the main window's scale and position.  It
remembers its own geometry too: reopened while the main window's geometry is
unchanged since the dialog was last opened, it comes back where the user
left it; once the main window has been resized or moved, it follows the
main window again.  Nothing a dialog does changes the main window.

Geometry is kept in memory only, for the life of the process.  A View with
no role just fits itself to the screen.

Help
----
``show(frame, regions)`` may pass the controls drawn in the frame as
``(x0, y0, x1, y1, key, label)`` rectangles in logical coordinates.  Hovering
one shows a tooltip; right-clicking one opens a help popup (closed by any
click or Esc).  Text comes from the provider given to ``set_help_provider``,
looked up by the View's ``help_section`` and the region's key; with no text
the tooltip shows the control's label at a readable size.  Tooltips are drawn
at a fixed screen size, so they stay legible when FIT shrinks the frame.
"""
from __future__ import annotations

import sys
import textwrap
import time
from typing import Callable, Optional

import cv2
import numpy as np

MAIN   = "main"
DIALOG = "dialog"

FIT    = "fit"
SCROLL = "scroll"
MODES  = (FIT, SCROLL)

TOGGLE_KEYS = (ord("z"), ord("Z"))

_BG          = (20, 20, 20)
_BAR         = 12               # scroll bar thickness, canvas px
_BAR_TRACK   = (45, 45, 45)
_BAR_THUMB   = (120, 120, 120)
_BAR_MIN     = 24               # minimum thumb length
_WHEEL_STEP  = 60               # logical px per wheel notch
_BADGE_W     = 78
_BADGE_H     = 18

TIP_DELAY_S  = 0.5              # hover time before a tooltip appears
TIP_FONT     = 0.50             # tooltip / popup font scale (screen px, never scaled)
TIP_WRAP     = 52               # popup body wrap width, characters
_TIP_BG      = (40, 52, 60)
_TIP_EDGE    = (150, 190, 210)
_TIP_TEXT    = (235, 235, 235)
_TIP_TITLE   = (120, 220, 255)

_DOWN_EVENTS = (
    cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN,
    cv2.EVENT_LBUTTONDBLCLK, cv2.EVENT_RBUTTONDBLCLK, cv2.EVENT_MBUTTONDBLCLK,
)

# ---------------------------------------------------------------------------
# Shared mode (one setting for the whole application)
# ---------------------------------------------------------------------------

_mode: str = FIT
_on_mode_change: Optional[Callable[[str], None]] = None


def set_mode_store(initial: Optional[str],
                   on_change: Optional[Callable[[str], None]] = None) -> None:
    """Set the starting mode and a callback run whenever the user toggles it."""
    global _mode, _on_mode_change
    if initial in MODES:
        _mode = initial
    _on_mode_change = on_change


# Geometry of the main window: {"scale", "client": [w, h], "pos": [x, y], "frame": [w, h]}
_main: dict = {}
# Per dialog (by window name): {"geom": like _main, "stamp": main geometry when it opened}
_dialogs: dict = {}


def _main_stamp() -> tuple:
    return (tuple(_main.get("client", ())), tuple(_main.get("pos", ())))


_help_provider: Optional[Callable[[Optional[str], str], Optional[dict]]] = None


def set_help_provider(fn: Optional[Callable[[Optional[str], str], Optional[dict]]]) -> None:
    """fn(section, key) -> {"tip": short text, "help": long text} or None."""
    global _help_provider
    _help_provider = fn


def _lookup(section: Optional[str], key: str) -> dict:
    if _help_provider is None:
        return {}
    try:
        return _help_provider(section, key) or {}
    except Exception:
        return {}


def get_mode() -> str:
    return _mode


def toggle_mode() -> str:
    global _mode
    _mode = SCROLL if _mode == FIT else FIT
    if _on_mode_change is not None:
        try:
            _on_mode_change(_mode)
        except Exception as exc:                       # never break the UI
            print(f"[WARN] cvview: saving view mode failed: {exc!r}")
    return _mode


# ---------------------------------------------------------------------------
# Screen geometry
# ---------------------------------------------------------------------------

def work_area() -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the primary desktop minus the taskbar."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                return rect.left, rect.top, rect.right, rect.bottom
        except Exception:
            pass
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return 0, 0, w, h - 48
    except Exception:
        return 0, 0, 1920, 1032


def window_chrome() -> tuple[int, int]:
    """(extra width, extra height) Windows adds around a window's client area."""
    if sys.platform == "win32":
        try:
            u32 = __import__("ctypes").windll.user32
            frame_x = u32.GetSystemMetrics(32) + u32.GetSystemMetrics(92)  # SIZEFRAME + PADDEDBORDER
            frame_y = u32.GetSystemMetrics(33) + u32.GetSystemMetrics(92)
            caption = u32.GetSystemMetrics(4)
            if frame_x > 0 and caption > 0:
                return 2 * frame_x, caption + 2 * frame_y
        except Exception:
            pass
    return 16, 39


def max_client_size() -> tuple[int, int]:
    """Largest client area a window can have and still fit inside the work area."""
    l, t, r, b = work_area()
    cw, ch     = window_chrome()
    return max(200, r - l - cw), max(150, b - t - ch)


# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------

class View:
    """A resizable window that shows a fixed-size logical frame without distortion."""

    def __init__(self, name: str,
                 on_mouse: Optional[Callable] = None, param=None,
                 help_section: Optional[str] = None,
                 role: Optional[str] = None) -> None:
        self.name     = name
        self.role     = role
        self.on_mouse = on_mouse
        self.param    = param
        self.help_section = help_section
        self._regions = []              # help rectangles, logical coords
        self._cursor  = None            # last mouse position, canvas coords
        self._hover   = None            # region under the cursor
        self._hover_t = 0.0             # when the cursor settled on it
        self._popup   = None            # (title, lines, canvas x, canvas y)
        self._sized   = False
        self._client  = (0, 0)          # last client size used
        self._frame   = (0, 0)          # last logical frame size (w, h)
        self._xf      = (1.0, 0, 0)     # scale, offset x, offset y (canvas = s*(logical - scroll) + offset)
        self._scroll  = [0, 0]          # logical px scrolled (x, y)
        self._view_sz = (0, 0)          # logical px visible in scroll mode (w, h)
        self._bars    = (False, False)  # (horizontal bar shown, vertical bar shown)
        self._drag    = None            # ("h"|"v", grab offset) while dragging a thumb
        self._badge   = (0, 0, 0, 0)
        self._geom    = None            # geometry this window opens from, and keeps up to date
        if role == MAIN:
            self._geom = _main
        elif role == DIALOG:
            prior = _dialogs.get(name)
            stamp = _main_stamp()
            keep  = prior is not None and prior["stamp"] == stamp
            self._from_own = keep and bool(prior["geom"])
            _dialogs[name] = {"geom": dict(prior["geom"]) if keep else {}, "stamp": stamp}
            self._geom = _dialogs[name]["geom"]
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(name, self._mouse)

    # ---- sizing ----------------------------------------------------------

    def _initial_size(self, fw: int, fh: int) -> tuple[int, int]:
        mw, mh = max_client_size()
        if self.role == MAIN or (self.role == DIALOG and getattr(self, "_from_own", False)):
            g = self._geom                 # its own last geometry
        elif self.role == DIALOG:
            g = _main                      # follow the main window
        else:
            g = {}
        if g.get("frame") == [fw, fh] and "client" in g:
            # Same window content as last time: restore the exact client size
            cw, ch = min(g["client"][0], mw), min(g["client"][1], mh)
        elif get_mode() == FIT:
            s = min(g.get("scale", 1.0), mw / fw, mh / fh)
            cw, ch = max(1, int(fw * s)), max(1, int(fh * s))
        else:
            lw, lh = g.get("client", (fw, fh))
            cw, ch = max(1, min(fw, lw, mw)), max(1, min(fh, lh, mh))
        cv2.resizeWindow(self.name, cw, ch)
        if "pos" in g:
            self._place(cw, ch, *g["pos"])
            return cw, ch
        l, t, _r, _b = work_area()
        try:
            x, y, _w, _h = cv2.getWindowImageRect(self.name)
        except Exception:
            x = y = -1
        chrome_w, chrome_h = window_chrome()
        # Move only if the default position would push the window off the work area
        if x < l or y < t or x + cw + chrome_w > _r or y + ch + chrome_h > _b:
            cv2.moveWindow(self.name, l, t)
        return cw, ch

    def _place(self, cw: int, ch: int, px: int, py: int) -> None:
        """Put the client area's top-left at (px, py), kept inside the work area."""
        l, t, r, b = work_area()
        chrome_w, chrome_h = window_chrome()
        bx = chrome_w // 2                 # left frame
        by = chrome_h - bx                 # caption + top frame
        ox = max(l, min(px - bx, r - (cw + chrome_w)))
        oy = max(t, min(py - by, b - (ch + chrome_h)))
        cv2.moveWindow(self.name, ox, oy)

    def _remember(self) -> None:
        g = self._geom
        if get_mode() == FIT:
            g["scale"] = round(self._xf[0], 4)
        g["client"] = list(self._client)
        g["frame"]  = list(self._frame)
        try:
            x, y, w, h = cv2.getWindowImageRect(self.name)
            if w > 0 and h > 0 and x > -10000 and y > -10000:   # not minimised
                g["pos"] = [x, y]
        except Exception:
            pass

    def close(self) -> None:
        """Destroy the window.  Its geometry stays remembered for this run."""
        try:
            cv2.destroyWindow(self.name)
        except Exception:
            pass

    def _client_size(self) -> tuple[int, int]:
        try:
            _x, _y, w, h = cv2.getWindowImageRect(self.name)
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
        return self._client

    # ---- rendering -------------------------------------------------------

    def show(self, frame: np.ndarray, regions: Optional[list] = None) -> None:
        self._regions = regions or []
        fh, fw = frame.shape[:2]
        if not self._sized:
            self._client = self._initial_size(fw, fh)
            self._sized  = True
        else:
            self._client = self._client_size()
        self._frame = (fw, fh)
        cw, ch = self._client

        canvas = np.empty((ch, cw, 3), dtype=np.uint8)
        canvas[:] = _BG
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        if get_mode() == FIT:
            self._render_fit(frame, canvas)
        else:
            self._render_scroll(frame, canvas)
        self._draw_badge(canvas)
        self._draw_help(canvas)
        cv2.imshow(self.name, canvas)
        if self._geom is not None:
            self._remember()

    def _render_fit(self, frame, canvas) -> None:
        fw, fh = self._frame
        cw, ch = self._client
        s  = min(cw / fw, ch / fh)
        nw = max(1, min(cw, int(round(fw * s))))
        nh = max(1, min(ch, int(round(fh * s))))
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        if (nw, nh) == (fw, fh):
            img = frame
        else:
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(frame, (nw, nh), interpolation=interp)
        canvas[oy:oy + nh, ox:ox + nw] = img
        self._xf      = (nw / fw, ox, oy)
        self._scroll  = [0, 0]
        self._bars    = (False, False)
        self._view_sz = (fw, fh)

    def _render_scroll(self, frame, canvas) -> None:
        fw, fh = self._frame
        cw, ch = self._client
        need_v = fh > ch
        need_h = fw > cw - (_BAR if need_v else 0)
        need_v = fh > ch - (_BAR if need_h else 0)
        vw = cw - (_BAR if need_v else 0)
        vh = ch - (_BAR if need_h else 0)
        self._scroll[0] = max(0, min(self._scroll[0], fw - vw)) if fw > vw else 0
        self._scroll[1] = max(0, min(self._scroll[1], fh - vh)) if fh > vh else 0
        sx, sy = self._scroll
        w, h   = min(fw, vw), min(fh, vh)
        ox = (vw - w) // 2 if fw < vw else 0
        oy = (vh - h) // 2 if fh < vh else 0
        canvas[oy:oy + h, ox:ox + w] = frame[sy:sy + h, sx:sx + w]
        self._xf      = (1.0, ox, oy)
        self._bars    = (need_h, need_v)
        self._view_sz = (vw, vh)
        if need_h:
            canvas[ch - _BAR:ch, 0:vw] = _BAR_TRACK
            a, b = self._thumb(fw, vw, sx)
            canvas[ch - _BAR + 2:ch - 2, a:b] = _BAR_THUMB
        if need_v:
            canvas[0:vh, cw - _BAR:cw] = _BAR_TRACK
            a, b = self._thumb(fh, vh, sy)
            canvas[a:b, cw - _BAR + 2:cw - 2] = _BAR_THUMB

    @staticmethod
    def _thumb(total: int, visible: int, pos: int) -> tuple[int, int]:
        length = max(_BAR_MIN, int(visible * visible / total))
        travel = max(1, visible - length)
        start  = int(travel * pos / max(1, total - visible))
        return start, start + length

    def _draw_badge(self, canvas) -> None:
        cw = canvas.shape[1]
        x0, y0 = cw - _BADGE_W - (_BAR if self._bars[1] else 0) - 4, 4
        x1, y1 = x0 + _BADGE_W, y0 + _BADGE_H
        if x0 < 0:
            self._badge = (0, 0, 0, 0)
            return
        roi = canvas[y0:y1, x0:x1]
        roi[:] = (roi * 0.35).astype(np.uint8)
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (110, 110, 110), 1)
        txt = "Z: FIT" if get_mode() == FIT else "Z: SCROLL"
        cv2.putText(canvas, txt, (x0 + 6, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (220, 220, 220), 1, cv2.LINE_AA)
        self._badge = (x0, y0, x1, y1)

    # ---- help --------------------------------------------------------------

    def _region_at(self, cx: int, cy: int):
        lx, ly = self.to_logical(cx, cy)
        for r in reversed(self._regions):        # last drawn wins
            if r[0] <= lx < r[2] and r[1] <= ly < r[3]:
                return r
        return None

    def _cursor_inside(self) -> bool:
        """False once the pointer has left the window (HighGUI sends no leave event)."""
        if sys.platform != "win32":
            return True
        try:
            import ctypes
            from ctypes import wintypes
            pt = wintypes.POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            x, y, w, h = cv2.getWindowImageRect(self.name)
            return x <= pt.x < x + w and y <= pt.y < y + h
        except Exception:
            return True

    def _draw_help(self, canvas) -> None:
        if self._popup is not None:
            title, lines, px, py = self._popup
            _draw_box(canvas, [title] + lines, px, py, title=True)
            return
        if self._cursor is None or not self._regions:
            self._hover = None
            return
        r = self._region_at(*self._cursor)
        if r is not self._hover and (r is None or self._hover is None
                                     or r[4:] != self._hover[4:]):
            self._hover, self._hover_t = r, time.monotonic()
            return
        self._hover = r
        if r is None or time.monotonic() - self._hover_t < TIP_DELAY_S:
            return
        if not self._cursor_inside():
            self._cursor = None
            return
        text = _lookup(self.help_section, r[4]).get("tip") or r[5]
        _draw_box(canvas, [text], self._cursor[0] + 14, self._cursor[1] + 18)

    def _open_popup(self, r, cx: int, cy: int) -> None:
        h     = _lookup(self.help_section, r[4])
        body  = h.get("help") or h.get("tip") or "No help written for this control yet."
        lines = []
        for para in body.split("\n"):
            lines += textwrap.wrap(para, TIP_WRAP) or [""]
        lines += ["", "(click or Esc to close)"]
        self._popup = (r[5], lines, cx + 10, cy + 10)

    # ---- input -----------------------------------------------------------

    def handle_key(self, key: int) -> bool:
        """Call with the waitKey result; returns True if the key was consumed."""
        if key in TOGGLE_KEYS:
            toggle_mode()
            return True
        if key == 27 and self._popup is not None:
            self._popup = None
            return True
        return False

    def to_logical(self, x: int, y: int) -> tuple[int, int]:
        s, ox, oy = self._xf
        return (int((x - ox) / s) + self._scroll[0],
                int((y - oy) / s) + self._scroll[1])

    def _mouse(self, event, x, y, flags, _param) -> None:
        cw, ch = self._client
        bx0, by0, bx1, by1 = self._badge

        if event == cv2.EVENT_MOUSEMOVE:
            self._cursor = (x, y)
            if flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
                self._hover_t = time.monotonic()   # no tooltips while dragging
        if self._popup is not None and event in _DOWN_EVENTS:
            self._popup = None                     # any click just closes help
            return
        if event in _DOWN_EVENTS:
            self._hover_t = time.monotonic() + 3600   # hide tip until the cursor moves on
        if event == cv2.EVENT_RBUTTONDOWN and self._regions:
            r = self._region_at(x, y)
            if r is not None:
                self._open_popup(r, x, y)
                return

        if event == cv2.EVENT_LBUTTONDOWN and bx0 <= x < bx1 and by0 <= y < by1:
            toggle_mode()
            return

        if get_mode() == SCROLL:
            if self._scroll_mouse(event, x, y, flags):
                return
        elif event in (cv2.EVENT_MOUSEWHEEL, cv2.EVENT_MOUSEHWHEEL):
            return

        if self.on_mouse is None:
            return
        fw, fh = self._frame
        lx, ly = self.to_logical(x, y)
        inside = 0 <= lx < fw and 0 <= ly < fh
        if event in _DOWN_EVENTS and not inside:
            return                       # click on letterbox / scroll bar area
        lx = max(0, min(lx, fw - 1))
        ly = max(0, min(ly, fh - 1))
        self.on_mouse(event, lx, ly, flags, self.param)

    def _scroll_mouse(self, event, x, y, flags) -> bool:
        """Scroll-mode wheel and scroll-bar handling.  True = event consumed."""
        fw, fh = self._frame
        vw, vh = self._view_sz
        cw, ch = self._client
        need_h, need_v = self._bars

        if event in (cv2.EVENT_MOUSEWHEEL, cv2.EVENT_MOUSEHWHEEL):
            # Wheel delta is the signed high 16 bits of flags (the Python
            # bindings do not expose cv2.getMouseWheelDelta)
            delta = (flags >> 16) & 0xFFFF
            if delta >= 0x8000:
                delta -= 0x10000
            notches = delta / 120.0
            horiz   = (event == cv2.EVENT_MOUSEHWHEEL) or bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
            if horiz and event == cv2.EVENT_MOUSEHWHEEL:
                self._scroll[0] += int(notches * _WHEEL_STEP)
            elif horiz:
                self._scroll[0] -= int(notches * _WHEEL_STEP)
            else:
                self._scroll[1] -= int(notches * _WHEEL_STEP)
            return True

        if event == cv2.EVENT_LBUTTONDOWN:
            if need_v and x >= cw - _BAR and y < vh:
                a, b = self._thumb(fh, vh, self._scroll[1])
                self._drag = ("v", y - a if a <= y < b else (b - a) // 2)
                self._drag_to(x, y)
                return True
            if need_h and y >= ch - _BAR and x < vw:
                a, b = self._thumb(fw, vw, self._scroll[0])
                self._drag = ("h", x - a if a <= x < b else (b - a) // 2)
                self._drag_to(x, y)
                return True
        elif self._drag is not None:
            if event == cv2.EVENT_MOUSEMOVE:
                self._drag_to(x, y)
                return True
            if event == cv2.EVENT_LBUTTONUP:
                self._drag = None
                return True
        return False

    def _drag_to(self, x: int, y: int) -> None:
        axis, grab = self._drag
        fw, fh = self._frame
        vw, vh = self._view_sz
        if axis == "v":
            a, b   = self._thumb(fh, vh, 0)
            travel = max(1, vh - (b - a))
            self._scroll[1] = int((y - grab) / travel * (fh - vh))
        else:
            a, b   = self._thumb(fw, vw, 0)
            travel = max(1, vw - (b - a))
            self._scroll[0] = int((x - grab) / travel * (fw - vw))


def _draw_box(canvas, lines: list, x: int, y: int, title: bool = False) -> None:
    """Draw a text box with its top-left near (x, y), kept inside the canvas."""
    font  = cv2.FONT_HERSHEY_SIMPLEX
    pad   = 6
    sizes = [cv2.getTextSize(t or " ", font, TIP_FONT, 1)[0] for t in lines]
    lh    = max(s[1] for s in sizes) + 8
    bw    = max(s[0] for s in sizes) + 2 * pad
    bh    = lh * len(lines) + pad
    ch, cw = canvas.shape[:2]
    if x + bw > cw:
        x = max(0, x - bw - 24)
    if y + bh > ch:
        y = max(0, ch - bh)
    x1, y1 = min(cw, x + bw), min(ch, y + bh)
    canvas[y:y1, x:x1] = _TIP_BG
    cv2.rectangle(canvas, (x, y), (x1 - 1, y1 - 1), _TIP_EDGE, 1)
    for i, t in enumerate(lines):
        col = _TIP_TITLE if (title and i == 0) else _TIP_TEXT
        cv2.putText(canvas, t, (x + pad, y + pad + lh * i + lh - 10),
                    font, TIP_FONT, col, 1, cv2.LINE_AA)
