from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils import compute_lab_edges
import points
import cvview
import layout

_lay = layout.get     # every screen dimension comes from layout.py / config.json

cvview.TIP_DELAY_S = _lay("view", "tip_delay_ms") / 1000.0
cvview.TIP_FONT    = _lay("view", "tip_font")
cvview.TIP_WRAP    = _lay("view", "tip_wrap")


def _save_view_mode(mode: str) -> None:
    cfg = points.load_config()
    cfg["view_mode"] = mode
    points.save_config(cfg)


# FIT / SCROLL is one setting for every window, remembered in config.json.
# The Lab editor is the main window (role MAIN): dialogs open at its scale and
# position, or where they were last left if it has not changed since.  Window
# geometry is kept for the run only, never in config.json.
cvview.set_mode_store(points.load_config().get("view_mode"), _save_view_mode)


# ===========================================================================
# Control help  (hover tooltips, right-click help popups)
# ===========================================================================
# Text lives in help.json beside this module: {section: {key: {"tip", "help"}}}
# with a "common" section as fallback.  Drawing a control records its
# rectangle against the panel array it was drawn on; _compose() offsets those
# rectangles into frame coordinates for cvview.View.show().

HELP_PATH = Path(__file__).resolve().parent / "help.json"
_HELP_TEXT: dict = {}


def _load_help() -> None:
    global _HELP_TEXT
    try:
        with open(HELP_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _HELP_TEXT = data if isinstance(data, dict) else {}
    except FileNotFoundError:
        _HELP_TEXT = {}
    except Exception as exc:
        print(f"[WARN] Could not read {HELP_PATH}: {exc!r}")
        _HELP_TEXT = {}


def _help_text(section, key: str):
    sec = _HELP_TEXT.get(section or "", {})
    return sec.get(key) or _HELP_TEXT.get("common", {}).get(key)


_load_help()
cvview.set_help_provider(_help_text)

_HELP_PANELS: dict = {}   # id(panel) -> (panel, [(x0, y0, x1, y1, key, label), ...])
_HELP_LIVE:   dict = {}   # window -> ids of the panels in its latest frame


def _help_key(label: str) -> str:
    """Stable help key for a control label: drops mode marks, values and notes."""
    k = label.replace("\u24db", "").replace("\u24dc", "")
    return k.split(":")[0].split(" (")[0].strip()


def _help_add(panel: np.ndarray, key: str, x0: int, y0: int, x1: int, y1: int,
              label: Optional[str] = None) -> None:
    ent = _HELP_PANELS.get(id(panel))
    if ent is None or ent[0] is not panel:
        ent = (panel, [])
        _HELP_PANELS[id(panel)] = ent
    ent[1].append((x0, y0, x1, y1, key, label if label is not None else key))


def _compose(window: str, rows: list) -> tuple[np.ndarray, list]:
    """Stack rows of panels into one frame (each row padded to its tallest
    panel) and return it with the help rectangles in frame coordinates."""
    built, regions, used, y = [], [], set(), 0
    for row in rows:
        h, x, parts = max(p.shape[0] for p in row), 0, []
        for p in row:
            ent = _HELP_PANELS.get(id(p))
            if ent is not None and ent[0] is p:
                used.add(id(p))
                regions += [(a + x, b + y, c + x, d + y, k, l) for a, b, c, d, k, l in ent[1]]
            parts.append(_pad_to_height(p, h))
            x += p.shape[1]
        built.append(np.hstack(parts) if len(parts) > 1 else parts[0])
        y += h
    width = max(r.shape[1] for r in built)
    built = [r if r.shape[1] == width else
             np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 28, dtype=np.uint8)])
             for r in built]
    frame = np.vstack(built) if len(built) > 1 else built[0]
    # Forget panels no open window still shows (the registry holds them alive)
    _HELP_LIVE[window] = used
    live = set().union(*_HELP_LIVE.values())
    for k in [k for k in _HELP_PANELS if k not in live]:
        del _HELP_PANELS[k]
    return frame, regions


# ===========================================================================
# Corner editor  (unchanged)
# ===========================================================================

WINDOW_NAME = "paintscan - adjust corners"


@dataclass
class EditorState:
    image: np.ndarray
    corners: np.ndarray
    original_corners: np.ndarray
    drag_index: Optional[int] = None
    accepted: bool = False
    cancelled: bool = False


def clamp_point(x: int, y: int, w: int, h: int) -> tuple[int, int]:
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    return x, y


def hit_test_corner(corners: np.ndarray, x: int, y: int, radius: int = 14) -> Optional[int]:
    for i, (cx, cy) in enumerate(corners):
        if (cx - x) ** 2 + (cy - y) ** 2 <= radius ** 2:
            return i
    return None


def draw_editor_frame(
    image: np.ndarray,
    corners: np.ndarray,
    message: str = "A=accept  R=reset  Q/Esc=quit",
) -> np.ndarray:
    frame = image.copy()
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    corner_colors = [(0, 0, 255), (0, 128, 255), (255, 0, 255), (255, 255, 0)]
    for i, (x, y) in enumerate(corners.astype(np.int32)):
        cv2.circle(frame, (x, y), 8, corner_colors[i % len(corner_colors)], -1)
        cv2.circle(frame, (x, y), 12, (255, 255, 255), 1)
        cv2.putText(frame, str(i), (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (8, 8), (540, 40), (0, 0, 0), -1)
    cv2.putText(frame, message, (14, 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def _mouse_callback(event: int, x: int, y: int, flags: int, param) -> None:
    state: EditorState = param
    h, w = state.image.shape[:2]
    if event == cv2.EVENT_LBUTTONDOWN:
        idx = hit_test_corner(state.corners, x, y, radius=16)
        if idx is not None:
            state.drag_index = idx
    elif event == cv2.EVENT_MOUSEMOVE:
        if state.drag_index is not None:
            x, y = clamp_point(x, y, w, h)
            state.corners[state.drag_index] = [x, y]
    elif event == cv2.EVENT_LBUTTONUP:
        if state.drag_index is not None:
            x, y = clamp_point(x, y, w, h)
            state.corners[state.drag_index] = [x, y]
            state.drag_index = None


def edit_quad(image: np.ndarray, initial_corners: np.ndarray) -> np.ndarray | None:
    state = EditorState(
        image=image.copy(),
        corners=initial_corners.astype(np.float32).copy(),
        original_corners=initial_corners.astype(np.float32).copy(),
    )
    view = cvview.View(WINDOW_NAME, _mouse_callback, state)
    try:
        while True:
            frame = draw_editor_frame(state.image, state.corners)
            view.show(frame)
            key = cv2.waitKey(20) & 0xFF
            if view.handle_key(key):
                continue
            if key in (ord("a"), ord("A")):
                state.accepted = True
                break
            elif key in (ord("r"), ord("R")):
                state.corners = state.original_corners.copy()
                state.drag_index = None
            elif key in (ord("q"), ord("Q"), 27):
                state.cancelled = True
                break
        cv2.destroyWindow(WINDOW_NAME)
    except Exception:
        cv2.destroyWindow(WINDOW_NAME)
        raise
    if state.accepted:
        return state.corners.astype(np.float32)
    return None


# ===========================================================================
# Edge-map interactive editor
# ===========================================================================

_EDGEMAP_WINDOW = "paintscan - edge map  (T=take  R=reset  Esc=done/exit-local)"

# --- Layout constants -------------------------------------------------------
_CTRL_W  = _lay("edgemap", "ctrl_w")   # Lab control column
_CTRL2_W = _lay("edgemap", "info_w")   # info / Take-detail column
_BORDER  = _lay("edgemap", "border")

_CTRL_TOP  = _lay("edgemap", "ctrl_top")
_BAND_H    = _lay("edgemap", "band_h")
_TRACK_X0  = _lay("edgemap", "track_x0")
_TRACK_X1  = _lay("edgemap", "track_x1")
_HANDLE_R  = _lay("edgemap", "handle_r")

_BTN_W, _BTN_H = _lay("edgemap", "btn_w"), _lay("edgemap", "btn_h")
_BTN_CY        = _CTRL_TOP + 6 * _BAND_H + 35   # 583
_BTN_RESET_CX  = _lay("edgemap", "btn_reset_cx")
_BTN_TAKE_CX   = _lay("edgemap", "btn_take_cx")
_BTN_DONE_CX   = _lay("edgemap", "btn_done_cx")

_TAKE_COUNT_Y  = _BTN_CY + _BTN_H // 2 + 18     # 618

_OC_BTN_W   = _lay("edgemap", "oc_btn_w")
_OC_BTN_H   = _lay("edgemap", "oc_btn_h")
_OC_BTN_CY  = _lay("edgemap", "oc_btn_cy")
_BTN_OVL_CX = _lay("edgemap", "btn_ovl_cx")
_BTN_CLR_CX = _lay("edgemap", "btn_clr_cx")

# Amber accent for local mode (BGR)
_AMBER: tuple = (0, 165, 255)

# Green accent for merge mode (BGR)
_MERGE_GREEN: tuple = (0, 180, 60)

# SEAL row (local mode only) — gap-close control sits below OVL/CLR
_SEAL_ROW_Y    = _lay("edgemap", "seal_row_y")
_SEAL_MINUS_CX = _lay("edgemap", "seal_minus_cx")
_SEAL_PLUS_CX  = _lay("edgemap", "seal_plus_cx")
_SEAL_PBTN_W   = _lay("edgemap", "seal_btn_w")
_SEAL_PBTN_H   = _lay("edgemap", "seal_btn_h")
_SEAL_MIN      = 0
_SEAL_MAX      = 20
_SEAL_DEFAULT  = 4    # bridges gaps up to ~8 px wide; raise for loose edge maps

# Merge button row — sits below the SEAL row
_MERGE_BTN_CY  = _lay("edgemap", "merge_btn_cy")
_MERGE_BTN_W   = _lay("edgemap", "merge_btn_w")        # MERGE
_EXIT_MERGE_W  = _lay("edgemap", "exit_merge_btn_w")   # EXIT MERGE
_PATCH_BTN_W   = _lay("edgemap", "patch_btn_w")        # CLR THIS PATCH
_CLR_PTCH_W    = _lay("edgemap", "clr_ptch_btn_w")     # CLR PTCH
_MERGE_ADJ_PX  = 15   # dilation px for adjacency check — generous to handle thick Canny edges

# Print Preview button — sits below the merge row, global mode only
_BTN_PRINT_W   = _lay("edgemap", "print_btn_w")
_BTN_PRINT_H   = _lay("edgemap", "print_btn_h")
_BTN_PRINT_CY  = _lay("edgemap", "print_btn_cy")
_BTN_PRINT_CX  = _CTRL_W // 2   # 150

_BTN_PIN_W     = _lay("edgemap", "pin_btn_w")
_BTN_PIN_H     = _lay("edgemap", "pin_btn_h")
_BTN_PIN_CY    = _lay("edgemap", "pin_btn_cy")
_BTN_PIN_CX    = _CTRL_W // 2   # 150

# Info-column buttons (global mode) — relocated OVL / CLR / PRINT PREVIEW / PIN
_INFO_CX_LOCAL = _CTRL2_W // 2            # 120 — draw coord inside the info panel
_INFO_CX_HIT   = _CTRL_W + _CTRL2_W // 2  # 420 — global coord for hit-testing
_INFO_BTN_W    = _lay("edgemap", "info_btn_w")   # OVL / CLR width
_INFO_BTN_W2   = _lay("edgemap", "info_btn_w2")   # PRINT PREVIEW / PIN LABELS width
_INFO_OVL_CY   = _lay("edgemap", "info_ovl_cy")
_INFO_CLR_CY   = _lay("edgemap", "info_clr_cy")
_INFO_PP_CY    = _lay("edgemap", "info_pp_cy")
_INFO_PIN_CY   = _lay("edgemap", "info_pin_cy")

# --- Take subtraction (DIFF) --------------------------------------------
_INFO_DIFF_CY             = _lay("edgemap", "info_diff_cy")
_INFO_DIFF_TOL_CY         = _lay("edgemap", "info_tol_cy")
_INFO_DIFF_TOL_BTN_W      = _lay("edgemap", "info_tol_btn_w")
_INFO_DIFF_TOL_DX         = _lay("edgemap", "info_tol_dx")
_INFO_DIFF_TOL_BTN_H      = _lay("edgemap", "info_tol_btn_h")
_INFO_DIFF_MINUS_CX_LOCAL = _INFO_CX_LOCAL - _INFO_DIFF_TOL_DX
_INFO_DIFF_PLUS_CX_LOCAL  = _INFO_CX_LOCAL + _INFO_DIFF_TOL_DX
_INFO_DIFF_MINUS_CX_HIT   = _INFO_CX_HIT - _INFO_DIFF_TOL_DX
_INFO_DIFF_PLUS_CX_HIT    = _INFO_CX_HIT + _INFO_DIFF_TOL_DX
_DIFF_TOL_MIN, _DIFF_TOL_MAX, _DIFF_TOL_DEFAULT = 0, 10, 3

# --- Shape export --------------------------------------------------------
_INFO_EXPORT_CY = _lay("edgemap", "info_export_cy")

_TOTAL_H = _lay("edgemap", "total_h")   # was 858; lowest Lab element is now the MERGE row (~767)

_PIN_WINDOW          = "paintscan - pin labels  (Esc=done)"
_PIN_CTRL_W          = _lay("pins", "ctrl_w")
_PIN_CTRL_H          = _lay("pins", "ctrl_h")
_PIN_FONT_STEPS      = [0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5]
_PIN_FONT_DEFAULT_IDX = 2    # 0.6
_PIN_BTN_W           = _lay("pins", "btn_w")
_PIN_BTN_H           = _lay("pins", "btn_h")

# Pin control panel row centres (y)
_PIN_Y_ASSIGN   = _lay("pins", "y_assign")
_PIN_Y_POP      = _lay("pins", "y_pop")
_PIN_Y_CLEAR    = _lay("pins", "y_clear")
_PIN_Y_TEXT     = _lay("pins", "y_text")
_PIN_Y_FONT     = _lay("pins", "y_font")
_PIN_Y_RET_LBL  = _lay("pins", "y_ret_lbl")
_PIN_Y_RET_ROW0 = _lay("pins", "y_ret_row0")          # first row of retired-letter buttons
_PIN_RET_BTN_W  = _lay("pins", "ret_btn_w")
_PIN_RET_BTN_H  = _lay("pins", "ret_btn_h")
_PIN_RET_STEP_X = _lay("pins", "ret_step_x")
_PIN_RET_STEP_Y = _lay("pins", "ret_step_y")
_PIN_RET_PER_ROW = _lay("pins", "ret_per_row")
_PIN_RET_ROWS   = _lay("pins", "ret_rows")
_PIN_Y_IMPORT   = _lay("pins", "y_import")
_PIN_Y_SAVE_E   = _lay("pins", "y_save_e")
_PIN_Y_SAVE_C   = _lay("pins", "y_save_c")
_PIN_Y_DONE     = _lay("pins", "y_done")

# Import picker layout
_PIN_PICK_Y0    = _lay("pins", "pick_y0")           # centre of first session row
_PIN_PICK_STEP  = _lay("pins", "pick_step")
_PIN_PICK_ROWS  = _lay("pins", "pick_rows")
_PIN_PICK_W     = _lay("pins", "pick_w")
_PIN_PICK_H     = _lay("pins", "pick_h")

_PIN_Y_BROWSE   = _lay("pins", "y_browse")
_PIN_FONT_DX    = _lay("pins", "font_dx")      # font -/+ distance from centre
_PIN_FONT_BTN_W = _lay("pins", "font_btn_w")
_PIN_FONT_BTN_H = _lay("pins", "font_btn_h")
_PIN_PAGE_Y     = _lay("pins", "page_y")       # session page < > buttons
_PIN_PAGE_DX    = _lay("pins", "page_dx")
_PIN_PAGE_BTN_W = _lay("pins", "page_btn_w")
_PIN_PAGE_BTN_H = _lay("pins", "page_btn_h")
_PIN_Y_CONFIRM  = _lay("pins", "y_confirm")    # CONFIRM REPLACE
_PIN_Y_CANCEL   = _lay("pins", "y_cancel")          # import picker: BROWSE... button
_PIN_HILITE     = (0, 220, 255)   # on-screen selection box (BGR)
_pin_last_browse_dir: Optional[Path] = None   # remembered across pin windows
_KEY_DELETE     = (0x2E0000, 0xFFFF)   # waitKeyEx codes: Windows / GTK
_KEY_BACKSPACE  = 8

# --- Filmstrip: two rows (Takes top, Color versions bottom) -----------------
_FILM_ROW_H   = _lay("filmstrip", "row_h")   # height of each row
_FILM_H       = _lay("filmstrip", "h")   # total strip height (two rows)
_FILM_SLOT_W  =  _lay("filmstrip", "slot_w")
_FILM_THUMB_H =  _lay("filmstrip", "thumb_h")
_FILM_THUMB_W =  _lay("filmstrip", "thumb_w")
_FILM_START_X =   _lay("filmstrip", "start_x")
_FILM_BTN_W   =  _lay("filmstrip", "btn_w")
_FILM_BTN_H   =  _lay("filmstrip", "btn_h")
_FILM_BTN_CY  = _FILM_ROW_H // 2          # Take row button centre
_FILM_CLR_CY  = _FILM_ROW_H + _FILM_ROW_H // 2  # color row button centre
_FILM_LIVE_R  =  _lay("filmstrip", "live_r")
_FILM_SEED_R  = _lay("filmstrip", "seed_r")
_FILM_CLR_R   =  _lay("filmstrip", "clr_r")   # COLORIZE button cx from right in color row
_FILM_CLR_BTN_W = _lay("filmstrip", "clr_btn_w")

# Rose accent for colorize
_ROSE: tuple = (130, 90, 220)

# Colorize editor constants
_CLR_WINDOW   = "paintscan - colorize  (A=apply  S=save  R=reset  Esc=cancel)"
_CLR_SLIDER_DEFS: list[tuple] = [
    ("H target",   0, 179,  90, (180,  90, 255)),
    ("S target",   0, 255, 128, ( 60, 200,  60)),
    ("V scale %",  0, 200, 100, (200, 200,  60)),
]
_CLR_CTRL_TOP   = _lay("colorize", "ctrl_top")
_CLR_BAND_H     = _lay("colorize", "band_h")
_CLR_BTN_CY     = _CLR_CTRL_TOP + 3 * _CLR_BAND_H + 48
_CLR_RESET_CX   = _lay("colorize", "reset_cx")
_CLR_APPLY_CX   = _lay("colorize", "apply_cx")
_CLR_WIDE_BTN_W = _lay("colorize", "wide_btn_w")   # SAVE / CLR ALL
_CLR_SEAL_ROW_Y = _CLR_BTN_CY + 50
_CLR_SAVE_CY    = _CLR_SEAL_ROW_Y + 50
_CLR_CLR_CY     = _CLR_SAVE_CY + 44
_CLR_TOTAL_H    = _CLR_CLR_CY + 60

# --- Edge colour palette ----------------------------------------------------
_EDGE_COLORS: list[tuple[str, tuple, tuple]] = [
    ("BLK",  (  0,   0,   0), (255, 255, 255)),
    ("WHT",  (255, 255, 255), (  0,   0,   0)),
    ("CYAN", (255, 255,   0), ( 48,  48,  48)),
    ("RED",  (  0,   0, 255), ( 48,  48,  48)),
    ("YEL",  (  0, 255, 255), ( 48,  48,  48)),
]

# Per-slider definitions: (label, min, max, default, BGR colour)
_SLIDER_DEFS: list[tuple] = [
    ("L* lo",  0, 255,  50, (180, 180, 180)),
    ("L* hi",  0, 255, 150, (220, 220, 220)),
    ("a* lo",  0, 255,  30, ( 80, 200,  80)),
    ("a* hi",  0, 255,  90, (100, 230, 100)),
    ("b* lo",  0, 255,  30, ( 30, 200, 220)),
    ("b* hi",  0, 255,  90, ( 50, 230, 240)),
]

# Local-mode slider label / handle colour variants (amber family)
_LOCAL_SLIDER_META: list[tuple] = [
    ("L* lo \u24db", ( 80, 160, 255)),
    ("L* hi \u24db", (100, 180, 255)),
    ("a* lo \u24db", ( 60, 200, 220)),
    ("a* hi \u24db", ( 80, 220, 240)),
    ("b* lo \u24db", ( 40, 180, 255)),
    ("b* hi \u24db", ( 60, 200, 255)),
]

# Merge-mode slider label / handle colour variants (green family) — ⓜ = U+24DC
_MERGE_SLIDER_META: list[tuple] = [
    ("L* lo \u24dc", ( 50, 200,  50)),
    ("L* hi \u24dc", ( 70, 220,  70)),
    ("a* lo \u24dc", ( 50, 210, 150)),
    ("a* hi \u24dc", ( 70, 230, 170)),
    ("b* lo \u24dc", ( 50, 200, 210)),
    ("b* hi \u24dc", ( 70, 220, 230)),
]


# ---------------------------------------------------------------------------
# Per-Take record
# ---------------------------------------------------------------------------

@dataclass
class _TakeEntry:
    """Complete snapshot for one Take (or the auto-recorded Take 0).

    Fields
    ------
    index             Sequential Take number; 0 = auto-recorded initial state.
    edges_full        Full-resolution inv_gray for disk writing.  None for Take 0
                      and for takes reconstructed from a prior session (is_new=False)
                      since they were already written in the previous session.
    display_inv_gray  Display-resolution inv_gray used to render the preview panel
                      when this Take is selected in the filmstrip.
    global_thresholds (l_lo, l_hi, a_lo, a_hi, b_lo, b_hi) at Take time.
    local_info        None unless a local region was active when TAKE was pressed.
    seeded_from       Index of the Take whose thresholds seeded the current sliders,
                      or None if the user adjusted from the previous state freely.
    base_image        "master" for now; Phase 3 will add colour-version references.
    thumbnail         Small BGR image shown in the filmstrip strip.
    patches_snapshot  Serialisable copy of state.patches at Take time.
    is_new            True for takes created in this session; False for takes loaded
                      from a prior session (they don't need to be written to disk).
    """
    index:             int
    edges_full:        Optional[np.ndarray]
    display_inv_gray:  np.ndarray
    global_thresholds: tuple
    local_info:        Optional[dict]
    seeded_from:       Optional[int]
    base_image:        str
    thumbnail:         np.ndarray
    patches_snapshot:  list
    is_new:            bool = True
    color_versions:    list = field(default_factory=list)  # child color versions
    diff_of:           Optional[dict] = None   # {"a": idx, "b": idx, "tol": n} for Take-subtraction results


# ---------------------------------------------------------------------------
# Slider
# ---------------------------------------------------------------------------

@dataclass
class _Slider:
    label:   str
    min_val: int
    max_val: int
    value:   int
    color:   tuple

    def handle_x(self) -> int:
        span  = max(1, self.max_val - self.min_val)
        ratio = (self.value - self.min_val) / span
        return int(_TRACK_X0 + ratio * (_TRACK_X1 - _TRACK_X0))

    def value_from_x(self, px: int) -> int:
        span  = _TRACK_X1 - _TRACK_X0
        ratio = (px - _TRACK_X0) / max(1, span)
        ratio = max(0.0, min(1.0, ratio))
        return int(round(self.min_val + ratio * (self.max_val - self.min_val)))


def _track_y(idx: int) -> int:
    return _CTRL_TOP + idx * _BAND_H + 58


def _make_local_sliders(global_sliders: list) -> list:
    """Create local sliders seeded from the current global values."""
    return [
        _Slider(
            label   = _LOCAL_SLIDER_META[i][0],
            min_val = defn[1],
            max_val = defn[2],
            value   = gl.value,
            color   = _LOCAL_SLIDER_META[i][1],
        )
        for i, (defn, gl) in enumerate(zip(_SLIDER_DEFS, global_sliders))
    ]


# ---------------------------------------------------------------------------
# EdgemapState
# ---------------------------------------------------------------------------

@dataclass
class _EdgemapState:
    warped_full:    np.ndarray
    warped_display: np.ndarray
    master_panel:   np.ndarray
    sliders:        list
    initial_values: list
    drag_idx:       Optional[int] = None
    done:           bool = False
    takes:          list = field(default_factory=list)   # list of _TakeEntry
    color_idx:      int  = 0
    overlay_on:     bool = False
    edges_dirty:    bool = True
    edge_panel:     Optional[np.ndarray] = None
    overlay_panel:  Optional[np.ndarray] = None
    # Cached raw inv_gray at display resolution — fed to the flood filler
    inv_gray_cache: Optional[np.ndarray] = None

    # Committed local patches
    patches:          list = field(default_factory=list)

    # Local region
    local_mode:       bool = False
    local_mask:       Optional[np.ndarray] = None
    local_bbox:       Optional[tuple] = None
    local_seed_disp:  Optional[tuple] = None
    local_seal:       int  = _SEAL_DEFAULT
    local_sliders:    list = field(default_factory=list)
    local_init_vals:  list = field(default_factory=list)
    local_drag_idx:   Optional[int] = None
    local_patch_idx:  Optional[int] = None
    local_dirty:      bool = False
    local_edge_panel: Optional[np.ndarray] = None
    local_zoom_panel: Optional[np.ndarray] = None
    local_base_inv:   Optional[np.ndarray] = None   # base edge map for local mode; None = live sliders
    local_base_thresholds: Optional[tuple] = None   # base thresholds when local mode is Take-based

    # Take history / filmstrip
    # preview_take_idx: index of the Take shown in the middle panel.
    #   None means "live" — show the current working edge map.
    # seeded_from: the Take index whose thresholds seeded the current sliders.
    #   Recorded in the next new Take's metadata.
    preview_take_idx: Optional[int] = None
    seeded_from:      Optional[int] = None
    main_panel_h:     int = 0   # pixel height of the main three-panel row (set each frame)
    window_w:         int = 0   # total window pixel width (set each frame)

    # Phase 2 — super-areas and merge mode
    super_areas:        list = field(default_factory=list)   # list of SA dicts
    next_patch_id:      int  = 0    # monotonic; never reused
    next_super_area_id: int  = 0    # monotonic; never reused
    merge_mode:         bool = False
    merge_active_sa_id: Optional[int] = None   # SA whose sliders are shown
    merge_sliders:      list = field(default_factory=list)
    merge_init_vals:    list = field(default_factory=list)
    merge_drag_idx:     Optional[int] = None
    merge_dirty:        bool = False
    merge_edge_panel:   Optional[np.ndarray] = None

    # Phase 3 — colorize / filmstrip
    colorize_take_idx:      Optional[int] = None   # set when user hits COLORIZE
    print_preview_take_idx: Optional[int] = None   # set when user hits PRINT PREVIEW
    preview_color_ver_id:   Optional[int] = None   # which color swatch is selected
    has_take_zero:          bool = False            # Take-0 exists (user has pressed TAKE once)
    base_image:             str  = "master"        # base image label for this session

    # Pin labels
    pins:                   list = field(default_factory=list)   # list of pin dicts
    pin_labels_requested:   bool = False

    # Take subtraction (DIFF)
    diff_armed:      bool = False
    diff_a_idx:      Optional[int] = None
    diff_b_idx:      Optional[int] = None
    diff_tol:        int  = _DIFF_TOL_DEFAULT
    diff_edge_panel: Optional[np.ndarray] = None

    # Shape export
    export_requested: bool = False


# ---------------------------------------------------------------------------
# Control panel drawing
# ---------------------------------------------------------------------------

def _draw_ctrl_panel(
    sliders: list,
    take_count: int = 0,
    color_idx: int = 0,
    overlay_on: bool = False,
    local_mode: bool = False,
    local_sliders: list | None = None,
    local_seal: int = _SEAL_DEFAULT,
    patch_count: int = 0,
    local_patch_idx: int | None = None,
    merge_mode: bool = False,
    merge_sliders: list | None = None,
    merge_active_sa_id: int | None = None,
    super_area_count: int = 0,
    has_take_zero: bool = False,
    print_preview_enabled: bool = False,
    pin_labels_enabled:    bool = True,
) -> np.ndarray:
    panel = np.full((_TOTAL_H, _CTRL_W, 3), 28, dtype=np.uint8)

    # Title bar
    if merge_mode:
        if merge_active_sa_id is not None:
            title_bg   = (0, 120, 0)
            title_text = f"SUPER-AREA {merge_active_sa_id}"
        else:
            title_bg   = (0, 160, 60)
            title_text = "MERGE MODE"
    elif local_mode:
        if local_patch_idx is not None:
            title_bg   = (0, 80, 140)
            title_text = f"EDIT PATCH #{local_patch_idx + 1}"
        else:
            title_bg   = (0, 100, 180)
            title_text = "LOCAL MODE"
    elif not has_take_zero:
        title_bg   = (30, 30, 90)
        title_text = "Tune borders — press TAKE for T0"
    else:
        title_bg   = (45, 45, 45)
        title_text = "Lab Edge Thresholds"
    cv2.rectangle(panel, (0, 0), (_CTRL_W, _CTRL_TOP - 4), title_bg, -1)
    cv2.putText(panel, title_text, (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    if merge_mode and merge_sliders and merge_active_sa_id is not None:
        active = merge_sliders
    elif local_mode and local_sliders:
        active = local_sliders
    else:
        active = sliders

    for i, sl in enumerate(active):
        ty      = _track_y(i)
        label_y = ty - 26
        value_y = ty + 24
        if i % 2 == 0 and i > 0:
            sep_y = _CTRL_TOP + i * _BAND_H - 6
            cv2.line(panel, (10, sep_y), (_CTRL_W - 10, sep_y), (60, 60, 60), 1)
        cv2.putText(panel, sl.label, (_TRACK_X0, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, sl.color, 1, cv2.LINE_AA)
        _help_add(panel, _help_key(sl.label), 10, label_y - 16, _CTRL_W - 10, value_y + 6, sl.label)
        cv2.line(panel, (_TRACK_X0, ty), (_TRACK_X1, ty), (90, 90, 90), 2)
        for tx in (_TRACK_X0, _TRACK_X1):
            cv2.line(panel, (tx, ty - 5), (tx, ty + 5), (70, 70, 70), 1)
        hx = sl.handle_x()
        cv2.circle(panel, (hx, ty), _HANDLE_R, sl.color, -1)
        cv2.circle(panel, (hx, ty), _HANDLE_R + 1, (240, 240, 240), 1)
        val_str    = str(sl.value)
        (tw, _), _ = cv2.getTextSize(val_str, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(panel, val_str, (_TRACK_X1 - tw, value_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA)

    # Main buttons
    rst_col = _AMBER if local_mode else (_MERGE_GREEN if merge_mode else (90, 90, 30))
    _draw_button(panel, "RESET", _BTN_RESET_CX, _BTN_CY, rst_col, _BTN_W, _BTN_H)
    _draw_button(panel, "TAKE",  _BTN_TAKE_CX,  _BTN_CY, (35, 130, 35), _BTN_W, _BTN_H)
    _draw_button(panel, "DONE",  _BTN_DONE_CX,  _BTN_CY, (70,  70, 70), _BTN_W, _BTN_H)

    # Take / patch / super-area counts now live in the info column.

    # Local EXIT LOCAL + CLR now live in the info column; merge keeps its Lab-column CLR.
    if merge_mode:
        clr_label = f"CLR: {_EDGE_COLORS[color_idx][0]}"
        _draw_button(panel, clr_label, _BTN_CLR_CX, _OC_BTN_CY,
                     (55, 55, 90), _OC_BTN_W, _OC_BTN_H)

    # SEAL row: local controls / CLR THIS PATCH / CLR PTCH / hints
    if local_mode:
        if local_patch_idx is not None:
            _draw_button(panel, "CLR THIS PATCH", _CTRL_W // 2, _SEAL_ROW_Y,
                         (40, 40, 120), _PATCH_BTN_W, _SEAL_PBTN_H)
        else:
            _draw_button(panel, "-", _SEAL_MINUS_CX, _SEAL_ROW_Y,
                         (60, 60, 80), _SEAL_PBTN_W, _SEAL_PBTN_H, help_key="SEAL -")
            _draw_button(panel, "+", _SEAL_PLUS_CX, _SEAL_ROW_Y,
                         (60, 60, 80), _SEAL_PBTN_W, _SEAL_PBTN_H, help_key="SEAL +")
            seal_text = f"SEAL: {local_seal}"
            (tw, _), _ = cv2.getTextSize(seal_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.putText(panel, seal_text,
                        (_CTRL_W // 2 - tw // 2, _SEAL_ROW_Y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, _AMBER, 1, cv2.LINE_AA)
    elif patch_count > 0:
        _draw_button(panel, "CLR PTCH", _CTRL_W // 2, _SEAL_ROW_Y,
                     (60, 40, 40), _CLR_PTCH_W, _SEAL_PBTN_H)
    elif not has_take_zero:
        hint = "Press TAKE to unlock local mode"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(panel, hint, (_CTRL_W // 2 - tw // 2, _SEAL_ROW_Y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 60, 60), 1, cv2.LINE_AA)
    else:
        hint = "Click edge panel to select area"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(panel, hint, (_CTRL_W // 2 - tw // 2, _SEAL_ROW_Y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (60, 60, 60), 1, cv2.LINE_AA)

    # MERGE / EXIT MERGE row
    if merge_mode:
        _draw_button(panel, "EXIT MERGE", _CTRL_W // 2, _MERGE_BTN_CY,
                     (0, 100, 20), _EXIT_MERGE_W, _BTN_H)
    elif patch_count >= 1 and has_take_zero:
        _draw_button(panel, "MERGE", _CTRL_W // 2, _MERGE_BTN_CY,
                     _MERGE_GREEN, _MERGE_BTN_W, _BTN_H)
    else:
        hint2 = "Make patches to enable merge" if has_take_zero else "Press TAKE to unlock merge"
        col2  = (55, 55, 55) if has_take_zero else (70, 50, 50)
        (tw, _), _ = cv2.getTextSize(hint2, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(panel, hint2, (_CTRL_W // 2 - tw // 2, _MERGE_BTN_CY + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col2, 1, cv2.LINE_AA)

    # PRINT PREVIEW and PIN LABELS now live in the info column (see _draw_info_panel).

    return panel


def _draw_button(panel, label, cx, cy, color, btn_w=_BTN_W, btn_h=_BTN_H, help_key=None):
    x0, y0 = cx - btn_w // 2, cy - btn_h // 2
    x1, y1 = cx + btn_w // 2, cy + btn_h // 2
    _help_add(panel, help_key or _help_key(label), x0, y0, x1 + 1, y1 + 1, label)
    cv2.rectangle(panel, (x0, y0), (x1, y1), color, -1)
    cv2.rectangle(panel, (x0, y0), (x1, y1), (200, 200, 200), 1)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(panel, label, (cx - tw // 2, cy + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def _hit_button(x, y, cx, cy, btn_w=_BTN_W, btn_h=_BTN_H):
    return abs(x - cx) <= btn_w // 2 and abs(y - cy) <= btn_h // 2


# ---------------------------------------------------------------------------
# Image panel helpers
# ---------------------------------------------------------------------------

def _add_border(image: np.ndarray, px: int, color=(255, 255, 255)) -> np.ndarray:
    return cv2.copyMakeBorder(image, px, px, px, px,
                              cv2.BORDER_CONSTANT, value=color)


def _compute_composite_inv_gray(
    warped_display: np.ndarray,
    sliders: list,
    patches: list,
    super_areas: list | None = None,
) -> np.ndarray:
    """
    Compute a merged inv_gray from global thresholds plus all committed patches.
    Patches that belong to a super-area use the super-area's thresholds instead
    of their own.  inv_gray convention: 255 = background, 0 = edge.
    """
    g_vals    = [sl.value for sl in sliders]
    composite = compute_lab_edges(warped_display, *g_vals)
    sa_list   = super_areas or []
    for patch in patches:
        sa_id  = patch.get("super_area_id")
        if sa_id is not None:
            sa = next((s for s in sa_list if s["super_area_id"] == sa_id), None)
            thresh = sa["thresholds"] if sa else patch["thresholds"]
        else:
            thresh = patch["thresholds"]
        p_inv = compute_lab_edges(warped_display, *thresh)
        mask  = patch["mask"]
        composite[mask > 0] = np.minimum(composite[mask > 0], p_inv[mask > 0])
    return composite


def _render_inv_gray(inv_gray: np.ndarray, color_idx: int) -> np.ndarray:
    """Colorise an inv_gray map and add border — does not recompute edges."""
    _name, edge_bgr, bg_bgr = _EDGE_COLORS[color_idx]
    out = np.full((*inv_gray.shape, 3), bg_bgr, dtype=np.uint8)
    out[inv_gray == 0] = edge_bgr
    return _add_border(out, _BORDER)


def _make_edge_panel(
    warped_display: np.ndarray,
    sliders: list,
    color_idx: int = 0,
    patches: list | None = None,
    super_areas: list | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (bordered_BGR_panel, composite_inv_gray_cache)."""
    inv_gray = _compute_composite_inv_gray(warped_display, sliders, patches or [], super_areas)
    return _render_inv_gray(inv_gray, color_idx), inv_gray


def _make_overlay_panel(warped_display, sliders, color_idx, patches=None, super_areas=None):
    inv_gray = _compute_composite_inv_gray(warped_display, sliders, patches or [], super_areas)
    _name, edge_bgr, _bg = _EDGE_COLORS[color_idx]
    out = warped_display.copy()
    out[inv_gray == 0] = edge_bgr
    return _add_border(out, _BORDER)


def _scale_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    if h == target_h:
        return image.copy()
    scale  = target_h / h
    new_w  = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, target_h), interpolation=interp)


def _scale_to_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Scale *image* so its longer side equals *max_dim*, preserving aspect ratio."""
    h, w   = image.shape[:2]
    larger = max(h, w)
    if larger == max_dim:
        return image.copy()
    scale  = max_dim / larger
    new_w  = max(1, int(round(w * scale)))
    new_h  = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def _get_screen_size() -> tuple[int, int]:
    """Return (width, height) of the primary display in pixels."""
    try:
        import ctypes
        u32 = ctypes.windll.user32
        return int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))
    except Exception:
        pass
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        pass
    return 1920, 1080   # safe fallback


def _compute_panel_size(image: np.ndarray) -> tuple[int, int]:
    """Return the (width, height) each display panel image should be rendered at."""
    ih, iw     = image.shape[:2]
    sw, sh     = _get_screen_size()
    os_chrome  = _lay("screen", "os_chrome_h")

    avail_w = (sw - _CTRL_W - _CTRL2_W - _BORDER * 8) // 2
    avail_h = sh - _FILM_H - _BORDER * 4 - os_chrome

    scale  = min(avail_w / max(iw, 1), avail_h / max(ih, 1))
    new_w  = max(1, int(iw * scale))
    new_h  = max(1, int(ih * scale))
    return new_w, new_h


def _compute_panel_size_colorize(image: np.ndarray) -> tuple[int, int]:
    """Panel size for the 3-column colorize window (ctrl + edge + painted). No filmstrip."""
    ih, iw    = image.shape[:2]
    sw, sh    = _get_screen_size()
    os_chrome = _lay("screen", "os_chrome_h")
    avail_w   = (sw - _CTRL_W - _BORDER * 6) // 2
    avail_h   = sh - _BORDER * 4 - os_chrome
    scale     = min(avail_w / max(iw, 1), avail_h / max(ih, 1))
    return max(1, int(iw * scale)), max(1, int(ih * scale))


def _pad_to_height(img: np.ndarray, h: int) -> np.ndarray:
    dh = h - img.shape[0]
    if dh <= 0:
        return img
    out = np.vstack([img, np.full((dh, img.shape[1], 3), 28, dtype=np.uint8)])
    ent = _HELP_PANELS.get(id(img))
    if ent is not None and ent[0] is img:     # padding below keeps coordinates
        _HELP_PANELS[id(out)] = (out, list(ent[1]))
    return out


# ---------------------------------------------------------------------------
# Filmstrip helpers
# ---------------------------------------------------------------------------

def _generate_thumbnail(inv_gray: np.ndarray) -> np.ndarray:
    """Scale *inv_gray* to _FILM_THUMB_H, letterbox to _FILM_THUMB_W, return BGR."""
    h, w   = inv_gray.shape
    scale  = _FILM_THUMB_H / max(1, h)
    new_w  = max(1, int(round(w * scale)))
    small  = cv2.resize(inv_gray, (new_w, _FILM_THUMB_H), interpolation=cv2.INTER_AREA)
    canvas = np.full((_FILM_THUMB_H, _FILM_THUMB_W), 200, dtype=np.uint8)
    x0     = max(0, (_FILM_THUMB_W - new_w) // 2)
    x1     = min(_FILM_THUMB_W, x0 + new_w)
    canvas[:, x0:x1] = small[:, : x1 - x0]
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def _generate_color_thumbnail(bgr: np.ndarray) -> np.ndarray:
    """Scale a BGR color image to filmstrip thumbnail size."""
    h, w   = bgr.shape[:2]
    scale  = _FILM_THUMB_H / max(1, h)
    new_w  = max(1, int(round(w * scale)))
    small  = cv2.resize(bgr, (new_w, _FILM_THUMB_H), interpolation=cv2.INTER_AREA)
    canvas = np.full((_FILM_THUMB_H, _FILM_THUMB_W, 3), 50, dtype=np.uint8)
    x0 = max(0, (_FILM_THUMB_W - new_w) // 2)
    x1 = min(_FILM_THUMB_W, x0 + new_w)
    canvas[:, x0:x1] = small[:, :x1 - x0]
    return canvas


# ---------------------------------------------------------------------------
# Local region helpers
# ---------------------------------------------------------------------------

def _flood_fill_region(
    inv_gray: np.ndarray,
    seed_x: int,
    seed_y: int,
    seal_px: int = 0,
) -> np.ndarray:
    """Flood-fill from (seed_x, seed_y) through connected white pixels in inv_gray."""
    h, w = inv_gray.shape

    if seal_px > 0:
        k    = 2 * seal_px + 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        edges_fg  = cv2.bitwise_not(inv_gray)
        edges_fat = cv2.dilate(edges_fg, kern)
        work_img  = cv2.bitwise_not(edges_fat)
    else:
        work_img = inv_gray

    sx, sy = seed_x, seed_y

    if work_img[sy, sx] == 0:
        found = False
        for r in range(1, 14):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    nx, ny = sx + dx, sy + dy
                    if 0 <= nx < w and 0 <= ny < h and work_img[ny, nx] > 0:
                        sx, sy = nx, ny
                        found  = True
                        break
                if found:
                    break
            if found:
                break

    ff_img  = work_img.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff_img, ff_mask, (sx, sy), 128,
                  loDiff=10, upDiff=10,
                  flags=4 | cv2.FLOODFILL_MASK_ONLY)
    return (ff_mask[1:-1, 1:-1] > 0).astype(np.uint8) * 255


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _make_local_edge_panel(
    warped_display: np.ndarray,
    global_sliders: list,
    local_sliders: list,
    local_mask: np.ndarray,
    color_idx: int,
    patches: list | None = None,
    super_areas: list | None = None,
    base_inv: np.ndarray | None = None,
) -> np.ndarray:
    """Composite edge panel for local mode.
    If base_inv is given (Take-based local mode) it is the base edge map;
    otherwise the base is recomputed from the live global sliders."""
    if base_inv is not None:
        composite_base = base_inv
    else:
        composite_base = _compute_composite_inv_gray(
            warped_display, global_sliders, patches or [], super_areas)

    l_vals    = [sl.value for sl in local_sliders]
    local_inv = compute_lab_edges(warped_display, *l_vals)

    merged = composite_base.copy()
    merged[local_mask > 0] = local_inv[local_mask > 0]

    _name, edge_bgr, bg_bgr = _EDGE_COLORS[color_idx]
    out = np.full((*merged.shape, 3), bg_bgr, dtype=np.uint8)
    out[merged == 0] = edge_bgr

    outside = local_mask == 0
    out[outside] = (out[outside].astype(np.float32) * 0.35).astype(np.uint8)

    kernel  = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(local_mask, kernel, iterations=1)
    ring    = (dilated > 0) & (local_mask == 0)
    out[ring] = _AMBER

    banner_h = 28
    cv2.rectangle(out, (0, 0), (out.shape[1], banner_h), _AMBER, -1)
    cv2.putText(out,
                "LOCAL MODE  \u2014  Esc or click outside selection to exit",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (255, 255, 255), 1, cv2.LINE_AA)

    return _add_border(out, _BORDER, color=_AMBER)


def _make_zoom_panel(
    warped_display: np.ndarray,
    local_bbox: tuple[int, int, int, int],
) -> np.ndarray:
    x0, y0, x1, y1 = local_bbox
    h, w = warped_display.shape[:2]
    pad_x = max(10, int((x1 - x0) * 0.15))
    pad_y = max(10, int((y1 - y0) * 0.15))
    cx0 = max(0, x0 - pad_x);  cy0 = max(0, y0 - pad_y)
    cx1 = min(w, x1 + pad_x);  cy1 = min(h, y1 + pad_y)
    crop   = warped_display[cy0:cy1, cx0:cx1].copy()
    zoomed = _scale_to_height(crop, h)
    cv2.rectangle(zoomed, (0, 0), (64, 22), _AMBER, -1)
    cv2.putText(zoomed, "ZOOM", (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return _add_border(zoomed, _BORDER, color=_AMBER)


# ---------------------------------------------------------------------------
# Local mode transitions
# ---------------------------------------------------------------------------

def _make_local_sliders_from_thresholds(thresholds: tuple) -> list:
    return [
        _Slider(
            label   = _LOCAL_SLIDER_META[i][0],
            min_val = defn[1],
            max_val = defn[2],
            value   = max(defn[1], min(defn[2], thresholds[i])),
            color   = _LOCAL_SLIDER_META[i][1],
        )
        for i, defn in enumerate(_SLIDER_DEFS)
    ]


def _enter_local_mode(state: _EdgemapState, disp_x: int, disp_y: int) -> None:
    if not state.has_take_zero:
        return
    for i in range(len(state.patches) - 1, -1, -1):
        patch = state.patches[i]
        if patch["mask"][disp_y, disp_x] > 0:
            _enter_patch_edit_mode(state, i)
            return

    # Base map: the previewed Take if one is active, else the live composite.
    base_inv    = None
    base_thresh = None
    if state.preview_take_idx is not None:
        _bt = next((t for t in state.takes if t.index == state.preview_take_idx), None)
        if _bt is not None:
            base_inv    = _bt.display_inv_gray
            base_thresh = _bt.global_thresholds
    if base_inv is None:
        base_inv = state.inv_gray_cache
    if base_inv is None:
        return

    mask = _flood_fill_region(base_inv, disp_x, disp_y, seal_px=state.local_seal)
    bbox = _bbox_from_mask(mask)
    if bbox is None:
        return
    state.local_mask            = mask
    state.local_bbox            = bbox
    state.local_seed_disp       = (disp_x, disp_y)
    if base_thresh is not None:
        state.local_sliders     = _make_local_sliders_from_thresholds(base_thresh)
    else:
        state.local_sliders     = _make_local_sliders(state.sliders)
    state.local_init_vals       = [sl.value for sl in state.local_sliders]
    state.local_patch_idx       = None
    state.local_base_inv        = base_inv
    state.local_base_thresholds = base_thresh
    state.local_mode            = True
    state.local_dirty           = True


def _enter_patch_edit_mode(state: _EdgemapState, patch_idx: int) -> None:
    patch = state.patches[patch_idx]
    state.local_mask      = patch["mask"].copy()
    state.local_bbox      = patch["bbox"]
    state.local_seed_disp = None
    state.local_sliders   = _make_local_sliders_from_thresholds(patch["thresholds"])
    state.local_init_vals = list(patch["thresholds"])
    state.local_patch_idx = patch_idx
    state.local_base_inv        = None
    state.local_base_thresholds = None
    state.local_mode      = True
    state.local_dirty     = True


def _rerun_flood_fill(state: _EdgemapState) -> None:
    base = state.local_base_inv if state.local_base_inv is not None else state.inv_gray_cache
    if base is None or state.local_seed_disp is None:
        return
    sx, sy = state.local_seed_disp
    mask   = _flood_fill_region(base, sx, sy,
                                 seal_px=state.local_seal)
    bbox   = _bbox_from_mask(mask)
    if bbox is None:
        return
    state.local_mask  = mask
    state.local_bbox  = bbox
    state.local_dirty = True


def _exit_local_mode(state: _EdgemapState) -> None:
    state.local_mode       = False
    state.local_mask       = None
    state.local_bbox       = None
    state.local_seed_disp  = None
    state.local_patch_idx  = None
    state.local_sliders    = []
    state.local_init_vals  = []
    state.local_drag_idx   = None
    state.local_edge_panel = None
    state.local_zoom_panel = None
    state.local_base_inv        = None
    state.local_base_thresholds = None


def _commit_local_patch(state: _EdgemapState) -> None:
    if state.local_mask is None or not state.local_sliders:
        return
    local_vals = tuple(sl.value for sl in state.local_sliders)
    seed_vals  = tuple(state.local_init_vals)

    # No change from the seed values → nothing to commit.
    if local_vals == seed_vals:
        return

    h, w = state.warped_display.shape[:2]
    if state.local_patch_idx is not None:
        orig = state.patches[state.local_patch_idx]
        new_patch: dict = {
            "patch_id":      orig["patch_id"],
            "super_area_id": orig.get("super_area_id"),
            "mask":          state.local_mask.copy(),
            "thresholds":    local_vals,
            "bbox":          state.local_bbox,
            "seed_norm":     orig.get("seed_norm"),
            "seal":          orig.get("seal", _SEAL_DEFAULT),
        }
        state.patches[state.local_patch_idx] = new_patch
    else:
        new_patch = {
            "patch_id":      _alloc_patch_id(state),
            "super_area_id": None,
            "mask":          state.local_mask.copy(),
            "thresholds":    local_vals,
            "bbox":          state.local_bbox,
        }
        if state.local_seed_disp is not None:
            sx, sy = state.local_seed_disp
            new_patch["seed_norm"] = (sx / max(1, w), sy / max(1, h))
            new_patch["seal"]      = state.local_seal
        state.patches.append(new_patch)


def _patches_to_session_data(patches: list) -> list:
    """Convert state.patches to a JSON-serialisable list (no numpy arrays)."""
    out = []
    for p in patches:
        sn = p.get("seed_norm")
        if sn is None:
            continue
        out.append({
            "patch_id":      p.get("patch_id", 0),
            "super_area_id": p.get("super_area_id"),
            "seed_norm":     [round(sn[0], 6), round(sn[1], 6)],
            "seal":          int(p.get("seal", _SEAL_DEFAULT)),
            "thresholds":    list(p["thresholds"]),
        })
    return out


def _restore_patches_from_session(
    warped_display: np.ndarray,
    patches_data: list,
    global_sliders: list,
) -> tuple[list, int]:
    """Reconstruct patch masks from saved session data."""
    if not patches_data:
        return [], 0

    g_vals   = [sl.value for sl in global_sliders]
    inv_gray = compute_lab_edges(warped_display, *g_vals)
    h, w     = warped_display.shape[:2]
    restored = []
    max_pid  = -1

    for pd in patches_data:
        try:
            nx, ny    = pd["seed_norm"]
            seal      = int(pd.get("seal", _SEAL_DEFAULT))
            thresh    = tuple(pd["thresholds"])
            pid       = int(pd.get("patch_id", 0))
            sa_id     = pd.get("super_area_id")
            sx        = max(0, min(int(round(nx * w)), w - 1))
            sy        = max(0, min(int(round(ny * h)), h - 1))
            mask      = _flood_fill_region(inv_gray, sx, sy, seal_px=seal)
            bbox      = _bbox_from_mask(mask)
            if bbox is None:
                continue
            max_pid = max(max_pid, pid)
            restored.append({
                "patch_id":      pid,
                "super_area_id": sa_id,
                "mask":          mask,
                "thresholds":    thresh,
                "bbox":          bbox,
                "seed_norm":     (nx, ny),
                "seal":          seal,
            })
        except Exception:
            continue

    return restored, max_pid + 1


# ---------------------------------------------------------------------------
# Phase 2 — super-area helpers
# ---------------------------------------------------------------------------

def _alloc_patch_id(state: _EdgemapState) -> int:
    pid = state.next_patch_id
    state.next_patch_id += 1
    return pid


def _alloc_super_area_id(state: _EdgemapState) -> int:
    sid = state.next_super_area_id
    state.next_super_area_id += 1
    return sid


def _get_sa(state: _EdgemapState, sa_id: int) -> dict | None:
    return next((s for s in state.super_areas if s["super_area_id"] == sa_id), None)


def _masks_adjacent(mask_a: np.ndarray, mask_b: np.ndarray, px: int = _MERGE_ADJ_PX) -> bool:
    """Return True if mask_a and mask_b are within px pixels of each other."""
    k = 2 * px + 1
    kern    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate((mask_a > 0).astype(np.uint8), kern)
    return bool(np.any(dilated & (mask_b > 0).astype(np.uint8)))


def _make_merge_sliders_from_thresholds(thresholds: tuple) -> list:
    return [
        _Slider(
            label   = _MERGE_SLIDER_META[i][0],
            min_val = defn[1],
            max_val = defn[2],
            value   = max(defn[1], min(defn[2], thresholds[i])),
            color   = _MERGE_SLIDER_META[i][1],
        )
        for i, defn in enumerate(_SLIDER_DEFS)
    ]


def _enter_sa_edit(state: _EdgemapState, sa_id: int) -> None:
    """Open super-area Lab slider editing for sa_id."""
    sa = _get_sa(state, sa_id)
    if sa is None:
        return
    state.merge_active_sa_id = sa_id
    state.merge_sliders      = _make_merge_sliders_from_thresholds(sa["thresholds"])
    state.merge_init_vals    = list(sa["thresholds"])
    state.merge_drag_idx     = None
    state.merge_dirty        = True


def _exit_sa_edit(state: _EdgemapState) -> None:
    """Commit current SA sliders and leave SA edit (stay in merge mode)."""
    _commit_sa_edit(state)
    state.merge_active_sa_id = None
    state.merge_sliders      = []
    state.merge_init_vals    = []
    state.merge_drag_idx     = None


def _commit_sa_edit(state: _EdgemapState) -> None:
    """Write current merge slider values back to the active super-area."""
    if state.merge_active_sa_id is None or not state.merge_sliders:
        return
    sa = _get_sa(state, state.merge_active_sa_id)
    if sa is None:
        return
    sa["thresholds"] = tuple(sl.value for sl in state.merge_sliders)
    state.edges_dirty = True


def _unmerge_patch(state: _EdgemapState, patch_id: int) -> None:
    """Remove a patch from its super-area.  Dissolve SA if only 1 member remains."""
    patch = next((p for p in state.patches if p["patch_id"] == patch_id), None)
    if patch is None:
        return
    sa_id = patch.get("super_area_id")
    if sa_id is None:
        return
    sa = _get_sa(state, sa_id)
    if sa and patch_id in sa["patch_ids"]:
        sa["patch_ids"].remove(patch_id)
        if len(sa["patch_ids"]) <= 1:
            for p in state.patches:
                if p.get("super_area_id") == sa_id:
                    p["super_area_id"] = None
            state.super_areas = [s for s in state.super_areas if s["super_area_id"] != sa_id]
            if state.merge_active_sa_id == sa_id:
                state.merge_active_sa_id = None
                state.merge_sliders      = []
                state.merge_init_vals    = []
    patch["super_area_id"] = None
    state.edges_dirty  = True
    state.merge_dirty  = True


def _unpatch_by_id(state: _EdgemapState, patch_id: int) -> None:
    """Delete a patch entirely.  Unmerges from SA first if necessary."""
    _unmerge_patch(state, patch_id)
    state.patches     = [p for p in state.patches if p["patch_id"] != patch_id]
    state.edges_dirty = True
    state.merge_dirty = True


def _do_merge_lclick(state: _EdgemapState, disp_x: int, disp_y: int) -> None:
    """Handle a left-click on the edge panel while in merge mode."""
    try:
        _do_merge_lclick_inner(state, disp_x, disp_y)
    except Exception as exc:
        print(f"[MERGE lclick error] {exc!r}")


def _do_merge_lclick_inner(state: _EdgemapState, disp_x: int, disp_y: int) -> None:
    for patch in reversed(state.patches):
        if patch["mask"][disp_y, disp_x] > 0:
            sa_id = patch.get("super_area_id")
            if sa_id is not None:
                _enter_sa_edit(state, sa_id)
                state.merge_dirty = True
            return

    if state.inv_gray_cache is None:
        return
    mask = _flood_fill_region(state.inv_gray_cache, disp_x, disp_y,
                               seal_px=state.local_seal)
    bbox = _bbox_from_mask(mask)
    if bbox is None:
        return

    adjacent = None
    for patch in reversed(state.patches):
        if _masks_adjacent(mask, patch["mask"]):
            adjacent = patch
            break

    if adjacent is None:
        print("[MERGE] No adjacent patch found — click closer to an existing patch")
        return

    new_pid = _alloc_patch_id(state)
    h, w    = state.warped_display.shape[:2]
    new_patch: dict = {
        "patch_id":      new_pid,
        "super_area_id": None,
        "mask":          mask,
        "thresholds":    tuple(sl.value for sl in state.sliders),
        "bbox":          bbox,
        "seed_norm":     (disp_x / max(1, w), disp_y / max(1, h)),
        "seal":          state.local_seal,
    }

    adj_sa_id = adjacent.get("super_area_id")
    if adj_sa_id is None:
        new_sa_id = _alloc_super_area_id(state)
        adjacent["super_area_id"] = new_sa_id
        new_patch["super_area_id"] = new_sa_id
        sa = {
            "super_area_id": new_sa_id,
            "thresholds":    adjacent["thresholds"],
            "patch_ids":     [adjacent["patch_id"], new_pid],
        }
        state.super_areas.append(sa)
        state.patches.append(new_patch)
        _enter_sa_edit(state, new_sa_id)
    else:
        sa = _get_sa(state, adj_sa_id)
        new_patch["super_area_id"] = adj_sa_id
        sa["patch_ids"].append(new_pid)
        state.patches.append(new_patch)
        _enter_sa_edit(state, adj_sa_id)

    state.edges_dirty = True
    state.merge_dirty = True


def _do_merge_rclick(state: _EdgemapState, disp_x: int, disp_y: int) -> None:
    """Handle a right-click on the edge panel while in merge mode."""
    try:
        for patch in reversed(state.patches):
            if patch["mask"][disp_y, disp_x] > 0:
                sa_id = patch.get("super_area_id")
                if sa_id is not None:
                    _unmerge_patch(state, patch["patch_id"])
                else:
                    _unpatch_by_id(state, patch["patch_id"])
                return
    except Exception as exc:
        print(f"[MERGE rclick error] {exc!r}")


def _make_merge_edge_panel(
    warped_display: np.ndarray,
    sliders: list,
    patches: list,
    super_areas: list,
    color_idx: int,
    active_sa_id: int | None = None,
) -> np.ndarray:
    """Edge panel for merge mode: base composite + coloured rings per patch/SA."""
    composite = _compute_composite_inv_gray(warped_display, sliders, patches, super_areas)
    _name, edge_bgr, bg_bgr = _EDGE_COLORS[color_idx]
    out = np.full((*composite.shape, 3), bg_bgr, dtype=np.uint8)
    out[composite == 0] = edge_bgr

    kern = np.ones((5, 5), np.uint8)
    for patch in patches:
        sa_id   = patch.get("super_area_id")
        dilated = cv2.dilate(patch["mask"], kern, iterations=2)
        ring    = (dilated > 0) & (patch["mask"] == 0)
        if sa_id is None:
            ring_color = _AMBER
        elif sa_id == active_sa_id:
            ring_color = (80, 255, 80)
        else:
            ring_color = _MERGE_GREEN
        out[ring] = ring_color

    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 140, 40), -1)
    msg = "MERGE  \u2014  L-click=join/edit SA  R-click=unmerge/unpatch  Esc=exit"
    cv2.putText(out, msg, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1, cv2.LINE_AA)
    return _add_border(out, _BORDER, color=_MERGE_GREEN)


def _super_areas_to_session_data(super_areas: list) -> list:
    return [
        {
            "super_area_id": sa["super_area_id"],
            "thresholds":    list(sa["thresholds"]),
            "patch_ids":     list(sa["patch_ids"]),
        }
        for sa in super_areas
    ]


def _restore_super_areas_from_session(super_areas_data: list) -> list:
    result = []
    for sd in super_areas_data:
        try:
            result.append({
                "super_area_id": int(sd["super_area_id"]),
                "thresholds":    tuple(sd["thresholds"]),
                "patch_ids":     list(sd["patch_ids"]),
            })
        except Exception:
            continue
    return result


# ---------------------------------------------------------------------------
# Filmstrip — rendering and interaction
# ---------------------------------------------------------------------------

def _draw_info_panel(state: "_EdgemapState", panel_h: int) -> np.ndarray:
    """Secondary column: Take details, Lab bars, color swatches."""
    W = _CTRL2_W
    P = np.full((panel_h, W, 3), 22, dtype=np.uint8)

    def lbl(txt, y, col=(140,140,140), sc=0.40):
        cv2.putText(P, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)
    def hline(y):
        cv2.line(P, (6, y), (W-6, y), (50,50,50), 1)

    # Relocated global-mode buttons: OVL / CLR / PRINT PREVIEW / PIN LABELS.
    if not state.local_mode and not state.merge_mode:
        hline(_INFO_OVL_CY - 24)
        ovl_lbl = "OVL: ON " if state.overlay_on else "OVL: OFF"
        ovl_col = (35, 130, 35) if state.overlay_on else (60, 60, 60)
        _draw_button(P, ovl_lbl, _INFO_CX_LOCAL, _INFO_OVL_CY,
                     ovl_col, _INFO_BTN_W, _OC_BTN_H)
        clr_lbl = f"CLR: {_EDGE_COLORS[state.color_idx][0]}"
        _draw_button(P, clr_lbl, _INFO_CX_LOCAL, _INFO_CLR_CY,
                     (55, 55, 90), _INFO_BTN_W, _OC_BTN_H)
        pp_col = (85, 55, 125) if state.preview_take_idx is not None else (42, 38, 50)
        _draw_button(P, "PRINT PREVIEW", _INFO_CX_LOCAL, _INFO_PP_CY,
                     pp_col, _INFO_BTN_W2, _OC_BTN_H)
        _draw_button(P, "PIN LABELS", _INFO_CX_LOCAL, _INFO_PIN_CY,
                     (20, 110, 160), _INFO_BTN_W2, _OC_BTN_H)
        if state.diff_armed:
            if state.diff_b_idx is not None:
                diff_lbl, diff_col = "COMMIT DIFF", (0, 140, 200)
            else:
                diff_lbl, diff_col = "click Take B", (90, 70, 20)
            _draw_button(P, diff_lbl, _INFO_CX_LOCAL, _INFO_DIFF_CY,
                         diff_col, _INFO_BTN_W2, _OC_BTN_H)
            _draw_button(P, "-", _INFO_DIFF_MINUS_CX_LOCAL, _INFO_DIFF_TOL_CY,
                         (60, 60, 80), _INFO_DIFF_TOL_BTN_W, _INFO_DIFF_TOL_BTN_H, help_key="TOL -")
            _draw_button(P, "+", _INFO_DIFF_PLUS_CX_LOCAL, _INFO_DIFF_TOL_CY,
                         (60, 60, 80), _INFO_DIFF_TOL_BTN_W, _INFO_DIFF_TOL_BTN_H, help_key="TOL +")
            tol_text = f"TOL: {state.diff_tol}"
            (tw, _), _ = cv2.getTextSize(tol_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.putText(P, tol_text, (_INFO_CX_LOCAL - tw // 2, _INFO_DIFF_TOL_CY + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 160, 60), 1, cv2.LINE_AA)
        else:
            diff_enabled = state.preview_take_idx is not None and len(state.takes) >= 2
            diff_col = (85, 55, 20) if diff_enabled else (42, 38, 34)
            _draw_button(P, "DIFF", _INFO_CX_LOCAL, _INFO_DIFF_CY,
                         diff_col, _INFO_BTN_W2, _OC_BTN_H)
        _export_cy = min(_INFO_EXPORT_CY, panel_h - _OC_BTN_H)
        _draw_button(P, "EXPORT SHAPE", _INFO_CX_LOCAL, _export_cy,
                     (25, 100, 130), _INFO_BTN_W2, _OC_BTN_H)
    elif state.local_mode:
        hline(_INFO_OVL_CY - 24)
        _draw_button(P, "EXIT LOCAL", _INFO_CX_LOCAL, _INFO_OVL_CY,
                     _AMBER, _INFO_BTN_W, _OC_BTN_H)
        clr_lbl = f"CLR: {_EDGE_COLORS[state.color_idx][0]}"
        _draw_button(P, clr_lbl, _INFO_CX_LOCAL, _INFO_CLR_CY,
                     (55, 55, 90), _INFO_BTN_W, _OC_BTN_H)

    if not state.has_take_zero:
        cv2.rectangle(P, (0,0), (W,24), (30,30,90), -1)
        cv2.putText(P, "No T0 yet", (6,17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180,180,255), 1, cv2.LINE_AA)
        my = 44
        for line in ["Tune Lab sliders,", "then press TAKE", "to set T0.", "",
                     "Local, merge,", "colorize unlock", "after T0."]:
            lbl(line, my, col=(100,100,160)); my += 18
        return P

    sel = state.preview_take_idx
    entry = next((t for t in state.takes if t.index == sel), None) if sel is not None else None
    hdr = "LIVE" if sel is None else ("T0" if sel == 0 else f"T{sel}")
    hdr_col = (35,130,35) if sel is None else _AMBER
    thresh = (entry.global_thresholds if entry else tuple(sl.value for sl in state.sliders))

    cv2.rectangle(P, (0,0), (W,24), hdr_col, -1)
    cv2.putText(P, hdr, (8,17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,255,255), 1, cv2.LINE_AA)
    if entry and entry.seeded_from is not None:
        sf = f"\u2192T{entry.seeded_from}"
        (tw,_),_ = cv2.getTextSize(sf, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.putText(P, sf, (W-tw-6,17), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180,180,180), 1, cv2.LINE_AA)
    y = 30

    hline(y); y += 6
    for i,(nm,col) in enumerate(zip(("L*","a*","b*"),((180,180,180),(80,230,100),(50,230,240)))):
        lo = thresh[i*2]; hi = thresh[i*2+1]
        lbl(f"{nm} {lo}-{hi}", y+11, col=col)
        bx0,bx1 = W-68, W-8
        cv2.line(P,(bx0,y+7),(bx1,y+7),(50,50,50),6)
        p0 = bx0+int(lo/255*(bx1-bx0)); p1 = bx0+int(hi/255*(bx1-bx0))
        cv2.line(P,(p0,y+7),(p1,y+7),col,4)
        y += 20
    y += 4

    hline(y); y += 4
    lbl(f"patches: {len(state.patches)}", y+12, col=_AMBER if state.patches else (70,70,70))
    lbl(f"super-areas: {len(state.super_areas)}", y+26, col=_MERGE_GREEN if state.super_areas else (60,60,60))
    y += 36

    # Color versions are shown in the filmstrip's second row, not here.
    return P


def _make_filmstrip_panel(state: "_EdgemapState", total_w: int) -> np.ndarray:
    """Two-row filmstrip: Takes (top) + Color versions (bottom)."""
    panel  = np.full((_FILM_H, total_w, 3), 18, dtype=np.uint8)
    dimmed = state.local_mode or state.merge_mode

    cv2.line(panel, (0,0),           (total_w,0),           (55,55,55), 1)
    cv2.line(panel, (0,_FILM_ROW_H), (total_w,_FILM_ROW_H), (40,40,40), 1)

    ty0    = (_FILM_ROW_H - _FILM_THUMB_H - 16) // 2
    ty1    = _FILM_ROW_H + ty0
    btn_rx = total_w - _FILM_SEED_R - _FILM_BTN_W//2 - 12

    # Row 0: Takes
    for i, entry in enumerate(state.takes):
        sx = _FILM_START_X + i*_FILM_SLOT_W
        tx = sx + (_FILM_SLOT_W - _FILM_THUMB_W) // 2
        if tx+_FILM_THUMB_W > btn_rx:
            cv2.putText(panel, f"+{len(state.takes)-i} more",
                        (btn_rx-60, _FILM_ROW_H//2+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,80,80), 1, cv2.LINE_AA); break
        sel  = (not dimmed) and (state.preview_take_idx == entry.index)
        cv2.rectangle(panel,(tx-2,ty0-2),(tx+_FILM_THUMB_W+1,ty0+_FILM_THUMB_H+1),
                      _AMBER if sel else (50,50,50), 2 if sel else 1)
        roi = panel[ty0:ty0+_FILM_THUMB_H, tx:tx+_FILM_THUMB_W]
        src = entry.thumbnail[:_FILM_THUMB_H, :_FILM_THUMB_W]
        roi[:] = (src.astype(np.float32)*0.35).astype(np.uint8) if dimmed else src
        lbl2 = "T0" if entry.index==0 else f"T{entry.index}"
        if entry.diff_of is not None:
            tip2 = f"{lbl2}: diff of T{entry.diff_of['a']} and T{entry.diff_of['b']}"
        elif entry.seeded_from is not None:
            tip2 = f"{lbl2}: seeded from T{entry.seeded_from}"
        else:
            tip2 = lbl2
        _help_add(panel, "TAKE THUMB", tx - 2, ty0 - 2, tx + _FILM_THUMB_W + 2,
                  ty0 + _FILM_THUMB_H + 14, tip2)
        lc   = _AMBER if sel else ((60,60,60) if dimmed else (130,130,130))
        (lw,_),_ = cv2.getTextSize(lbl2, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(panel, lbl2, (tx+(_FILM_THUMB_W-lw)//2, ty0+_FILM_THUMB_H+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, lc, 1, cv2.LINE_AA)
        if entry.seeded_from is not None and not dimmed:
            sf = f"\u2192T{entry.seeded_from}"
            (sw2,_),_ = cv2.getTextSize(sf, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
            cv2.putText(panel, sf, (tx+(_FILM_THUMB_W-sw2)//2, ty0+_FILM_THUMB_H+24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (80,100,120), 1, cv2.LINE_AA)

    if dimmed:
        msg = "Exit merge/local mode to navigate Takes"
        (hw,_),_ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(panel, msg, (total_w//2-hw//2, _FILM_ROW_H//2+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (55,55,55), 1, cv2.LINE_AA)
        return panel

    # LIVE / SEED buttons
    live_cx = total_w - _FILM_LIVE_R
    _draw_button(panel, "LIVE", live_cx, _FILM_BTN_CY,
                 (35,130,35) if state.preview_take_idx is None else (50,50,50),
                 _FILM_BTN_W, _FILM_BTN_H)
    if state.preview_take_idx is not None:
        seed_cx = total_w - _FILM_SEED_R
        _draw_button(panel, "SEED", seed_cx, _FILM_BTN_CY,
                     (0,100,180), _FILM_BTN_W, _FILM_BTN_H)

    # Row 1: Color versions for selected Take
    sel_idx   = state.preview_take_idx
    sel_entry = next((t for t in state.takes if t.index == sel_idx), None) if sel_idx is not None else None
    if sel_entry is not None:
        cvs = sel_entry.color_versions
        for j, cv_rec in enumerate(cvs):
            sx2 = _FILM_START_X + j*_FILM_SLOT_W
            tx2 = sx2 + (_FILM_SLOT_W - _FILM_THUMB_W) // 2
            if tx2+_FILM_THUMB_W > btn_rx:
                cv2.putText(panel, f"+{len(cvs)-j} more",
                            (btn_rx-60, _FILM_ROW_H+_FILM_ROW_H//2+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,80,80), 1, cv2.LINE_AA); break
            vid = cv_rec.get("version_id", j)
            cv_sel = (state.preview_color_ver_id == vid)
            _help_add(panel, "COLOR THUMB", tx2 - 2, ty1 - 2, tx2 + _FILM_THUMB_W + 2,
                      ty1 + _FILM_THUMB_H + 14, f"C{vid}")
            cv2.rectangle(panel,(tx2-2,ty1-2),(tx2+_FILM_THUMB_W+1,ty1+_FILM_THUMB_H+1),
                          _ROSE if cv_sel else (60,40,60), 2 if cv_sel else 1)
            thumb = cv_rec.get("thumbnail")
            if thumb is not None:
                try:
                    panel[ty1:ty1+_FILM_THUMB_H, tx2:tx2+_FILM_THUMB_W] = \
                        thumb[:_FILM_THUMB_H, :_FILM_THUMB_W]
                except Exception:
                    pass
            (lw,_),_ = cv2.getTextSize(f"C{vid}", cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(panel, f"C{vid}",
                        (tx2+(_FILM_THUMB_W-lw)//2, ty1+_FILM_THUMB_H+12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        _ROSE if cv_sel else (100,70,120), 1, cv2.LINE_AA)
        # COLORIZE button
        clr_cx = total_w - _FILM_CLR_R
        clr_col = _ROSE if state.has_take_zero else (60,40,60)
        _draw_button(panel, "COLORIZE", clr_cx, _FILM_CLR_CY, clr_col, _FILM_CLR_BTN_W, _FILM_BTN_H)
    else:
        hint3 = "Select a Take to colorize"
        (hw,_),_ = cv2.getTextSize(hint3, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(panel, hint3, (total_w//2-hw//2, _FILM_ROW_H+_FILM_ROW_H//2+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (55,55,55), 1, cv2.LINE_AA)

    return panel


def _seed_from_take(state: "_EdgemapState", take_idx: int) -> None:
    entry = next((t for t in state.takes if t.index == take_idx), None)
    if entry is None or entry.diff_of is not None:
        return
    for sl, val in zip(state.sliders, entry.global_thresholds):
        sl.value = val
    state.seeded_from          = take_idx
    state.preview_take_idx     = None
    state.preview_color_ver_id = None
    state.edges_dirty          = True


def _make_diff_edge_panel(
    entry_a: "_TakeEntry",
    entry_b: "_TakeEntry",
    tol: int,
    color_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Edge where A has an edge and B does not (within tol px).  Dilates B's
    edge pixels by tol before subtracting, so near-coincident boundaries from
    slightly different thresholds don't leave ghost slivers.
    inv_gray convention: 255 = background, 0 = edge (same as elsewhere)."""
    a_inv = entry_a.display_inv_gray
    b_inv = entry_b.display_inv_gray
    b_edge_mask = (b_inv == 0).astype(np.uint8) * 255
    if tol > 0:
        k = 2 * tol + 1
        kernel = np.ones((k, k), np.uint8)
        b_near = cv2.dilate(b_edge_mask, kernel, iterations=1) > 0
    else:
        b_near = b_edge_mask > 0
    a_edge = (a_inv == 0)
    diff_edge = a_edge & ~b_near
    result = np.full_like(a_inv, 255)
    result[diff_edge] = 0
    return _render_inv_gray(result, color_idx), result


def _do_diff_take(state: "_EdgemapState") -> None:
    """Commit the armed A/B diff as a new Take."""
    entry_a = next((t for t in state.takes if t.index == state.diff_a_idx), None)
    entry_b = next((t for t in state.takes if t.index == state.diff_b_idx), None)
    if entry_a is None or entry_b is None:
        return
    _, diff_inv = _make_diff_edge_panel(entry_a, entry_b, state.diff_tol, state.color_idx)
    h_full, w_full = state.warped_full.shape[:2]
    full_edges = cv2.resize(diff_inv, (w_full, h_full), interpolation=cv2.INTER_NEAREST)
    next_idx = max((t.index for t in state.takes), default=-1) + 1
    thumb    = _generate_thumbnail(diff_inv)

    entry = _TakeEntry(
        index             = next_idx,
        edges_full        = full_edges,
        display_inv_gray  = diff_inv,
        global_thresholds = entry_a.global_thresholds,
        local_info        = None,
        seeded_from       = None,
        base_image        = state.base_image,
        thumbnail         = thumb,
        patches_snapshot  = [],
        is_new            = True,
        diff_of           = {"a": state.diff_a_idx, "b": state.diff_b_idx, "tol": state.diff_tol},
    )
    state.takes.append(entry)
    state.has_take_zero    = True
    state.diff_armed       = False
    state.diff_a_idx       = None
    state.diff_b_idx       = None
    state.diff_edge_panel  = None
    state.preview_take_idx = next_idx
    state.edges_dirty      = True


def _handle_filmstrip_click(state: "_EdgemapState", x: int, raw_y: int) -> None:
    """raw_y is relative to filmstrip top."""
    fy_bot = raw_y - _FILM_ROW_H

    # Top row: Take thumbnails + LIVE/SEED buttons
    if raw_y < _FILM_ROW_H:
        btn_rx = state.window_w - _FILM_SEED_R - _FILM_BTN_W//2 - 12 if state.window_w > 0 else 9999

        # LIVE button
        if state.window_w > 0:
            live_cx = state.window_w - _FILM_LIVE_R
            if _hit_button(x, raw_y, live_cx, _FILM_BTN_CY, _FILM_BTN_W, _FILM_BTN_H):
                state.preview_take_idx     = None
                state.preview_color_ver_id = None
                state.edges_dirty          = True
                return

            # SEED button (only when a Take is previewed)
            if state.preview_take_idx is not None:
                seed_cx = state.window_w - _FILM_SEED_R
                if _hit_button(x, raw_y, seed_cx, _FILM_BTN_CY, _FILM_BTN_W, _FILM_BTN_H):
                    _seed_from_take(state, state.preview_take_idx)
                    return

        # Take thumbnails
        if x >= _FILM_START_X:
            slot = (x - _FILM_START_X) // _FILM_SLOT_W
            if 0 <= slot < len(state.takes):
                entry = state.takes[slot]
                tx = _FILM_START_X + slot*_FILM_SLOT_W + (_FILM_SLOT_W - _FILM_THUMB_W)//2
                if tx + _FILM_THUMB_W > btn_rx:
                    return   # truncated slot
                if state.diff_armed:
                    if entry.index != state.diff_a_idx:
                        state.diff_b_idx  = entry.index
                        state.edges_dirty = True
                    return
                if state.preview_take_idx == entry.index:
                    # Deselect — return to live
                    state.preview_take_idx     = None
                    state.preview_color_ver_id = None
                    state.edges_dirty          = True
                else:
                    # Select this Take — preview only, sliders untouched
                    state.preview_take_idx     = entry.index
                    state.preview_color_ver_id = None
                    state.edges_dirty          = True
        return

    # Bottom row
    if not state.has_take_zero or state.preview_take_idx is None:
        return
    sel_entry = next((t for t in state.takes if t.index == state.preview_take_idx), None)
    if sel_entry is None:
        return
    # COLORIZE button
    if state.window_w > 0:
        clr_cx = state.window_w - _FILM_CLR_R
        if _hit_button(x, fy_bot, clr_cx, _FILM_BTN_CY, _FILM_CLR_BTN_W, _FILM_BTN_H):
            state.colorize_take_idx = state.preview_take_idx
            state.done = True
            return
    # Color version thumbnail
    if x >= _FILM_START_X:
        slot = (x - _FILM_START_X) // _FILM_SLOT_W
        cvs  = sel_entry.color_versions
        if 0 <= slot < len(cvs):
            vid = cvs[slot].get("version_id")
            state.preview_color_ver_id = None if state.preview_color_ver_id == vid else vid


# ---------------------------------------------------------------------------
# Mouse callback
# ---------------------------------------------------------------------------

def _edgemap_mouse(event: int, x: int, y: int, flags: int, param) -> None:
    state: _EdgemapState = param
    ep_w = state.warped_display.shape[1] + 2 * _BORDER
    _EP_X  = _CTRL_W + _CTRL2_W
    on_edge_panel = (_EP_X <= x < _EP_X + ep_w)

    # ---- RIGHT-CLICK -------------------------------------------------------
    if event == cv2.EVENT_RBUTTONDOWN:
        if state.main_panel_h > 0 and y >= state.main_panel_h:
            return
        if on_edge_panel:
            dh, dw = state.warped_display.shape[:2]
            disp_x = max(0, min(x - _EP_X - _BORDER, dw - 1))
            disp_y = max(0, min(y - _BORDER, dh - 1))
            if state.local_mode:
                _exit_local_mode(state)
                state.edges_dirty = True
            elif state.merge_mode:
                _do_merge_rclick(state, disp_x, disp_y)
            else:
                for patch in reversed(state.patches):
                    if patch["mask"][disp_y, disp_x] > 0:
                        _unpatch_by_id(state, patch["patch_id"])
                        return
        return

    # ---- LEFT-CLICK --------------------------------------------------------
    if event == cv2.EVENT_LBUTTONDOWN:

        # Filmstrip (below main panels)
        if state.main_panel_h > 0 and y >= state.main_panel_h:
            if not state.local_mode and not state.merge_mode:
                _handle_filmstrip_click(state, x, y - state.main_panel_h)
            return

        if x < _CTRL_W:
            # ---- Control panel ---------------------------------------------
            if state.merge_mode:
                if state.merge_active_sa_id is not None:
                    for i, sl in enumerate(state.merge_sliders):
                        ty = _track_y(i)
                        if (x - sl.handle_x()) ** 2 + (y - ty) ** 2 <= (_HANDLE_R + 5) ** 2:
                            state.merge_drag_idx = i
                            return
                if _hit_button(x, y, _BTN_RESET_CX, _BTN_CY):
                    if state.merge_active_sa_id is not None:
                        for sl, iv in zip(state.merge_sliders, state.merge_init_vals):
                            sl.value = iv
                        _commit_sa_edit(state)
                        state.merge_dirty = True
                elif _hit_button(x, y, _BTN_TAKE_CX, _BTN_CY):
                    _do_take(state)
                elif _hit_button(x, y, _BTN_DONE_CX, _BTN_CY):
                    state.done = True
                elif _hit_button(x, y, _BTN_CLR_CX, _OC_BTN_CY, _OC_BTN_W, _OC_BTN_H):
                    state.color_idx   = (state.color_idx + 1) % len(_EDGE_COLORS)
                    state.merge_dirty = True
                elif _hit_button(x, y, _CTRL_W // 2, _MERGE_BTN_CY, _EXIT_MERGE_W, _BTN_H):
                    if state.merge_active_sa_id is not None:
                        _exit_sa_edit(state)
                    state.merge_mode       = False
                    state.merge_dirty      = False
                    state.merge_edge_panel = None
                    state.edges_dirty      = True

            elif state.local_mode:
                for i, sl in enumerate(state.local_sliders):
                    ty = _track_y(i)
                    if (x - sl.handle_x()) ** 2 + (y - ty) ** 2 <= (_HANDLE_R + 5) ** 2:
                        state.local_drag_idx = i
                        return
                if _hit_button(x, y, _BTN_RESET_CX, _BTN_CY):
                    for sl, iv in zip(state.local_sliders, state.local_init_vals):
                        sl.value = iv
                    state.local_dirty = True
                elif _hit_button(x, y, _BTN_TAKE_CX, _BTN_CY):
                    _do_take(state)
                elif _hit_button(x, y, _BTN_DONE_CX, _BTN_CY):
                    state.done = True
                elif _hit_button(x, y, _SEAL_MINUS_CX, _SEAL_ROW_Y,
                                 _SEAL_PBTN_W, _SEAL_PBTN_H):
                    if state.local_patch_idx is None:
                        state.local_seal = max(_SEAL_MIN, state.local_seal - 1)
                        _rerun_flood_fill(state)
                elif _hit_button(x, y, _SEAL_PLUS_CX, _SEAL_ROW_Y,
                                 _SEAL_PBTN_W, _SEAL_PBTN_H):
                    if state.local_patch_idx is None:
                        state.local_seal = min(_SEAL_MAX, state.local_seal + 1)
                        _rerun_flood_fill(state)
                elif _hit_button(x, y, _CTRL_W // 2, _SEAL_ROW_Y, _PATCH_BTN_W, _SEAL_PBTN_H):
                    if state.local_patch_idx is not None:
                        del state.patches[state.local_patch_idx]
                        _exit_local_mode(state)
                        state.edges_dirty = True

            else:
                # Global mode
                for i, sl in enumerate(state.sliders):
                    ty = _track_y(i)
                    if (x - sl.handle_x()) ** 2 + (y - ty) ** 2 <= (_HANDLE_R + 5) ** 2:
                        state.drag_idx = i
                        return
                if _hit_button(x, y, _BTN_RESET_CX, _BTN_CY):
                    for sl, iv in zip(state.sliders, state.initial_values):
                        sl.value = iv
                    state.patches.clear()
                    state.super_areas.clear()
                    state.edges_dirty = True
                elif _hit_button(x, y, _BTN_TAKE_CX, _BTN_CY):
                    _do_take(state)
                elif _hit_button(x, y, _BTN_DONE_CX, _BTN_CY):
                    state.done = True
                elif (state.patches and
                      _hit_button(x, y, _CTRL_W // 2, _SEAL_ROW_Y, _CLR_PTCH_W, _SEAL_PBTN_H)):
                    state.patches.clear()
                    state.super_areas.clear()
                    state.edges_dirty = True
                elif (_hit_button(x, y, _CTRL_W // 2, _MERGE_BTN_CY, _MERGE_BTN_W, _BTN_H)
                      and len(state.patches) >= 1):
                    state.merge_mode  = True
                    state.merge_dirty = True
                    state.edges_dirty = True

        elif _CTRL_W <= x < _EP_X and not state.local_mode and not state.merge_mode:
            # ---- Info-column buttons (global mode) -------------------------
            if _hit_button(x, y, _INFO_CX_HIT, _INFO_OVL_CY, _INFO_BTN_W, _OC_BTN_H):
                state.overlay_on  = not state.overlay_on
                state.edges_dirty = True
            elif _hit_button(x, y, _INFO_CX_HIT, _INFO_CLR_CY, _INFO_BTN_W, _OC_BTN_H):
                state.color_idx   = (state.color_idx + 1) % len(_EDGE_COLORS)
                state.edges_dirty = True
            elif _hit_button(x, y, _INFO_CX_HIT, _INFO_PP_CY, _INFO_BTN_W2, _OC_BTN_H):
                if state.preview_take_idx is not None:
                    state.print_preview_take_idx = state.preview_take_idx
                    state.done = True
            elif _hit_button(x, y, _INFO_CX_HIT, _INFO_PIN_CY, _INFO_BTN_W2, _OC_BTN_H):
                state.pin_labels_requested = True
                state.done = True
            elif (state.diff_armed and _hit_button(
                    x, y, _INFO_DIFF_MINUS_CX_HIT, _INFO_DIFF_TOL_CY,
                    _INFO_DIFF_TOL_BTN_W, _INFO_DIFF_TOL_BTN_H)):
                state.diff_tol    = max(_DIFF_TOL_MIN, state.diff_tol - 1)
                state.edges_dirty = True
            elif (state.diff_armed and _hit_button(
                    x, y, _INFO_DIFF_PLUS_CX_HIT, _INFO_DIFF_TOL_CY,
                    _INFO_DIFF_TOL_BTN_W, _INFO_DIFF_TOL_BTN_H)):
                state.diff_tol    = min(_DIFF_TOL_MAX, state.diff_tol + 1)
                state.edges_dirty = True
            elif (state.diff_armed and _hit_button(
                    x, y, _INFO_CX_HIT, _INFO_DIFF_CY, _INFO_BTN_W2, _OC_BTN_H)):
                if state.diff_b_idx is not None:
                    _do_diff_take(state)
                else:
                    state.diff_armed = False
                    state.diff_a_idx = None
                    state.edges_dirty = True
            elif (not state.diff_armed and state.preview_take_idx is not None
                  and len(state.takes) >= 2
                  and _hit_button(x, y, _INFO_CX_HIT, _INFO_DIFF_CY, _INFO_BTN_W2, _OC_BTN_H)):
                state.diff_armed  = True
                state.diff_a_idx  = state.preview_take_idx
                state.diff_b_idx  = None
                state.edges_dirty = True
            elif _hit_button(x, y, _INFO_CX_HIT,
                             min(_INFO_EXPORT_CY, state.main_panel_h - _OC_BTN_H),
                             _INFO_BTN_W2, _OC_BTN_H):
                state.export_requested = True
                state.done             = True

        elif _CTRL_W <= x < _EP_X and state.local_mode:
            # ---- Info-column buttons (local mode) --------------------------
            if _hit_button(x, y, _INFO_CX_HIT, _INFO_OVL_CY, _INFO_BTN_W, _OC_BTN_H):
                _commit_local_patch(state)
                _exit_local_mode(state)
                state.edges_dirty = True
            elif _hit_button(x, y, _INFO_CX_HIT, _INFO_CLR_CY, _INFO_BTN_W, _OC_BTN_H):
                state.color_idx   = (state.color_idx + 1) % len(_EDGE_COLORS)
                state.local_dirty = True

        elif on_edge_panel:
            # ---- Edge panel click ------------------------------------------
            dh, dw = state.warped_display.shape[:2]
            disp_x = max(0, min(x - _EP_X - _BORDER, dw - 1))
            disp_y = max(0, min(y - _BORDER, dh - 1))

            if state.merge_mode:
                _do_merge_lclick(state, disp_x, disp_y)
            elif state.local_mode:
                if state.local_mask is not None and state.local_mask[disp_y, disp_x] == 0:
                    _commit_local_patch(state)
                    _exit_local_mode(state)
                    state.edges_dirty = True
                else:
                    state.local_dirty = True
            else:
                _enter_local_mode(state, disp_x, disp_y)

    # ---- MOUSE MOVE --------------------------------------------------------
    elif event == cv2.EVENT_MOUSEMOVE:
        if state.merge_mode and state.merge_drag_idx is not None:
            sl = state.merge_sliders[state.merge_drag_idx]
            nv = sl.value_from_x(x)
            if nv != sl.value:
                sl.value = nv
                _commit_sa_edit(state)
                state.merge_dirty = True
        elif state.local_mode and state.local_drag_idx is not None:
            sl = state.local_sliders[state.local_drag_idx]
            nv = sl.value_from_x(x)
            if nv != sl.value:
                sl.value          = nv
                state.local_dirty = True
        elif not state.local_mode and not state.merge_mode and state.drag_idx is not None:
            sl = state.sliders[state.drag_idx]
            nv = sl.value_from_x(x)
            if nv != sl.value:
                sl.value          = nv
                state.edges_dirty = True

    # ---- BUTTON UP ---------------------------------------------------------
    elif event == cv2.EVENT_LBUTTONUP:
        state.drag_idx       = None
        state.local_drag_idx = None
        state.merge_drag_idx = None


# ---------------------------------------------------------------------------
# Take helper
# ---------------------------------------------------------------------------

def _do_take(state: _EdgemapState) -> None:
    """Compute a full-resolution edge map and append a _TakeEntry to state.takes."""
    h_full, w_full = state.warped_full.shape[:2]

    # Take-based local mode: base the new Take on the previewed Take's map/thresholds.
    take_based = (state.local_mode and state.local_mask is not None
                  and state.local_sliders and state.local_base_inv is not None)

    if take_based and state.local_base_thresholds is not None:
        global_vals = tuple(state.local_base_thresholds)
    else:
        global_vals = tuple(sl.value for sl in state.sliders)

    if take_based:
        composite_base = state.local_base_inv
    else:
        composite_base = _compute_composite_inv_gray(
            state.warped_display, state.sliders, state.patches, state.super_areas)

    if state.local_mode and state.local_mask is not None and state.local_sliders:
        l_vals    = [sl.value for sl in state.local_sliders]
        local_inv = compute_lab_edges(state.warped_display, *l_vals)
        merged    = composite_base.copy()
        merged[state.local_mask > 0] = local_inv[state.local_mask > 0]
        display_inv_gray = merged

        rx = w_full / max(1, state.warped_display.shape[1])
        ry = h_full / max(1, state.warped_display.shape[0])
        if take_based:
            full_inv_global = cv2.resize(composite_base, (w_full, h_full),
                                         interpolation=cv2.INTER_NEAREST)
        else:
            full_inv_global = compute_lab_edges(state.warped_full, *global_vals)
        full_inv_local  = compute_lab_edges(state.warped_full, *l_vals)
        full_edges      = full_inv_global.copy()

        sdx, sdy = state.local_seed_disp if state.local_seed_disp else (0, 0)
        local_info: dict | None = None
        if state.local_bbox is not None:
            x0, y0, x1, y1 = state.local_bbox
            # Scale mask to full resolution
            mask_full = cv2.resize(state.local_mask, (w_full, h_full),
                                   interpolation=cv2.INTER_NEAREST)
            full_edges[mask_full > 0] = full_inv_local[mask_full > 0]
            local_info = {
                "seed": (int(sdx * rx), int(sdy * ry)),
                "bbox": (int(x0 * rx), int(y0 * ry),
                         int(x1 * rx), int(y1 * ry)),
                "thresholds": l_vals,
            }
    else:
        display_inv_gray = composite_base
        full_edges       = cv2.resize(composite_base, (w_full, h_full),
                                      interpolation=cv2.INTER_NEAREST)
        local_info = None

    next_idx = max((t.index for t in state.takes), default=-1) + 1
    thumb    = _generate_thumbnail(display_inv_gray)

    entry = _TakeEntry(
        index             = next_idx,
        edges_full        = full_edges,
        display_inv_gray  = display_inv_gray,
        global_thresholds = global_vals,
        local_info        = local_info,
        seeded_from       = state.seeded_from,
        base_image        = state.base_image,
        thumbnail         = thumb,
        patches_snapshot  = _patches_to_session_data(state.patches),
        is_new            = True,
    )
    state.takes.append(entry)
    state.has_take_zero    = True
    state.preview_take_idx = None


# ===========================================================================
# Colorize editor  (Phase 3)
# ===========================================================================

@dataclass
class _ColorizeState:
    warped_full:     np.ndarray
    warped_display:  np.ndarray
    take_inv_gray:   np.ndarray
    inv_gray_full:   np.ndarray
    lab_patches:     list
    super_areas:     list
    sliders:         list
    painted_display: np.ndarray = field(default_factory=lambda: np.zeros((1,1,3), np.uint8))
    pending_mask:    Optional[np.ndarray] = None
    pending_seed:    Optional[tuple]      = None
    dominant_hsv:    Optional[tuple]      = None
    local_seal:      int  = _SEAL_DEFAULT
    committed:       list = field(default_factory=list)
    done:            bool = False
    saved:           bool = False
    left_dirty:      bool = True
    right_dirty:     bool = True
    left_panel:      Optional[np.ndarray] = None
    right_panel:     Optional[np.ndarray] = None
    drag_idx:        Optional[int] = None


def _resolve_clr_mask(cs: _ColorizeState, dx: int, dy: int) -> Optional[np.ndarray]:
    """SA > standalone patch > flood fill against Take composite edge map."""
    for sa in cs.super_areas:
        combined = None
        for pid in sa["patch_ids"]:
            p = next((p for p in cs.lab_patches if p.get("patch_id") == pid), None)
            if p is not None:
                combined = p["mask"] if combined is None else np.maximum(combined, p["mask"])
        if combined is not None and combined[dy, dx] > 0:
            return combined.copy()
    for p in reversed(cs.lab_patches):
        if p.get("super_area_id") is None and p["mask"][dy, dx] > 0:
            return p["mask"].copy()
    return _flood_fill_region(cs.take_inv_gray, dx, dy, seal_px=cs.local_seal)


def _apply_hsv_abs(img: np.ndarray, mask: np.ndarray, h_t: int, s_t: int, v_pct: int) -> np.ndarray:
    """Set H and S absolutely, scale V, only where mask > 0."""
    out  = img.copy()
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return out
    hsvf = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsvf[ys, xs, 0] = float(h_t)
    hsvf[ys, xs, 1] = float(s_t)
    hsvf[ys, xs, 2] = np.clip(hsvf[ys, xs, 2] * (v_pct / 100.0), 0, 255)
    return cv2.cvtColor(np.clip(hsvf, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _make_clr_left(cs: _ColorizeState) -> np.ndarray:
    img = np.full((*cs.take_inv_gray.shape, 3), (255, 255, 255), dtype=np.uint8)
    img[cs.take_inv_gray == 0] = (0, 0, 0)

    if cs.pending_mask is not None:
        colored = _apply_hsv_abs(cs.warped_display, cs.pending_mask,
                                  cs.sliders[0].value, cs.sliders[1].value, cs.sliders[2].value)
        img[cs.pending_mask > 0] = colored[cs.pending_mask > 0]
        kern    = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(cs.pending_mask, kern, iterations=1)
        img[(dilated > 0) & (cs.pending_mask == 0) & (cs.take_inv_gray > 0)] = (180, 180, 60)

    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (40, 40, 80), -1)
    cv2.putText(img,
                f"EDGE  \u2014  click to select region  |  committed: {len(cs.committed)}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return _add_border(img, _BORDER)


def _make_clr_right(cs: _ColorizeState) -> np.ndarray:
    img = cs.painted_display.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (40, 60, 40), -1)
    cv2.putText(img, "PAINTED  \u2014  A=apply  S=save  R=reset  Esc=cancel",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return _add_border(img, _BORDER, color=_ROSE)


def _draw_clr_ctrl(cs: _ColorizeState) -> np.ndarray:
    W = _CTRL_W
    panel = np.full((_CLR_TOTAL_H, W, 3), 28, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (W, _CLR_CTRL_TOP - 4), (80, 40, 120), -1)
    cv2.putText(panel, "HSV Target", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    for i, sl in enumerate(cs.sliders):
        ty = _CLR_CTRL_TOP + i * _CLR_BAND_H + 58
        if i > 0:
            cv2.line(panel, (10, _CLR_CTRL_TOP + i*_CLR_BAND_H - 6),
                     (W-10, _CLR_CTRL_TOP + i*_CLR_BAND_H - 6), (60, 60, 60), 1)
        cv2.putText(panel, sl.label, (_TRACK_X0, ty-26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, sl.color, 1, cv2.LINE_AA)
        _help_add(panel, sl.label, 10, ty - 42, W - 10, ty + 30)
        cv2.line(panel, (_TRACK_X0, ty), (_TRACK_X1, ty), (90, 90, 90), 2)
        for tx2 in (_TRACK_X0, _TRACK_X1):
            cv2.line(panel, (tx2, ty-5), (tx2, ty+5), (70, 70, 70), 1)
        hx = sl.handle_x()
        cv2.circle(panel, (hx, ty), _HANDLE_R, sl.color, -1)
        cv2.circle(panel, (hx, ty), _HANDLE_R+1, (240, 240, 240), 1)
        vs = str(sl.value)
        (tw, _), _ = cv2.getTextSize(vs, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(panel, vs, (_TRACK_X1-tw, ty+24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA)

    if cs.dominant_hsv is not None:
        dh, ds, dv = cs.dominant_hsv
        dbgr = cv2.cvtColor(np.array([[[dh, ds, dv]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        sw_y = _CLR_BTN_CY - 22
        cv2.rectangle(panel, (W//2-44, sw_y-10), (W//2+44, sw_y+10),
                      (int(dbgr[0]), int(dbgr[1]), int(dbgr[2])), -1)
        cv2.rectangle(panel, (W//2-44, sw_y-10), (W//2+44, sw_y+10), (160, 160, 160), 1)
        info = f"H:{dh}  S:{ds}  V:{dv}"
        (tw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.putText(panel, info, (W//2-tw//2, sw_y+24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140, 140, 140), 1, cv2.LINE_AA)

    _draw_button(panel, "RESET", _CLR_RESET_CX, _CLR_BTN_CY, (90, 90, 30))
    _draw_button(panel, "APPLY", _CLR_APPLY_CX, _CLR_BTN_CY, (35, 130, 35))
    _draw_button(panel, "-", _SEAL_MINUS_CX, _CLR_SEAL_ROW_Y, (60,60,80), _SEAL_PBTN_W, _SEAL_PBTN_H, help_key="SEAL -")
    _draw_button(panel, "+", _SEAL_PLUS_CX,  _CLR_SEAL_ROW_Y, (60,60,80), _SEAL_PBTN_W, _SEAL_PBTN_H, help_key="SEAL +")
    st = f"SEAL: {cs.local_seal}"
    (tw, _), _ = cv2.getTextSize(st, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.putText(panel, st, (W//2-tw//2, _CLR_SEAL_ROW_Y+5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, _AMBER, 1, cv2.LINE_AA)
    _draw_button(panel, "SAVE", W//2, _CLR_SAVE_CY,
                 (0, 140, 80) if cs.committed else (50, 50, 50), _CLR_WIDE_BTN_W, _BTN_H)
    if cs.committed:
        _draw_button(panel, "CLR ALL", W//2, _CLR_CLR_CY, (60, 40, 40), _CLR_WIDE_BTN_W, _SEAL_PBTN_H)
    elif cs.pending_mask is not None:
        ht = "Adjust HSV then APPLY"
        (tw, _), _ = cv2.getTextSize(ht, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(panel, ht, (W//2-tw//2, _CLR_CLR_CY+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _AMBER, 1, cv2.LINE_AA)
    else:
        ht2 = "Click edge map to select"
        (tw, _), _ = cv2.getTextSize(ht2, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(panel, ht2, (W//2-tw//2, _CLR_CLR_CY+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (70, 70, 70), 1, cv2.LINE_AA)
    return panel


def _clr_apply(cs: _ColorizeState) -> None:
    if cs.pending_mask is None:
        return
    h, w = cs.warped_display.shape[:2]
    sx, sy = cs.pending_seed
    cs.painted_display = _apply_hsv_abs(
        cs.painted_display, cs.pending_mask,
        cs.sliders[0].value, cs.sliders[1].value, cs.sliders[2].value)
    cs.committed.append({
        "seed_norm": (sx / max(1,w), sy / max(1,h)),
        "seal": cs.local_seal,
        "hsv": (cs.sliders[0].value, cs.sliders[1].value, cs.sliders[2].value),
    })
    cs.pending_mask = None; cs.pending_seed = None; cs.dominant_hsv = None
    for sl, d in zip(cs.sliders, _CLR_SLIDER_DEFS): sl.value = d[3]
    cs.left_dirty = cs.right_dirty = True


def _clr_rerun(cs: _ColorizeState) -> None:
    if cs.pending_seed is None: return
    sx, sy = cs.pending_seed
    m = _resolve_clr_mask(cs, sx, sy)
    if m is not None:
        cs.pending_mask = m; cs.left_dirty = cs.right_dirty = True


def _colorize_mouse(event: int, x: int, y: int, flags: int, param) -> None:
    cs: _ColorizeState = param
    lw    = cs.take_inv_gray.shape[1] + 2 * _BORDER
    on_L  = (_CTRL_W <= x < _CTRL_W + lw)
    on_R  = (_CTRL_W + lw <= x)

    if event == cv2.EVENT_RBUTTONDOWN and on_R and cs.committed:
        cs.committed.pop()
        cs.painted_display = cs.warped_display.copy()
        for rec in cs.committed:
            nx, ny = rec["seed_norm"]
            dh2, dw2 = cs.take_inv_gray.shape[:2]
            sx2 = max(0, min(int(round(nx*dw2)), dw2-1))
            sy2 = max(0, min(int(round(ny*dh2)), dh2-1))
            m2 = _resolve_clr_mask(cs, sx2, sy2)
            if m2 is not None:
                cs.painted_display = _apply_hsv_abs(cs.painted_display, m2, *rec["hsv"])
        cs.right_dirty = True

    elif event == cv2.EVENT_LBUTTONDOWN:
        if x < _CTRL_W:
            for i, sl in enumerate(cs.sliders):
                ty = _CLR_CTRL_TOP + i * _CLR_BAND_H + 58
                if (x-sl.handle_x())**2 + (y-ty)**2 <= (_HANDLE_R+5)**2:
                    cs.drag_idx = i; return
            if _hit_button(x, y, _CLR_RESET_CX, _CLR_BTN_CY):
                for sl, d in zip(cs.sliders, _CLR_SLIDER_DEFS): sl.value = d[3]
                cs.left_dirty = cs.right_dirty = True
            elif _hit_button(x, y, _CLR_APPLY_CX, _CLR_BTN_CY): _clr_apply(cs)
            elif _hit_button(x, y, _SEAL_MINUS_CX, _CLR_SEAL_ROW_Y, _SEAL_PBTN_W, _SEAL_PBTN_H):
                cs.local_seal = max(_SEAL_MIN, cs.local_seal-1); _clr_rerun(cs)
            elif _hit_button(x, y, _SEAL_PLUS_CX, _CLR_SEAL_ROW_Y, _SEAL_PBTN_W, _SEAL_PBTN_H):
                cs.local_seal = min(_SEAL_MAX, cs.local_seal+1); _clr_rerun(cs)
            elif _hit_button(x, y, _CTRL_W//2, _CLR_SAVE_CY, _CLR_WIDE_BTN_W, _BTN_H):
                if cs.committed: cs.saved = True; cs.done = True
            elif cs.committed and _hit_button(x, y, _CTRL_W//2, _CLR_CLR_CY, _CLR_WIDE_BTN_W, _SEAL_PBTN_H):
                cs.committed.clear()
                cs.painted_display = cs.warped_display.copy()
                cs.pending_mask = None; cs.pending_seed = None; cs.dominant_hsv = None
                cs.left_dirty = cs.right_dirty = True
        elif on_L:
            dh2, dw2 = cs.take_inv_gray.shape[:2]
            dx = max(0, min(x - _CTRL_W - _BORDER, dw2-1))
            dy = max(0, min(y - _BORDER, dh2-1))
            mask = _resolve_clr_mask(cs, dx, dy)
            if mask is not None:
                ys, xs = np.where(mask > 0)
                if len(ys) > 0:
                    hsv_img = cv2.cvtColor(cs.warped_display, cv2.COLOR_BGR2HSV)
                    h_vals  = hsv_img[ys, xs, 0].astype(np.float32)
                    s_vals  = hsv_img[ys, xs, 1].astype(np.float32)
                    v_vals  = hsv_img[ys, xs, 2].astype(np.float32)
                    h_sin   = float(np.mean(np.sin(h_vals * np.pi / 90.0)))
                    h_cos   = float(np.mean(np.cos(h_vals * np.pi / 90.0)))
                    dom_h   = int(np.degrees(np.arctan2(h_sin, h_cos)) * 90.0 / 180.0) % 180
                    dom_s   = int(np.median(s_vals))
                    dom_v   = int(np.median(v_vals))
                    cs.sliders[0].value = dom_h
                    cs.sliders[1].value = dom_s
                    cs.sliders[2].value = 100
                    cs.dominant_hsv = (dom_h, dom_s, dom_v)
                cs.pending_mask = mask; cs.pending_seed = (dx, dy)
                cs.left_dirty = cs.right_dirty = True

    elif event == cv2.EVENT_MOUSEMOVE and cs.drag_idx is not None:
        sl = cs.sliders[cs.drag_idx]
        nv = sl.value_from_x(x)
        if nv != sl.value:
            sl.value = nv; cs.left_dirty = cs.right_dirty = True

    elif event == cv2.EVENT_LBUTTONUP:
        cs.drag_idx = None


def _committed_to_session_data(committed: list) -> list:
    return [{"seed_norm": list(r["seed_norm"]), "seal": r["seal"], "hsv": list(r["hsv"])}
            for r in committed]


def _apply_color_full_res(
    base_full: np.ndarray,
    inv_gray_full: np.ndarray,
    committed: list,
    full_lab_patches: list,
    super_areas: list,
) -> np.ndarray:
    out = base_full.copy()
    for rec in committed:
        try:
            nx, ny = rec["seed_norm"]; seal = int(rec.get("seal", _SEAL_DEFAULT))
            h_t, s_t, v_pct = rec["hsv"]
            h_f, w_f = out.shape[:2]
            sx = max(0, min(int(round(nx*w_f)), w_f-1))
            sy = max(0, min(int(round(ny*h_f)), h_f-1))
            mask = None
            for sa in super_areas:
                comb = None
                for pid in sa["patch_ids"]:
                    p = next((p for p in full_lab_patches if p.get("patch_id")==pid), None)
                    if p is not None:
                        comb = p["mask"] if comb is None else np.maximum(comb, p["mask"])
                if comb is not None and comb[sy, sx] > 0:
                    mask = comb; break
            if mask is None:
                for p in reversed(full_lab_patches):
                    if p.get("super_area_id") is None and p["mask"][sy,sx] > 0:
                        mask = p["mask"]; break
            if mask is None:
                mask = _flood_fill_region(inv_gray_full, sx, sy, seal_px=seal)
            out = _apply_hsv_abs(out, mask, h_t, s_t, v_pct)
        except Exception as exc:
            print(f"[WARN] colorize full-res: {exc!r}")
    return out


def edit_colorize(
    warped_full: np.ndarray,
    take_inv_gray_disp: np.ndarray,
    take_inv_gray_full: np.ndarray,
    lab_patches: list,
    super_areas: list,
    base_display: np.ndarray | None = None,
    base_full: np.ndarray | None = None,
    initial_committed: list | None = None,
) -> tuple[np.ndarray | None, list]:
    """Two-panel colorize editor."""
    sliders = [
        _Slider(label=d[0], min_val=d[1], max_val=d[2], value=d[3], color=d[4])
        for d in _CLR_SLIDER_DEFS
    ]
    disp_w, disp_h = _compute_panel_size_colorize(warped_full)
    interp         = cv2.INTER_AREA if disp_w < warped_full.shape[1] else cv2.INTER_LINEAR
    warped_disp    = cv2.resize(warped_full, (disp_w, disp_h), interpolation=interp)
    painted_start  = (cv2.resize(base_display, (disp_w, disp_h), interpolation=interp)
                      if base_display is not None else warped_disp.copy())

    inv_d = cv2.resize(take_inv_gray_disp, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
    disp_patches: list = []
    for p in (lab_patches or []):
        sp = dict(p)
        sp["mask"] = cv2.resize(p["mask"], (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
        disp_patches.append(sp)

    cs = _ColorizeState(
        warped_full    = warped_full,
        warped_display = warped_disp,
        take_inv_gray  = inv_d,
        inv_gray_full  = take_inv_gray_full,
        lab_patches    = disp_patches,
        super_areas    = super_areas or [],
        sliders        = sliders,
        painted_display = painted_start,
    )

    if initial_committed:
        for rec in initial_committed:
            try:
                nx, ny = rec["seed_norm"]; seal = int(rec.get("seal", _SEAL_DEFAULT))
                sx = max(0, min(int(round(nx*disp_w)), disp_w-1))
                sy = max(0, min(int(round(ny*disp_h)), disp_h-1))
                m  = _resolve_clr_mask(cs, sx, sy)
                if m is None: continue
                h_t, s_t, v_pct = rec["hsv"]
                cs.painted_display = _apply_hsv_abs(cs.painted_display, m, h_t, s_t, v_pct)
                cs.committed.append(rec)
            except Exception:
                continue

    view = cvview.View(_CLR_WINDOW, _colorize_mouse, cs, help_section="colorize",
                       role=cvview.DIALOG)

    try:
        while not cs.done:
            if cs.left_dirty:
                cs.left_panel  = _make_clr_left(cs)
                cs.left_dirty  = False
            if cs.right_dirty:
                cs.right_panel = _make_clr_right(cs)
                cs.right_dirty = False
            ctrl  = _draw_clr_ctrl(cs)
            frame, regions = _compose("colorize", [[ctrl, cs.left_panel, cs.right_panel]])
            view.show(frame, regions)
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(_CLR_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if view.handle_key(key):
                continue
            if key in (ord("a"), ord("A")):
                _clr_apply(cs)
            elif key in (ord("r"), ord("R")):
                for sl, d in zip(cs.sliders, _CLR_SLIDER_DEFS): sl.value = d[3]
                cs.left_dirty = cs.right_dirty = True
            elif key in (ord("s"), ord("S")):
                if cs.committed: cs.saved = True; cs.done = True
            elif key in (27, ord("q"), ord("Q")): cs.done = True
    finally:
        try:
            cv2.destroyWindow(_CLR_WINDOW)
        except Exception:
            pass

    if not cs.saved or not cs.committed:
        return None, []

    print("[INFO] Applying color at full resolution...")
    h_f, w_f = warped_full.shape[:2]
    base_fr  = base_full if base_full is not None else warped_full
    full_pts: list = []
    for p in (lab_patches or []):
        fp = dict(p)
        fp["mask"] = cv2.resize(p["mask"], (w_f, h_f), interpolation=cv2.INTER_NEAREST)
        full_pts.append(fp)
    result = _apply_color_full_res(base_fr, cs.inv_gray_full, cs.committed, full_pts, super_areas or [])
    return result, _committed_to_session_data(cs.committed)


# ===========================================================================
# Pin labeling modal
# ===========================================================================

def _current_edge_inv(state: "_EdgemapState") -> np.ndarray:
    """The edge map the user is looking at: the selected Take's, else the live
    working map.  Display resolution; inv_gray convention (0 = edge)."""
    if state.preview_take_idx is not None:
        take = next((t for t in state.takes if t.index == state.preview_take_idx), None)
        if take is not None:
            return take.display_inv_gray
    if state.inv_gray_cache is not None:
        return state.inv_gray_cache
    return compute_lab_edges(state.warped_display, *[sl.value for sl in state.sliders])


def _pin_id_from_index(n: int) -> str:
    """Map a zero-based sequence index to a pin ID string.
    0->A ... 25->Z, 26->A1 ... 51->Z1, 52->A2 ... etc."""
    letter = chr(ord("A") + (n % 26))
    cycle  = n // 26
    return letter if cycle == 0 else f"{letter}{cycle}"


def _pin_index_from_id(pin_id: str) -> int:
    """Inverse of _pin_id_from_index.  Returns -1 for an unparseable ID."""
    if not pin_id or not ("A" <= pin_id[0] <= "Z"):
        return -1
    rest = pin_id[1:]
    if rest and not rest.isdigit():
        return -1
    cycle = int(rest) if rest else 0
    return cycle * 26 + (ord(pin_id[0]) - ord("A"))


def _pin_next_id(pins: list) -> str:
    """Next unused letter: one past the highest ever assigned, retired pins included,
    so a retired letter is never handed to a different shape."""
    highest = max((_pin_index_from_id(str(p.get("id", ""))) for p in pins), default=-1)
    return _pin_id_from_index(highest + 1)


def _pin_text_box(p: dict, disp_w: int, disp_h: int) -> tuple[int, int, int, int, int, int]:
    """Return (px, py, tx, ty, tw, th): anchor point, text origin and text size."""
    px  = max(0, min(int(round(p["x_norm"] * disp_w)), disp_w - 1))
    py  = max(0, min(int(round(p["y_norm"] * disp_h)), disp_h - 1))
    (tw, th), _ = cv2.getTextSize(str(p["id"]), cv2.FONT_HERSHEY_SIMPLEX,
                                  float(p["font_scale"]), 1)
    return px, py, px - tw // 2, py + th // 2, tw, th


def _draw_pin_overlay(
    base_bgr: np.ndarray,
    pins: list,
    disp_w: int,
    disp_h: int,
    color_override: str | None = None,
    selected_id: str | None = None,
) -> np.ndarray:
    """Return a copy of base_bgr with all active (non-retired) pins rendered.
    Each pin label is centered on its stored normalized coordinate.
    color_override forces all pins to "black" or "white" regardless of stored color.
    selected_id draws an on-screen selection box; never pass it for saved output."""
    out = base_bgr.copy()
    for p in pins:
        if p.get("retired"):
            continue
        c   = color_override if color_override is not None else p["color"]
        bgr = (0, 0, 0) if c == "black" else (255, 255, 255)
        _px, _py, tx, ty, tw, th = _pin_text_box(p, disp_w, disp_h)
        cv2.putText(out, str(p["id"]), (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, float(p["font_scale"]), bgr, 1, cv2.LINE_AA)
        if selected_id is not None and p["id"] == selected_id:
            cv2.rectangle(out, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 6),
                          _PIN_HILITE, 2)
    return out


@dataclass
class _PinState:
    warped_display:   np.ndarray
    display_inv_gray: np.ndarray
    pins:             list
    out_dir:          Optional[Path] = None
    stem:             str  = ""
    assign_mode:      bool = False
    text_color:       str  = "black"      # style for NEW pins
    font_step_idx:    int  = _PIN_FONT_DEFAULT_IDX
    confirm_clear:    bool = False
    selected_id:      Optional[str] = None
    dragging:         bool = False
    drag_origin_x:    int  = 0            # window-x of the image panel the drag started on
    drag_offset:      tuple = (0.0, 0.0)  # pin anchor minus cursor, normalized
    sitting_ids:      list = field(default_factory=list)   # placed since window opened (in order)
    # Import picker
    picker_open:      bool = False
    picker_items:     list = field(default_factory=list)
    picker_page:      int  = 0
    picker_pending:   Optional[dict] = None   # chosen session awaiting replace-confirm
    picker_msg:       str  = ""
    done:             bool = False
    dirty:            bool = True
    ctrl_panel:       Optional[np.ndarray] = None
    center_panel:     Optional[np.ndarray] = None
    right_panel:      Optional[np.ndarray] = None


def _pin_by_id(ps: _PinState, pin_id: Optional[str]) -> Optional[dict]:
    if pin_id is None:
        return None
    return next((p for p in ps.pins if p["id"] == pin_id), None)


def _pin_font_idx(scale: float) -> int:
    """Index of the font step nearest *scale*."""
    return min(range(len(_PIN_FONT_STEPS)), key=lambda i: abs(_PIN_FONT_STEPS[i] - scale))


def _pin_retired(ps: _PinState) -> list:
    rets = [p for p in ps.pins if p.get("retired")]
    rets.sort(key=lambda p: _pin_index_from_id(str(p["id"])))
    return rets


def _pin_retired_slot(i: int) -> tuple[int, int]:
    """Centre of the i-th retired-letter button."""
    row, col = divmod(i, _PIN_RET_PER_ROW)
    x0 = (_PIN_CTRL_W - (_PIN_RET_PER_ROW - 1) * _PIN_RET_STEP_X) // 2
    return x0 + col * _PIN_RET_STEP_X, _PIN_Y_RET_ROW0 + row * _PIN_RET_STEP_Y


def _fit_text(text: str, max_w: int, scale: float) -> str:
    """Truncate *text* with '..' so it renders within *max_w* pixels."""
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] <= max_w:
        return text
    while text and cv2.getTextSize(text + "..", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_w:
        text = text[:-1]
    return text + ".."


def _draw_pin_picker_panel(ps: _PinState) -> np.ndarray:
    """Import picker: list of other sessions that have pins."""
    import datetime as _dt
    panel = np.full((_PIN_CTRL_H, _PIN_CTRL_W, 3), 28, dtype=np.uint8)
    cx    = _PIN_CTRL_W // 2
    cv2.putText(panel, "IMPORT PINS FROM", (cx - 78, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    if ps.picker_pending is not None:
        n = len(ps.pins)
        lines = [f"Replace {n} pin(s) here", "with pins from:",
                 _fit_text(ps.picker_pending["stem"], 260, 0.45)]
        for i, ln in enumerate(lines):
            (lw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(panel, ln, (cx - lw // 2, 90 + i * 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        _draw_button(panel, "CONFIRM REPLACE", cx, _PIN_Y_CONFIRM, (0, 30, 180), _PIN_BTN_W, _PIN_BTN_H)
        _draw_button(panel, "CANCEL", cx, _PIN_Y_CANCEL, (70, 70, 70), _PIN_BTN_W, _PIN_BTN_H)
        return panel

    items = ps.picker_items
    if not items:
        for i, ln in enumerate(("no other sessions with pins", "in this folder -- use BROWSE")):
            (lw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.putText(panel, ln, (cx - lw // 2, 80 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)
    start = ps.picker_page * _PIN_PICK_ROWS
    for i, it in enumerate(items[start:start + _PIN_PICK_ROWS]):
        cy = _PIN_PICK_Y0 + i * _PIN_PICK_STEP
        x0, x1 = cx - _PIN_PICK_W // 2, cx + _PIN_PICK_W // 2
        y0, y1 = cy - _PIN_PICK_H // 2, cy + _PIN_PICK_H // 2
        cv2.rectangle(panel, (x0, y0), (x1, y1), (55, 55, 55), -1)
        cv2.rectangle(panel, (x0, y0), (x1, y1), (150, 150, 150), 1)
        _help_add(panel, "SESSION", x0, y0, x1 + 1, y1 + 1, it["stem"])
        cv2.putText(panel, _fit_text(it["stem"], _PIN_PICK_W - 12, 0.45), (x0 + 6, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        date = _dt.datetime.fromtimestamp(it["mtime"]).strftime("%Y-%m-%d")
        sub  = f"{date}   {it['active']} pins"
        if it["retired"]:
            sub += f" (+{it['retired']} retired)"
        cv2.putText(panel, sub, (x0 + 6, cy + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 200, 160), 1, cv2.LINE_AA)

    n_pages = max(1, -(-len(items) // _PIN_PICK_ROWS))
    if n_pages > 1:
        pg = f"page {ps.picker_page + 1}/{n_pages}"
        (pw, _), _ = cv2.getTextSize(pg, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(panel, pg, (cx - pw // 2, _PIN_PAGE_Y - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1, cv2.LINE_AA)
        _draw_button(panel, "<", cx - _PIN_PAGE_DX, _PIN_PAGE_Y, (55, 55, 75), _PIN_PAGE_BTN_W, _PIN_PAGE_BTN_H)
        _draw_button(panel, ">", cx + _PIN_PAGE_DX, _PIN_PAGE_Y, (55, 55, 75), _PIN_PAGE_BTN_W, _PIN_PAGE_BTN_H)
    if ps.picker_msg:
        msg = _fit_text(ps.picker_msg, 270, 0.38)
        (mw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(panel, msg, (cx - mw // 2, _PIN_Y_BROWSE - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 220), 1, cv2.LINE_AA)
    _draw_button(panel, "BROWSE...", cx, _PIN_Y_BROWSE, (90, 70, 40), _PIN_BTN_W, _PIN_BTN_H)
    _draw_button(panel, "CANCEL", cx, _PIN_Y_DONE, (70, 70, 70), _PIN_BTN_W, _PIN_BTN_H)
    return panel


def _draw_pin_ctrl_panel(ps: _PinState) -> np.ndarray:
    """Build the pin labeling control panel."""
    if ps.picker_open:
        return _draw_pin_picker_panel(ps)

    panel = np.full((_PIN_CTRL_H, _PIN_CTRL_W, 3), 28, dtype=np.uint8)
    cx    = _PIN_CTRL_W // 2

    cv2.putText(panel, "PIN LABELS", (cx - 52, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    retired = _pin_retired(ps)
    n_act   = len(ps.pins) - len(retired)
    status  = f"pins: {n_act}   next: {_pin_next_id(ps.pins)}"
    (sw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    col = (80, 200, 80) if n_act > 0 else (80, 80, 80)
    cv2.putText(panel, status, (cx - sw // 2, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    sel = _pin_by_id(ps, ps.selected_id)
    if sel is not None:
        hint = f"selected: {sel['id']}   Del = remove"
        (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(panel, hint, (cx - hw // 2, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, _PIN_HILITE, 1, cv2.LINE_AA)

    assign_col = (30, 160, 30) if ps.assign_mode else (55, 55, 55)
    assign_lbl = "ASSIGN: ON " if ps.assign_mode else "ASSIGN: OFF"
    _draw_button(panel, assign_lbl, cx, _PIN_Y_ASSIGN, assign_col, _PIN_BTN_W, _PIN_BTN_H)
    if ps.assign_mode:
        cv2.putText(panel, "click image to place pin", (cx - 82, 122),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 160, 60), 1, cv2.LINE_AA)

    pop_col = (80, 60, 120) if ps.sitting_ids else (38, 38, 38)
    _draw_button(panel, "POP", cx, _PIN_Y_POP, pop_col, _PIN_BTN_W, _PIN_BTN_H)

    if ps.confirm_clear:
        _draw_button(panel, "CONFIRM CLEAR", cx, _PIN_Y_CLEAR, (0, 30, 180), _PIN_BTN_W, _PIN_BTN_H)
    else:
        clr_col = (55, 40, 100) if ps.pins else (38, 38, 38)
        _draw_button(panel, "CLEAR ALL", cx, _PIN_Y_CLEAR, clr_col, _PIN_BTN_W, _PIN_BTN_H)

    cv2.line(panel, (20, 230), (_PIN_CTRL_W - 20, 230), (60, 60, 60), 1)

    # Style controls reflect the selected pin, or the new-pin defaults
    cur_color = sel["color"] if sel is not None else ps.text_color
    cur_idx   = _pin_font_idx(float(sel["font_scale"])) if sel is not None else ps.font_step_idx
    bw_lbl = "TEXT: WHITE" if cur_color == "white" else "TEXT: BLACK"
    bw_col = (140, 140, 140) if cur_color == "white" else (30, 30, 30)
    _draw_button(panel, bw_lbl, cx, _PIN_Y_TEXT, bw_col, _PIN_BTN_W, _PIN_BTN_H)

    fs_lbl = f"font size  (pin {sel['id']})" if sel is not None else "font size  (new pins)"
    (flw, _), _ = cv2.getTextSize(fs_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    cv2.putText(panel, fs_lbl, (cx - flw // 2, 310),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                _PIN_HILITE if sel is not None else (130, 130, 130), 1, cv2.LINE_AA)
    _draw_button(panel, "-", cx - _PIN_FONT_DX, _PIN_Y_FONT, (55, 55, 75), _PIN_FONT_BTN_W, _PIN_FONT_BTN_H, help_key="FONT -")
    _draw_button(panel, "+", cx + _PIN_FONT_DX, _PIN_Y_FONT, (55, 55, 75), _PIN_FONT_BTN_W, _PIN_FONT_BTN_H, help_key="FONT +")
    scale_str = f"{_PIN_FONT_STEPS[cur_idx]:.1f}"
    (fsw, _), _ = cv2.getTextSize(scale_str, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(panel, scale_str, (cx - fsw // 2, _PIN_Y_FONT + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 80), 1, cv2.LINE_AA)

    cv2.line(panel, (20, 368), (_PIN_CTRL_W - 20, 368), (60, 60, 60), 1)

    # Retired pins -- click a letter to restore
    ret_lbl = "retired (click to restore)" if retired else "retired: none"
    (rw, _), _ = cv2.getTextSize(ret_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    cv2.putText(panel, ret_lbl, (cx - rw // 2, _PIN_Y_RET_LBL),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 130, 130), 1, cv2.LINE_AA)
    max_slots = _PIN_RET_PER_ROW * _PIN_RET_ROWS
    for i, p in enumerate(retired[:max_slots]):
        bx, by = _pin_retired_slot(i)
        _draw_button(panel, str(p["id"]), bx, by, (70, 55, 40), _PIN_RET_BTN_W, _PIN_RET_BTN_H,
                     help_key="RETIRED PIN")
    if len(retired) > max_slots:
        more = f"+{len(retired) - max_slots} more"
        cv2.putText(panel, more, (cx - 30, _PIN_Y_RET_ROW0 + _PIN_RET_ROWS * _PIN_RET_STEP_Y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 130, 130), 1, cv2.LINE_AA)

    cv2.line(panel, (20, 474), (_PIN_CTRL_W - 20, 474), (60, 60, 60), 1)

    _draw_button(panel, "IMPORT...", cx, _PIN_Y_IMPORT, (90, 70, 40), _PIN_BTN_W, _PIN_BTN_H)

    cv2.line(panel, (20, 536), (_PIN_CTRL_W - 20, 536), (60, 60, 60), 1)

    _draw_button(panel, "SAVE EDGE", cx, _PIN_Y_SAVE_E, (40, 80, 40), _PIN_BTN_W, _PIN_BTN_H)
    _draw_button(panel, "SAVE COLOR", cx, _PIN_Y_SAVE_C, (40, 80, 40), _PIN_BTN_W, _PIN_BTN_H)

    cv2.line(panel, (20, 644), (_PIN_CTRL_W - 20, 644), (60, 60, 60), 1)

    _draw_button(panel, "DONE", cx, _PIN_Y_DONE, (70, 70, 70), _PIN_BTN_W, _PIN_BTN_H)

    return panel


def _pin_render(ps: _PinState, disp_w: int, disp_h: int) -> None:
    """Rebuild all three display panels into ps.*_panel."""
    edge_bgr = np.full((disp_h, disp_w, 3), 255, dtype=np.uint8)
    edge_bgr[ps.display_inv_gray == 0] = 0
    ps.center_panel = _add_border(_draw_pin_overlay(edge_bgr, ps.pins, disp_w, disp_h,
                                                    color_override="black",
                                                    selected_id=ps.selected_id), _BORDER)
    ps.right_panel  = _add_border(_draw_pin_overlay(ps.warped_display, ps.pins, disp_w, disp_h,
                                                    selected_id=ps.selected_id), _BORDER)
    raw_ctrl = _draw_pin_ctrl_panel(ps)
    h = max(ps.center_panel.shape[0], raw_ctrl.shape[0])
    ps.ctrl_panel   = _pad_to_height(raw_ctrl, h)
    ps.center_panel = _pad_to_height(ps.center_panel, h)
    ps.right_panel  = _pad_to_height(ps.right_panel, h)
    ps.dirty        = False


def _pin_save_edge(ps: _PinState, out_dir: Path, stem: str, jpg_quality: int,
                   disp_w: int, disp_h: int) -> None:
    edge_bgr = np.full((disp_h, disp_w, 3), 255, dtype=np.uint8)
    edge_bgr[ps.display_inv_gray == 0] = 0
    out  = _draw_pin_overlay(edge_bgr, ps.pins, disp_w, disp_h, color_override="black")
    path = out_dir / f"{stem}_pins_edge.jpg"
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
    print(f"[INFO] Pin edge saved: {path.name}")


def _pin_save_color(ps: _PinState, out_dir: Path, stem: str, jpg_quality: int,
                    disp_w: int, disp_h: int) -> None:
    out  = _draw_pin_overlay(ps.warped_display, ps.pins, disp_w, disp_h)
    path = out_dir / f"{stem}_pins_color.jpg"
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
    print(f"[INFO] Pin color saved: {path.name}")


def _pin_hit(ps: _PinState, img_x: int, img_y: int, disp_w: int, disp_h: int) -> Optional[dict]:
    """Return the active pin whose label is under (or nearest within reach of) the cursor."""
    best, best_d = None, None
    for p in ps.pins:
        if p.get("retired"):
            continue
        px, py, _tx, _ty, tw, th = _pin_text_box(p, disp_w, disp_h)
        reach_x, reach_y = tw // 2 + 8, th // 2 + 8
        dx, dy = img_x - px, img_y - py
        if abs(dx) <= reach_x and abs(dy) <= reach_y:
            d = dx * dx + dy * dy
            if best_d is None or d < best_d:
                best, best_d = p, d
    return best


def _pin_delete_selected(ps: _PinState) -> None:
    """Delete key: a pin placed in this sitting is removed outright; a pin that
    already existed (earlier sitting or imported) is retired and hidden."""
    sel = _pin_by_id(ps, ps.selected_id)
    if sel is None:
        return
    if sel["id"] in ps.sitting_ids:
        ps.pins.remove(sel)
        ps.sitting_ids.remove(sel["id"])
    else:
        sel["retired"] = True
    ps.selected_id = None
    ps.dragging    = False
    ps.dirty       = True


def _pin_apply_import(ps: _PinState, item: dict) -> None:
    import copy
    ps.pins          = copy.deepcopy(list(item["pins"]))
    ps.sitting_ids   = []
    ps.selected_id   = None
    ps.picker_open   = False
    ps.picker_pending = None
    print(f"[INFO] Pins imported from {item['stem']}: "
          f"{item['active']} active, {item['retired']} retired")


def _pin_browse_session(start_dir: Optional[Path]) -> Optional[Path]:
    """Native file dialog for picking a *_session.json anywhere on disk."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        print("[WARN] tkinter unavailable -- cannot browse for sessions")
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)   # keep the dialog above the OpenCV window
    try:
        chosen = filedialog.askopenfilename(
            parent     = root,
            title      = "Import pins from session",
            initialdir = str(start_dir) if start_dir else None,
            filetypes  = [("paintscan session", "*_session.json"), ("JSON", "*.json")],
        )
    finally:
        root.destroy()
    return Path(chosen) if chosen else None


def _pin_choose(ps: _PinState, item: dict) -> None:
    """Import *item* now, or ask first if this image already has pins."""
    if ps.pins:
        ps.picker_pending = item
    else:
        _pin_apply_import(ps, item)


def _pin_picker_click(ps: _PinState, x: int, y: int) -> None:
    global _pin_last_browse_dir
    cx = _PIN_CTRL_W // 2
    if ps.picker_pending is not None:
        if _hit_button(x, y, cx, _PIN_Y_CONFIRM, _PIN_BTN_W, _PIN_BTN_H):
            _pin_apply_import(ps, ps.picker_pending)
        elif _hit_button(x, y, cx, _PIN_Y_CANCEL, _PIN_BTN_W, _PIN_BTN_H):
            ps.picker_pending = None
        return

    items   = ps.picker_items
    n_pages = max(1, -(-len(items) // _PIN_PICK_ROWS))
    if _hit_button(x, y, cx, _PIN_Y_DONE, _PIN_BTN_W, _PIN_BTN_H):
        ps.picker_open = False
        return
    if _hit_button(x, y, cx, _PIN_Y_BROWSE, _PIN_BTN_W, _PIN_BTN_H):
        from utils import pin_session_item
        start = _pin_last_browse_dir
        if start is None and ps.out_dir is not None:
            start = Path(ps.out_dir).resolve().parent   # phases usually live in sibling folders
        path = _pin_browse_session(start)
        if path is None:
            return
        _pin_last_browse_dir = path.parent
        item = pin_session_item(path)
        if item is None:
            ps.picker_msg = f"no pins in {path.name}"
            return
        ps.picker_msg = ""
        _pin_choose(ps, item)
        return
    if n_pages > 1:
        if _hit_button(x, y, cx - _PIN_PAGE_DX, _PIN_PAGE_Y, _PIN_PAGE_BTN_W, _PIN_PAGE_BTN_H):
            ps.picker_page = max(0, ps.picker_page - 1)
            return
        if _hit_button(x, y, cx + _PIN_PAGE_DX, _PIN_PAGE_Y, _PIN_PAGE_BTN_W, _PIN_PAGE_BTN_H):
            ps.picker_page = min(n_pages - 1, ps.picker_page + 1)
            return
    start = ps.picker_page * _PIN_PICK_ROWS
    for i, it in enumerate(items[start:start + _PIN_PICK_ROWS]):
        if _hit_button(x, y, cx, _PIN_PICK_Y0 + i * _PIN_PICK_STEP, _PIN_PICK_W, _PIN_PICK_H):
            _pin_choose(ps, it)
            return


def _run_pin_labels(
    state: _EdgemapState,
    out_dir: Path,
    stem: str,
    jpg_quality: int,
) -> None:
    """Open the Pin Labels modal window. Blocking; returns when user closes.
    Writes back to state.pins on exit."""
    import copy

    inv_gray = _current_edge_inv(state)

    dh, dw  = state.warped_display.shape[:2]
    panel_w = dw + 2 * _BORDER
    ctx     = {"panel_w": panel_w, "dw": dw, "dh": dh}

    ps = _PinState(
        warped_display   = state.warped_display,
        display_inv_gray = inv_gray,
        pins             = copy.deepcopy(list(state.pins)),
        out_dir          = out_dir,
        stem             = stem,
    )

    def _to_img(x: int, y: int, origin_x: int) -> tuple[int, int]:
        ix = max(0, min(x - origin_x - _BORDER, dw - 1))
        iy = max(0, min(y - _BORDER, dh - 1))
        return ix, iy

    def _ctrl_click(x: int, y: int) -> None:
        cx  = _PIN_CTRL_W // 2
        sel = _pin_by_id(ps, ps.selected_id)
        hit_clear = _hit_button(x, y, cx, _PIN_Y_CLEAR, _PIN_BTN_W, _PIN_BTN_H)
        if not hit_clear:
            ps.confirm_clear = False

        if _hit_button(x, y, cx, _PIN_Y_ASSIGN, _PIN_BTN_W, _PIN_BTN_H):
            ps.assign_mode = not ps.assign_mode
        elif _hit_button(x, y, cx, _PIN_Y_POP, _PIN_BTN_W, _PIN_BTN_H):
            # Undo the most recent placement from this sitting
            if ps.sitting_ids:
                last = ps.sitting_ids.pop()
                ps.pins = [p for p in ps.pins if p["id"] != last]
                if ps.selected_id == last:
                    ps.selected_id = None
        elif hit_clear:
            if ps.confirm_clear:
                ps.pins.clear()
                ps.sitting_ids.clear()
                ps.selected_id   = None
                ps.confirm_clear = False
            else:
                ps.confirm_clear = bool(ps.pins)
        elif _hit_button(x, y, cx, _PIN_Y_TEXT, _PIN_BTN_W, _PIN_BTN_H):
            if sel is not None:
                sel["color"] = "white" if sel["color"] == "black" else "black"
            else:
                ps.text_color = "white" if ps.text_color == "black" else "black"
        elif _hit_button(x, y, cx - _PIN_FONT_DX, _PIN_Y_FONT, _PIN_FONT_BTN_W, _PIN_FONT_BTN_H) or \
                _hit_button(x, y, cx + _PIN_FONT_DX, _PIN_Y_FONT, _PIN_FONT_BTN_W, _PIN_FONT_BTN_H):
            step = -1 if x < cx else 1
            if sel is not None:
                i = _pin_font_idx(float(sel["font_scale"]))
                i = max(0, min(len(_PIN_FONT_STEPS) - 1, i + step))
                sel["font_scale"] = _PIN_FONT_STEPS[i]
            else:
                ps.font_step_idx = max(0, min(len(_PIN_FONT_STEPS) - 1,
                                              ps.font_step_idx + step))
        elif _hit_button(x, y, cx, _PIN_Y_IMPORT, _PIN_BTN_W, _PIN_BTN_H):
            from utils import list_pin_sessions
            ps.picker_items   = list_pin_sessions(out_dir, exclude_stem=stem)
            ps.picker_page    = 0
            ps.picker_pending = None
            ps.picker_msg     = ""
            ps.picker_open    = True
            ps.dragging       = False
        elif _hit_button(x, y, cx, _PIN_Y_SAVE_E, _PIN_BTN_W, _PIN_BTN_H):
            _pin_save_edge(ps, out_dir, stem, jpg_quality, dw, dh)
        elif _hit_button(x, y, cx, _PIN_Y_SAVE_C, _PIN_BTN_W, _PIN_BTN_H):
            _pin_save_color(ps, out_dir, stem, jpg_quality, dw, dh)
        elif _hit_button(x, y, cx, _PIN_Y_DONE, _PIN_BTN_W, _PIN_BTN_H):
            ps.done = True
        else:
            # Retired-letter buttons: restore at last position
            retired = _pin_retired(ps)[:_PIN_RET_PER_ROW * _PIN_RET_ROWS]
            for i, p in enumerate(retired):
                bx, by = _pin_retired_slot(i)
                if _hit_button(x, y, bx, by, _PIN_RET_BTN_W, _PIN_RET_BTN_H):
                    p["retired"]   = False
                    ps.selected_id = p["id"]
                    break

    def _pin_mouse(event, x, y, flags, param):
        on_ctrl   = x < _PIN_CTRL_W
        on_center = _PIN_CTRL_W <= x < _PIN_CTRL_W + ctx["panel_w"]
        origin_x  = _PIN_CTRL_W if on_center else _PIN_CTRL_W + ctx["panel_w"]

        if event == cv2.EVENT_MOUSEMOVE:
            if ps.dragging:
                sel = _pin_by_id(ps, ps.selected_id)
                if sel is not None:
                    ix, iy = _to_img(x, y, ps.drag_origin_x)
                    sel["x_norm"] = round(min(max(ix / dw + ps.drag_offset[0], 0.0), 1.0), 6)
                    sel["y_norm"] = round(min(max(iy / dh + ps.drag_offset[1], 0.0), 1.0), 6)
                    ps.dirty = True
            return

        if event == cv2.EVENT_LBUTTONUP:
            if ps.dragging:
                ps.dragging = False
                ps.dirty    = True
            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if on_ctrl:
            if ps.picker_open:
                _pin_picker_click(ps, x, y)
            else:
                _ctrl_click(x, y)
            ps.dirty = True
            return

        if ps.picker_open:
            return

        ps.confirm_clear = False
        ix, iy = _to_img(x, y, origin_x)

        hit = _pin_hit(ps, ix, iy, dw, dh)
        if hit is not None:
            ps.selected_id   = hit["id"]
            ps.dragging      = True
            ps.drag_origin_x = origin_x
            ps.drag_offset   = (hit["x_norm"] - ix / dw, hit["y_norm"] - iy / dh)
        elif ps.assign_mode:
            pin_id = _pin_next_id(ps.pins)
            ps.pins.append({
                "id":         pin_id,
                "x_norm":     round(ix / dw, 6),
                "y_norm":     round(iy / dh, 6),
                "color":      ps.text_color,
                "font_scale": _PIN_FONT_STEPS[ps.font_step_idx],
                "retired":    False,
            })
            ps.sitting_ids.append(pin_id)
            ps.selected_id = None
        else:
            ps.selected_id = None
        ps.dirty = True

    view = cvview.View(_PIN_WINDOW, _pin_mouse, help_section="pins",
                       role=cvview.DIALOG)

    try:
        while not ps.done:
            if ps.dirty:
                _pin_render(ps, dw, dh)
            frame, regions = _compose("pins", [[ps.ctrl_panel, ps.center_panel, ps.right_panel]])
            view.show(frame, regions)
            key_ex = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(_PIN_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key_ex == -1:
                continue
            if key_ex in _KEY_DELETE or key_ex == _KEY_BACKSPACE:
                if not ps.picker_open:
                    _pin_delete_selected(ps)
                continue
            key = key_ex & 0xFF
            if view.handle_key(key):
                continue
            if key == 27 and ps.picker_open:
                ps.picker_open    = False
                ps.picker_pending = None
                ps.dirty          = True
                continue
            if key == 27 or key in (ord("q"), ord("Q")):
                break
    finally:
        try:
            cv2.destroyWindow(_PIN_WINDOW)
        except Exception:
            pass

    state.pins = ps.pins


# ===========================================================================
# Print Preview modal
# ===========================================================================


_PP_WINDOW     = "paintscan - print preview  (S=save  Esc=close)"
_PP_CTRL_W     = _lay("preview", "ctrl_w")
_PP_DISP_H     = _lay("preview", "disp_h")   # target display height for centre and right panels

_PP_GRAY_SLIDER_Y  = _lay("preview", "gray_slider_y")    # brightness
_PP_GAMMA_SLIDER_Y = _lay("preview", "gamma_slider_y")   # shadow lift (gamma)
_PP_FLOOR_SLIDER_Y = _lay("preview", "floor_slider_y")   # dark floor
_PP_THICK_SLIDER_Y = _lay("preview", "thick_slider_y")   # line thickness
_PP_BORDER_BTN_CY  = _lay("preview", "border_btn_cy")
_PP_GRAY_BTN_CY    = _lay("preview", "gray_btn_cy")
_PP_OVL_BTN_CY     = _lay("preview", "ovl_btn_cy")
_PP_SAVE_BTN_CY    = _lay("preview", "save_btn_cy")
_PP_CLOSE_BTN_CY   = _lay("preview", "close_btn_cy")
_PP_BTN_W, _PP_BTN_H = _lay("preview", "btn_w"), _lay("preview", "btn_h")

_PP_SLIDER_X0 = _lay("preview", "slider_inset")
_PP_SLIDER_X1 = _PP_CTRL_W - _PP_SLIDER_X0


@dataclass
class _PPState:
    display_inv_gray: np.ndarray   # editor-res inv_gray — for center panel display (no thickening)
    edges_full:       np.ndarray   # full-res edges — for save-time thickening only
    gray_disp:        np.ndarray   # editor-res BGR gray painting — for right panel display
    gray_full:        np.ndarray   # full-res BGR gray painting — for save
    take_idx:         int
    brightness:       int  = 100   # 50–200, alpha = brightness/100
    gamma:            int  = 100   # 40–100; internal gamma = gamma/100 (1.0=off, 0.4=max lift)
    dark_floor:       int  = 0     # 0–128; output pixels clipped up to this floor
    thickness:        int  = 0
    overlay_on:       bool = False
    save_target:      str  = "border"   # "border" | "gray"
    done:             bool = False
    dirty:            bool = True
    ctrl_panel:       Optional[np.ndarray] = None
    center_panel:     Optional[np.ndarray] = None
    right_panel:      Optional[np.ndarray] = None


def _make_border_print(inv_gray: np.ndarray, dil_px: int) -> np.ndarray:
    """Apply dil_px-pixel dilation to inv_gray; return BGR black-on-white.
    Called for center panel display (on display_inv_gray) and at save time
    (on edges_full with dil_px scaled to full resolution)."""
    out = np.full((*inv_gray.shape, 3), 255, dtype=np.uint8)
    if dil_px > 0:
        if dil_px == 1:
            kernel = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=np.uint8)  # cross: gentler first step
        else:
            kernel = np.ones((dil_px * 2 + 1, dil_px * 2 + 1), np.uint8)
        edge_mask  = cv2.bitwise_not(inv_gray)
        thick_mask = cv2.dilate(edge_mask, kernel, iterations=1)
        out[thick_mask > 0] = 0
    else:
        out[inv_gray == 0] = 0
    return out


def _pp_render(ps: _PPState, disp_w: int, disp_h: int) -> None:
    """Rebuild all three display panels into ps.*_panel."""
    ih, iw = ps.display_inv_gray.shape[:2]

    # --- Centre: render at native display resolution — identical to Lab panel ---
    center_bgr = _make_border_print(ps.display_inv_gray, ps.thickness)
    ps.center_panel = center_bgr

    # --- Right: gray painting + optional overlay (same thickening as centre) ---
    # --- Right: resize gray painting to match display_inv_gray native dims ---
    alpha  = ps.brightness / 100.0
    gray_b = cv2.convertScaleAbs(
        cv2.resize(ps.gray_disp, (disp_w, disp_h), interpolation=cv2.INTER_AREA),
        alpha=alpha, beta=0)
    if ps.gamma < 100:
        g   = ps.gamma / 100.0
        lut = np.array([int(((i / 255.0) ** g) * 255 + 0.5) for i in range(256)],
                       dtype=np.uint8)
        gray_b = cv2.LUT(gray_b, lut)
    if ps.dark_floor > 0:
        np.clip(gray_b, ps.dark_floor, 255, out=gray_b)
    if ps.overlay_on:
        border_ovl = _make_border_print(ps.display_inv_gray, ps.thickness)
        gray_b[np.all(border_ovl == 0, axis=2)] = 0
    ps.right_panel = gray_b

    # --- Left: controls ---
    ctrl = np.full((disp_h, _PP_CTRL_W, 3), 28, dtype=np.uint8)

    cv2.rectangle(ctrl, (0, 0), (_PP_CTRL_W, 28), (50, 40, 80), -1)
    cv2.putText(ctrl, f"PRINT PREVIEW  T{ps.take_idx}",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255,255,255), 1, cv2.LINE_AA)

    cv2.putText(ctrl, "Gray brightness", (10, _PP_GRAY_SLIDER_Y - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,160,160), 1, cv2.LINE_AA)
    cv2.line(ctrl, (_PP_SLIDER_X0, _PP_GRAY_SLIDER_Y),
             (_PP_SLIDER_X1, _PP_GRAY_SLIDER_Y), (80,80,80), 2)
    hx = _PP_SLIDER_X0 + int((ps.brightness - 50) / 150 * (_PP_SLIDER_X1 - _PP_SLIDER_X0))
    cv2.circle(ctrl, (hx, _PP_GRAY_SLIDER_Y), 9, (180,180,180), -1)
    cv2.circle(ctrl, (hx, _PP_GRAY_SLIDER_Y), 10, (220,220,220), 1)
    cv2.putText(ctrl, f"{ps.brightness}%", (_PP_SLIDER_X0, _PP_GRAY_SLIDER_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120,120,120), 1, cv2.LINE_AA)

    # --- Shadow lift (gamma) slider ---
    cv2.putText(ctrl, "Shadow lift", (10, _PP_GAMMA_SLIDER_Y - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,200,160), 1, cv2.LINE_AA)
    cv2.line(ctrl, (_PP_SLIDER_X0, _PP_GAMMA_SLIDER_Y),
             (_PP_SLIDER_X1, _PP_GAMMA_SLIDER_Y), (80,80,80), 2)
    gx       = _PP_SLIDER_X0 + int((100 - ps.gamma) / 60 * (_PP_SLIDER_X1 - _PP_SLIDER_X0))
    cv2.circle(ctrl, (gx, _PP_GAMMA_SLIDER_Y), 9, (130,190,130), -1)
    cv2.circle(ctrl, (gx, _PP_GAMMA_SLIDER_Y), 10, (180,230,180), 1)
    lift_pct = int(round((100 - ps.gamma) / 60 * 100))
    cv2.putText(ctrl, f"{lift_pct}%", (_PP_SLIDER_X0, _PP_GAMMA_SLIDER_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100,150,100), 1, cv2.LINE_AA)

    # --- Dark floor slider ---
    cv2.putText(ctrl, "Dark floor", (10, _PP_FLOOR_SLIDER_Y - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,160,210), 1, cv2.LINE_AA)
    cv2.line(ctrl, (_PP_SLIDER_X0, _PP_FLOOR_SLIDER_Y),
             (_PP_SLIDER_X1, _PP_FLOOR_SLIDER_Y), (80,80,80), 2)
    dfx = _PP_SLIDER_X0 + int(ps.dark_floor / 128 * (_PP_SLIDER_X1 - _PP_SLIDER_X0))
    cv2.circle(ctrl, (dfx, _PP_FLOOR_SLIDER_Y), 9, (130,130,200), -1)
    cv2.circle(ctrl, (dfx, _PP_FLOOR_SLIDER_Y), 10, (180,180,230), 1)
    cv2.putText(ctrl, f"{ps.dark_floor}", (_PP_SLIDER_X0, _PP_FLOOR_SLIDER_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100,100,160), 1, cv2.LINE_AA)

    # --- Line thickness slider ---
    cv2.putText(ctrl, "Line thickness", (10, _PP_THICK_SLIDER_Y - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,160,160), 1, cv2.LINE_AA)
    cv2.line(ctrl, (_PP_SLIDER_X0, _PP_THICK_SLIDER_Y),
             (_PP_SLIDER_X1, _PP_THICK_SLIDER_Y), (80,80,80), 2)
    thx = _PP_SLIDER_X0 + int(ps.thickness / 8 * (_PP_SLIDER_X1 - _PP_SLIDER_X0))
    cv2.circle(ctrl, (thx, _PP_THICK_SLIDER_Y), 9, (160,160,200), -1)
    cv2.circle(ctrl, (thx, _PP_THICK_SLIDER_Y), 10, (220,220,220), 1)
    cv2.putText(ctrl, f"{ps.thickness}px", (_PP_SLIDER_X0, _PP_THICK_SLIDER_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120,120,120), 1, cv2.LINE_AA)

    for _lbl, _sy in (("Gray brightness", _PP_GRAY_SLIDER_Y), ("Shadow lift", _PP_GAMMA_SLIDER_Y),
                      ("Dark floor", _PP_FLOOR_SLIDER_Y), ("Line thickness", _PP_THICK_SLIDER_Y)):
        _help_add(ctrl, _lbl, 6, _sy - 30, _PP_CTRL_W - 6, _sy + 22)

    cv2.line(ctrl, (10, _PP_THICK_SLIDER_Y + 30), (_PP_CTRL_W-10, _PP_THICK_SLIDER_Y + 30),
             (55,55,55), 1)
    cv2.putText(ctrl, "Save target:", (10, _PP_THICK_SLIDER_Y + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120,120,120), 1, cv2.LINE_AA)

    b_col = (35,130,35) if ps.save_target == "border" else (55,55,55)
    g_col = (35,130,35) if ps.save_target == "gray"   else (55,55,55)
    o_col = (0,140,200) if ps.overlay_on               else (55,55,55)
    _draw_button(ctrl, "BORDER",  _PP_CTRL_W//2, _PP_BORDER_BTN_CY, b_col, _PP_BTN_W, _PP_BTN_H)
    _draw_button(ctrl, "GRAY",    _PP_CTRL_W//2, _PP_GRAY_BTN_CY,   g_col, _PP_BTN_W, _PP_BTN_H)
    _draw_button(ctrl, "OVERLAY", _PP_CTRL_W//2, _PP_OVL_BTN_CY,   o_col, _PP_BTN_W, _PP_BTN_H)

    if ps.overlay_on and ps.save_target == "gray":
        hint = "Overlay applied on save"
        (hw,_),_ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        cv2.putText(ctrl, hint, (_PP_CTRL_W//2-hw//2, _PP_OVL_BTN_CY+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0,170,230), 1, cv2.LINE_AA)

    cv2.line(ctrl, (10, _PP_SAVE_BTN_CY-20), (_PP_CTRL_W-10, _PP_SAVE_BTN_CY-20), (55,55,55), 1)
    _draw_button(ctrl, "SAVE",  _PP_CTRL_W//2, _PP_SAVE_BTN_CY,  (0, 100, 180), _PP_BTN_W, _PP_BTN_H)
    _draw_button(ctrl, "CLOSE", _PP_CTRL_W//2, _PP_CLOSE_BTN_CY, (70,  70,  70), _PP_BTN_W, _PP_BTN_H)

    ps.ctrl_panel = ctrl
    ps.dirty      = False


def _pp_save(ps: _PPState, out_dir: Path, stem: str, jpg_quality: int) -> None:
    """Save using display_inv_gray — WYSIWYG match to what is shown on screen."""
    alpha  = ps.brightness / 100.0
    gray_b = cv2.convertScaleAbs(ps.gray_disp, alpha=alpha, beta=0)
    if ps.gamma < 100:
        g   = ps.gamma / 100.0
        lut = np.array([int(((i / 255.0) ** g) * 255 + 0.5) for i in range(256)],
                       dtype=np.uint8)
        gray_b = cv2.LUT(gray_b, lut)
    if ps.dark_floor > 0:
        np.clip(gray_b, ps.dark_floor, 255, out=gray_b)

    if ps.save_target == "border":
        border_bgr = _make_border_print(ps.display_inv_gray, ps.thickness)
        path = out_dir / f"{stem}_print_border_T{ps.take_idx}.png"
        cv2.imwrite(str(path), border_bgr)
        print(f"[INFO] Print border saved: {path.name}")

    elif ps.save_target == "gray":
        if ps.overlay_on:
            border_ovl = _make_border_print(ps.display_inv_gray, ps.thickness)
            gray_b[np.all(border_ovl == 0, axis=2)] = 0
            path = out_dir / f"{stem}_print_overlay_T{ps.take_idx}.png"
            cv2.imwrite(str(path), gray_b)
            print(f"[INFO] Print overlay saved: {path.name}")
        else:
            path = out_dir / f"{stem}_print_gray_T{ps.take_idx}.jpg"
            cv2.imwrite(str(path), gray_b, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
            print(f"[INFO] Print gray saved: {path.name}")


def _run_print_preview(
    state: _EdgemapState,
    out_dir: Path,
    stem: str,
    jpg_quality: int,
) -> None:
    """Open the Print Preview modal window.  Blocking; returns when user closes."""
    take_entry = next(
        (t for t in state.takes if t.index == state.print_preview_take_idx), None
    )
    if take_entry is None:
        print("[WARN] Print preview: Take not found.")
        return

    # T0 loaded from a prior session has edges_full=None — recompute from thresholds.
    edges_full = take_entry.edges_full
    if edges_full is None:
        print(f"[INFO] Print preview: recomputing full-res edges for T{take_entry.index}...")
        edges_full = compute_lab_edges(state.warped_full, *take_entry.global_thresholds)

    # Painting source: selected color version from disk, or master
    painting_full = state.warped_full.copy()
    if state.preview_color_ver_id is not None:
        cv_path = out_dir / f"{stem}_color_v{state.preview_color_ver_id}.jpg"
        if cv_path.exists():
            loaded = cv2.imread(str(cv_path))
            if loaded is not None:
                painting_full = loaded

    gray_full = cv2.cvtColor(
        cv2.cvtColor(painting_full, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    # Display-res gray painting scaled to match display_inv_gray dimensions
    dh, dw    = take_entry.display_inv_gray.shape[:2]
    paint_d   = cv2.resize(painting_full, (dw, dh), interpolation=cv2.INTER_AREA)
    gray_disp = cv2.cvtColor(
        cv2.cvtColor(paint_d, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    ps = _PPState(
        display_inv_gray = take_entry.display_inv_gray,
        edges_full       = edges_full,
        gray_disp        = gray_disp,
        gray_full        = gray_full,
        take_idx         = take_entry.index,
    )

    ih, iw = take_entry.display_inv_gray.shape[:2]
    disp_h  = ih   # use native display resolution — no resize, no line loss
    disp_w  = iw

    drag = [False]   # mutable container so nested _pp_mouse can mutate it

    def _hit_pp(mx, my, cx, cy, w=_PP_BTN_W, h=_PP_BTN_H) -> bool:
        return abs(mx - cx) <= w // 2 and abs(my - cy) <= h // 2

    def _pp_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if mx < _PP_CTRL_W:
                if abs(my - _PP_GRAY_SLIDER_Y) <= 14 and _PP_SLIDER_X0 <= mx <= _PP_SLIDER_X1:
                    drag[0] = (1, 'brightness')
                    ratio = (mx - _PP_SLIDER_X0) / max(1, _PP_SLIDER_X1 - _PP_SLIDER_X0)
                    ps.brightness = int(round(50 + ratio * 150))
                    ps.dirty = True
                elif abs(my - _PP_GAMMA_SLIDER_Y) <= 14 and _PP_SLIDER_X0 <= mx <= _PP_SLIDER_X1:
                    drag[0] = (1, 'gamma')
                    ratio = (mx - _PP_SLIDER_X0) / max(1, _PP_SLIDER_X1 - _PP_SLIDER_X0)
                    ps.gamma = int(round(100 - ratio * 60))
                    ps.dirty = True
                elif abs(my - _PP_FLOOR_SLIDER_Y) <= 14 and _PP_SLIDER_X0 <= mx <= _PP_SLIDER_X1:
                    drag[0] = (1, 'dark_floor')
                    ratio = (mx - _PP_SLIDER_X0) / max(1, _PP_SLIDER_X1 - _PP_SLIDER_X0)
                    ps.dark_floor = int(round(ratio * 128))
                    ps.dirty = True
                elif abs(my - _PP_THICK_SLIDER_Y) <= 14 and _PP_SLIDER_X0 <= mx <= _PP_SLIDER_X1:
                    drag[0] = (1, 'thickness')
                    ratio = (mx - _PP_SLIDER_X0) / max(1, _PP_SLIDER_X1 - _PP_SLIDER_X0)
                    ps.thickness = int(round(ratio * 8))
                    ps.dirty = True
                elif _hit_pp(mx, my, _PP_CTRL_W//2, _PP_BORDER_BTN_CY):
                    ps.save_target = "border"; ps.dirty = True
                elif _hit_pp(mx, my, _PP_CTRL_W//2, _PP_GRAY_BTN_CY):
                    ps.save_target = "gray";   ps.dirty = True
                elif _hit_pp(mx, my, _PP_CTRL_W//2, _PP_OVL_BTN_CY):
                    ps.overlay_on = not ps.overlay_on; ps.dirty = True
                elif _hit_pp(mx, my, _PP_CTRL_W//2, _PP_SAVE_BTN_CY):
                    _pp_save(ps, out_dir, stem, jpg_quality)
                elif _hit_pp(mx, my, _PP_CTRL_W//2, _PP_CLOSE_BTN_CY):
                    ps.done = True
        elif event == cv2.EVENT_MOUSEMOVE:
            if drag[0] and _PP_SLIDER_X0 <= mx <= _PP_SLIDER_X1:
                ratio = (mx - _PP_SLIDER_X0) / max(1, _PP_SLIDER_X1 - _PP_SLIDER_X0)
                name  = drag[0][1]
                if name == 'brightness':
                    ps.brightness = int(round(50 + ratio * 150))
                elif name == 'gamma':
                    ps.gamma      = int(round(100 - ratio * 60))
                elif name == 'dark_floor':
                    ps.dark_floor = int(round(ratio * 128))
                else:
                    ps.thickness  = int(round(ratio * 8))
                ps.dirty = True
        elif event == cv2.EVENT_LBUTTONUP:
            drag[0] = False

    view = cvview.View(_PP_WINDOW, _pp_mouse, help_section="preview",
                       role=cvview.DIALOG)

    try:
        while not ps.done:
            if ps.dirty:
                _pp_render(ps, disp_w, disp_h)
            frame, regions = _compose("preview", [[ps.ctrl_panel, ps.center_panel, ps.right_panel]])
            view.show(frame, regions)
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(_PP_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if view.handle_key(key):
                continue
            if key == 27 or key in (ord("q"), ord("Q")):
                break
            elif key in (ord("s"), ord("S")):
                _pp_save(ps, out_dir, stem, jpg_quality)
    finally:
        try:
            cv2.destroyWindow(_PP_WINDOW)
        except Exception:
            pass

# ===========================================================================
# Shape export dialog  (points list)
# ===========================================================================

_EX_WINDOW = "paintscan - shape export  (M=mode  E=export  R=regen  +/-=zoom  F=fit  Esc=close)"

# Two modes share the window, the vertex editor and the writer:
#   "region" -- paintings: click inside an area of the Lab edge map; its
#               outline becomes a closed ring.
#   "sketch" -- pencil drawings: ink is thinned to centreline chains which
#               the user joins into a ring.
_EX_MODES      = ("region", "sketch")
_ex_last_mode  = "region"          # remembered across export windows

# Region mode fills an area one of two ways:
#   "colour" -- the full-size painting: every connected pixel close to the
#               clicked colour (a magic wand).  Keeps thin parts and sharp
#               corners; best for flat colour.
#   "lines"  -- the Lab edge map: everything the edge lines enclose.  For
#               shaded or textured areas where colour alone leaks.
_EX_FILLS      = ("colour", "lines")
_ex_last_fill  = "colour"          # remembered across export windows
_EX_FILL_LABEL = {"colour": "BY COLOUR", "lines": "BY LINES"}
_EX_FILL_CX    = {"colour": 115, "lines": 225}
_EX_FILL_W, _EX_FILL_H = 100, 26
_EX_TAB_W, _EX_TAB_H = _lay("export", "tab_w"), _lay("export", "tab_h")
_EX_TAB_CY     = _lay("export", "tab_cy")
_EX_TAB_CX     = {"region": _lay("export", "tab_region_cx"), "sketch": _lay("export", "tab_sketch_cx")}

_EX_CTRL_W   = _lay("export", "ctrl_w")
_EX_CTRL_TOP = _lay("export", "ctrl_top")
_EX_DISP_H   = _lay("export", "disp_h")   # fixed target panel height, as print preview does
_EX_BAND_H   = _lay("export", "band_h")
_EX_HANDLE_R = _lay("export", "handle_r")

# Slider order must match _EX_SLIDER_DEFS
_EX_SLIDER_DEFS = [
    ("DARKNESS",  points.DARKNESS_MIN,  points.DARKNESS_MAX,  points.DARKNESS_DEFAULT,  (120, 200, 255)),
    ("EPS /1000", points.EPS_MIN,       points.EPS_MAX,       points.EPS_DEFAULT,       (120, 255, 160)),
    ("MINPX",     points.MINPX_MIN,     points.MINPX_MAX,     points.MINPX_DEFAULT,     (255, 180, 120)),
    ("MIN CHAIN", points.MIN_CHAIN_MIN, points.MIN_CHAIN_MAX, points.MIN_CHAIN_DEFAULT, (200, 160, 255)),
    ("PRUNE",     points.PRUNE_MIN,     points.PRUNE_MAX,     points.PRUNE_DEFAULT,     (255, 220, 120)),
]

# Region-mode sliders, one set per fill.  LINES: SEAL bridges gaps in the
# edge lines so the fill does not leak; SMOOTH rounds off the nicks and pixel
# steps of the fill (edge-map px); SIMPLIFY is the outline tolerance in half
# display pixels.  COLOUR: TOLERANCE is the Lab distance from the clicked
# colour; SIMPLIFY is the outline tolerance in full-image px.
_EX_REGION_SLIDER_DEFS = [
    ("SEAL px",       _SEAL_MIN,             _SEAL_MAX,             _SEAL_DEFAULT,            (120, 200, 255)),
    ("SMOOTH px",     points.SMOOTH_MIN,     points.SMOOTH_MAX,     points.SMOOTH_DEFAULT,    (255, 180, 120)),
    ("SIMPLIFY x0.5", points.SIMPLIFY_MIN,   points.SIMPLIFY_MAX,   points.SIMPLIFY_DEFAULT,  (120, 255, 160)),
]
_EX_COLOUR_SLIDER_DEFS = [
    ("TOLERANCE",   points.COLOUR_TOL_MIN,  points.COLOUR_TOL_MAX,  points.COLOUR_TOL_DEFAULT,  (120, 200, 255)),
    ("SIMPLIFY px", points.SIMPLIFY_PX_MIN, points.SIMPLIFY_PX_MAX, points.SIMPLIFY_PX_DEFAULT, (120, 255, 160)),
]
_EX_FILL_HINTS = {
    "colour": ["TOLERANCE: how far a colour may stray",
               "  from the clicked one; raise it to",
               "  take in shading, lower it if it leaks",
               "SIMPLIFY: painting px; higher = fewer"],
    "lines":  ["SEAL: closes gaps; raise if fill leaks",
               "SMOOTH: rounds off nicks and steps",
               "SIMPLIFY: higher = fewer vertices"],
}
_EX_FILL_CY    = _lay("export", "ctrl_top") + 24   # fill toggle, in the first slider band

# Zoomed view of the work panel
_EX_ZOOMS      = (1, 2, 3, 4, 6, 8)   # times the fit view; 1 = fit
_EX_BANNER_H   = 24
_EX_SBAR       = 10                   # scroll bar thickness, panel px
_EX_NAV_COL    = (0, 220, 255)        # view box on the right panel
_EX_ZOOM_HELP  = {"-": "ZOOM -", "+": "ZOOM +", "FIT": "FIT"}
_EX_FILL_COL   = (120, 230, 140)   # region tint on the edge map (BGR)
_EX_LEAK_FRAC  = 0.60              # fill larger than this -> warn about a leak
_EX_PIN_REACH  = 40                # display px: pin outside a ring still names it

_EX_BTN_W, _EX_BTN_H = _lay("export", "btn_w"), _lay("export", "btn_h")
_EX_BTN_CX     = _EX_CTRL_W // 2
_EX_REGEN_CY   = _EX_CTRL_TOP + 5 * _EX_BAND_H + 26
_EX_EXPORT_CY  = _EX_REGEN_CY + 40
_EX_CLOSE_CY   = _EX_EXPORT_CY + 40
_EX_STATUS_Y   = _EX_CLOSE_CY + 40
_EX_TOTAL_H    = _EX_STATUS_Y + 190

_EX_VERTEX_R   = 5      # drawn radius
_EX_HIT_R      = 11     # vertex click tolerance
_EX_SEG_HIT_R  = 8      # segment click tolerance (insert vertex)
_EX_DRAG_SLOP  = 4      # px of movement before a press becomes a drag
_EX_CHAIN_COLS = [
    (0, 140, 255), (0, 190,  60), (200,  60, 200), (230, 160,   0),
    (60,  60, 230), (0, 200, 200), (140,  90,   0), (90,   0, 160),
    (0,  90, 190), (170, 170,   0), (80, 200, 120), (200, 100,  80),
]
_EX_END_COL    = (0, 0, 255)      # open-end ring
_EX_ARM_COL    = (0, 255, 255)    # armed end
_EX_CLOSED_COL = (40, 220, 40)    # closed ring


def _ex_panel_size(image: np.ndarray) -> tuple[int, int]:
    """Panel size for the export window.

    Uses a fixed target height rather than filling the screen, so a tall
    portrait sketch does not produce a 990px window.
    """
    ih, iw  = image.shape[:2]
    sw, _sh = _get_screen_size()
    avail_w = (sw - _EX_CTRL_W - _BORDER * 6) // 2
    scale   = min(avail_w / max(iw, 1), _EX_DISP_H / max(ih, 1))
    return max(1, int(iw * scale)), max(1, int(ih * scale))


@dataclass
class _ExportState:
    warped_full:    np.ndarray
    warped_display: np.ndarray
    flat:           np.ndarray               # flattened display-res grayscale
    rx:             float                    # display -> full scale
    ry:             float
    sliders:        list = field(default_factory=list)
    chains:         list = field(default_factory=list)   # [{pts: float32 (N,2) full-image px, closed}]
    drag_idx:       Optional[int] = None     # slider being dragged
    vdrag:          Optional[tuple] = None   # (chain_idx, vertex_idx) being dragged
    armed_end:      Optional[tuple] = None   # (chain_idx, 0 or -1)
    press_pos:      Optional[tuple] = None   # display coords of last L-press
    press_end:      Optional[tuple] = None   # end under the press, if any
    moved:          bool = False             # press has become a drag
    edited:         bool = False             # any manual edit yet -> EPS locked
    export_requested: bool = False
    pending_eps:    Optional[int] = None     # EPS moved while locked
    status:         str  = ""
    status_col:     tuple = (200, 200, 200)
    done:           bool = False
    dirty:          bool = True
    ctrl_panel:     Optional[np.ndarray] = None
    work_panel:     Optional[np.ndarray] = None
    ink_panel:      Optional[np.ndarray] = None

    # Mode.  The inactive mode's (chains, edited, pending_eps) wait in stash.
    mode:           str  = "region"
    stash:          dict = field(default_factory=dict)

    # Region mode.  The edge map is kept at its own (edge-map window)
    # resolution so its one-pixel lines are never resampled before filling.
    fill:           str  = "colour"              # "colour" (the painting) or "lines" (the edge map)
    edge_inv:       Optional[np.ndarray] = None  # 255 = background, 0 = edge
    edge_disp:      Optional[np.ndarray] = None  # edge map resampled to display, BGR
    edge_bgr:       Optional[np.ndarray] = None  # edge map at its own size, BGR (zoomed view)
    lab_full:       Optional[np.ndarray] = None  # full-size painting prepared for the colour fill
    pins:           list = field(default_factory=list)
    rsliders:       list = field(default_factory=list)   # LINES fill
    csliders:       list = field(default_factory=list)   # COLOUR fill
    seeds:          list = field(default_factory=list)   # [(x, y)] in full-image px
    region_mask:    Optional[np.ndarray] = None          # 255 = inside; edge-map px (lines) or full px (colour)

    # Zoomed view of the work panel.  Outline points are in full-image px;
    # the panel shows the image at `zoom` times the fit size, its top-left at
    # `pan` px of that zoomed image.  zoom 1 is the fit view, pan (0, 0).
    zoom:           int  = 1
    pan:            list = field(default_factory=lambda: [0, 0])
    view_cache:     dict = field(default_factory=dict)
    sbar_drag:      Optional[tuple] = None   # (axis, grab offset) while dragging a scroll bar
    nav_drag:       bool = False             # dragging the view box on the right panel

    def val(self, i: int) -> int:
        return self.sliders[i].value


def _ex_sliders(es: _ExportState) -> list:
    if es.mode != "region":
        return es.sliders
    return es.csliders if es.fill == "colour" else es.rsliders


def _ex_slider_ty(es: _ExportState, i: int) -> int:
    """Track y of slider *i*.  In region mode the first band holds the fill toggle."""
    band = i + (1 if es.mode == "region" else 0)
    return _EX_CTRL_TOP + band * _EX_BAND_H + 34


def _ex_set_fill(es: _ExportState, fill: str) -> None:
    """Switch the region fill and re-fill the same clicks the other way."""
    global _ex_last_fill
    if fill == es.fill or fill not in _EX_FILLS:
        return
    es.fill = _ex_last_fill = fill
    es.drag_idx = None
    _ex_region_regen(es)


# ---------------------------------------------------------------------------
# Zoomed view
# ---------------------------------------------------------------------------

def _ex_disp_size(es: _ExportState) -> tuple[int, int]:
    dh, dw = es.warped_display.shape[:2]
    return dw, dh


def _ex_to_screen(es: _ExportState, pts) -> np.ndarray:
    """Full-image px -> work panel px (float32, may lie outside the panel)."""
    p   = np.asarray(pts, np.float32).reshape(-1, 2)
    out = np.empty_like(p)
    out[:, 0] = p[:, 0] / es.rx * es.zoom - es.pan[0]
    out[:, 1] = p[:, 1] / es.ry * es.zoom - es.pan[1]
    return out


def _ex_to_full(es: _ExportState, sx: float, sy: float) -> tuple[float, float]:
    """Work panel px -> full-image px, kept inside the image."""
    h_full, w_full = es.warped_full.shape[:2]
    fx = (sx + es.pan[0]) / es.zoom * es.rx
    fy = (sy + es.pan[1]) / es.zoom * es.ry
    return (max(0.0, min(float(fx), w_full - 1.0)),
            max(0.0, min(float(fy), h_full - 1.0)))


def _ex_clamp_pan(es: _ExportState) -> None:
    dw, dh = _ex_disp_size(es)
    es.pan[0] = int(max(0, min(es.pan[0], dw * es.zoom - dw)))
    es.pan[1] = int(max(0, min(es.pan[1], dh * es.zoom - dh)))


def _ex_set_zoom(es: _ExportState, z: int, centre: Optional[tuple] = None) -> None:
    """Zoom to *z*, putting *centre* (fit-view px) mid-panel; by default
    whatever is mid-panel now stays there."""
    dw, dh = _ex_disp_size(es)
    if centre is None:
        centre = ((es.pan[0] + dw / 2) / es.zoom, (es.pan[1] + dh / 2) / es.zoom)
    es.zoom = int(z)
    es.pan  = [int(round(centre[0] * es.zoom - dw / 2)),
               int(round(centre[1] * es.zoom - dh / 2))]
    _ex_clamp_pan(es)
    es.view_cache.clear()
    es.dirty = True


def _ex_zoom_step(es: _ExportState, step: int) -> None:
    """One zoom level in (+1) or out (-1).  Zooming in from the fit view goes
    straight to the selection, as large as fits."""
    if step > 0 and es.zoom == 1 and es.chains:
        dw, dh = _ex_disp_size(es)
        p = np.vstack([c["pts"] for c in es.chains]) / np.array([es.rx, es.ry], np.float32)
        (x0, y0), (x1, y1) = p.min(0), p.max(0)
        room = 0.85 * min(dw / max(float(x1 - x0), 1.0), dh / max(float(y1 - y0), 1.0))
        z = max([v for v in _EX_ZOOMS if v <= room] + [_EX_ZOOMS[1]])
        _ex_set_zoom(es, z, ((x0 + x1) / 2, (y0 + y1) / 2))
        return
    i = _EX_ZOOMS.index(es.zoom) + step
    if 0 <= i < len(_EX_ZOOMS):
        _ex_set_zoom(es, _EX_ZOOMS[i])


def _ex_view(es: _ExportState, src: np.ndarray, interp: int,
             key: Optional[str] = None) -> np.ndarray:
    """What the work panel shows of *src* (any size, covering the whole image),
    at panel size.  The zoomed copy of *src* is cached under *key*."""
    dw, dh = _ex_disp_size(es)
    zw, zh = dw * es.zoom, dh * es.zoom
    big = es.view_cache.get(key) if key else None
    if big is None:
        if src.shape[1] == zw and src.shape[0] == zh:
            big = src
        else:
            big = cv2.resize(src, (zw, zh), interpolation=(
                cv2.INTER_AREA if zw < src.shape[1] else interp))
        if key:
            es.view_cache[key] = big
    px, py = es.pan
    return big[py:py + dh, px:px + dw].copy()


def _ex_sbar_geom(es: _ExportState, axis: int) -> tuple[int, int, float, float]:
    """(track start, track length, thumb start, thumb end) of a scroll bar;
    axis 0 = horizontal (bottom edge), 1 = vertical (right edge, below the banner)."""
    dw, dh = _ex_disp_size(es)
    vis    = (dw, dh)[axis]
    start  = 0 if axis == 0 else _EX_BANNER_H
    length = (dw - _EX_SBAR) if axis == 0 else (dh - _EX_SBAR - _EX_BANNER_H)
    total  = vis * es.zoom
    return (start, length, es.pan[axis] * length / total,
            (es.pan[axis] + vis) * length / total)


def _ex_sbar_hit(es: _ExportState, dx: int, dy: int) -> Optional[tuple]:
    """(axis, grab offset) if (dx, dy) is on a scroll bar."""
    dw, dh = _ex_disp_size(es)
    for axis in (0, 1):
        start, length, t0, t1 = _ex_sbar_geom(es, axis)
        along, across = (dx, dy) if axis == 0 else (dy, dx)
        edge = dh if axis == 0 else dw
        if across >= edge - _EX_SBAR and start <= along < start + length:
            pos  = along - start
            grab = (pos - t0) if t0 <= pos < t1 else (t1 - t0) / 2
            return axis, grab
    return None


def _ex_sbar_drag(es: _ExportState, dx: int, dy: int) -> None:
    axis, grab = es.sbar_drag
    dw, dh = _ex_disp_size(es)
    start, length, _t0, _t1 = _ex_sbar_geom(es, axis)
    along = dx if axis == 0 else dy
    vis   = (dw, dh)[axis]
    es.pan[axis] = int((along - start - grab) * vis * es.zoom / max(1, length))
    _ex_clamp_pan(es)
    es.dirty = True


def _ex_nav_to(es: _ExportState, nx: int, ny: int) -> None:
    """Centre the zoomed view on right-panel (fit-view) point (nx, ny)."""
    dw, dh = _ex_disp_size(es)
    es.pan = [int(nx * es.zoom - dw / 2), int(ny * es.zoom - dh / 2)]
    _ex_clamp_pan(es)
    es.dirty = True


def _ex_zoom_buttons(dw: int) -> list:
    """(label, cx, width) of the zoom buttons in the work panel banner."""
    return [("-", dw - 110, 24), ("+", dw - 82, 24), ("FIT", dw - 42, 40)]


def _ex_set_mode(es: _ExportState, mode: str) -> None:
    """Switch mode.  Each mode keeps its own chains and edits."""
    global _ex_last_mode
    if mode == es.mode or mode not in _EX_MODES:
        return
    es.stash[es.mode] = (es.chains, es.edited, es.pending_eps)
    es.mode = _ex_last_mode = mode
    es.armed_end = es.vdrag = es.drag_idx = None
    if mode in es.stash:
        es.chains, es.edited, es.pending_eps = es.stash.pop(mode)
        es.status     = f"{mode} mode"
        es.status_col = (200, 200, 200)
    elif mode == "sketch":
        _ex_regen(es)
    else:
        _ex_region_regen(es)
    es.dirty = True


def _ex_region_regen(es: _ExportState) -> None:
    """Fill every seed's area and trace the outline.  Discards manual edits.

    The COLOUR fill works on the full-size painting, the LINES fill on the
    edge map at its own size.  Either way the outline is in full-image px."""
    es.edited    = False
    es.armed_end = None
    es.vdrag     = None
    es.dirty     = True
    if not es.seeds:
        es.chains, es.region_mask = [], None
        es.status     = "click inside a shape"
        es.status_col = (200, 200, 200)
        return

    h_full, w_full = es.warped_full.shape[:2]
    if es.fill == "colour":
        tol  = es.csliders[0].value
        mask = None
        for sx, sy in es.seeds:
            m = points.colour_mask(es.lab_full, sx, sy, tol)
            if m is not None:
                mask = m if mask is None else (mask | m)
        if mask is None:
            es.chains, es.region_mask = [], None
            es.status     = "no colour near the click within TOLERANCE - raise it"
            es.status_col = (80, 140, 240)
            return
        rings     = points.rings_from_mask(mask, es.csliders[1].value)
        scale     = np.array([1.0, 1.0], np.float32)
        leak_hint = "lower TOLERANCE"
    else:
        seal = es.rsliders[0].value
        eh, ew = es.edge_inv.shape[:2]
        mask = np.zeros((eh, ew), np.uint8)
        for sx, sy in es.seeds:
            ex = max(0, min(int(sx * ew / w_full), ew - 1))
            ey = max(0, min(int(sy * eh / h_full), eh - 1))
            mask |= _flood_fill_region(es.edge_inv, ex, ey, seal)
        # Sealing fattens the lines, so the fill stops short of them and its
        # corners round off.  Grow it back one pixel at a time through non-edge
        # pixels only (the real lines stop it, so corners come back sharp), then
        # one more pixel onto the line so neighbouring shapes share a boundary.
        free = (es.edge_inv > 0).astype(np.uint8) * 255
        sq3  = np.ones((3, 3), np.uint8)
        for _ in range(seal + 1):
            mask = cv2.dilate(mask, sq3) & free
        mask = cv2.dilate(mask, sq3)
        dw   = es.warped_display.shape[1]
        eps_edge  = (es.rsliders[2].value * 0.5) * ew / max(1, dw)   # half display px -> edge px
        rings     = points.rings_from_mask(mask, eps_edge, es.rsliders[1].value)
        scale     = np.array([w_full / ew, h_full / eh], np.float32)
        leak_hint = "raise SEAL"

    es.region_mask = mask
    es.chains = [{"pts": (r * scale).astype(np.float32), "closed": True} for r in rings]

    frac  = float((mask > 0).sum()) / float(max(1, mask.shape[0] * mask.shape[1]))
    total = sum(len(c["pts"]) for c in es.chains)
    if frac > _EX_LEAK_FRAC:
        es.status     = (f"fill covers {frac * 100:.0f}% of the image - it leaked "
                         f"or started outside the shape; {leak_hint}")
        es.status_col = (80, 140, 240)
    elif len(es.chains) > 1:
        es.status     = (f"{len(es.chains)} separate outlines, {total} vertices - "
                         f"each exports as its own shape")
        es.status_col = (80, 200, 240)
    else:
        es.status     = f"{len(es.chains)} outline, {total} vertices"
        es.status_col = _EX_CLOSED_COL


def _ex_regen(es: _ExportState) -> None:
    """Rebuild chains from the current slider values.  Discards manual edits."""
    ink = points.ink_mask(es.flat, es.val(0), es.val(2))
    chains, _sk = points.extract_chains(ink, es.val(3), es.val(4), es.val(1))
    to_full = np.array([es.rx, es.ry], np.float32)
    es.chains      = [{"pts": c["pts"].astype(np.float32) * to_full, "closed": False}
                      for c in chains]
    es.edited      = False
    es.pending_eps = None
    es.armed_end   = None
    es.vdrag       = None
    total = sum(len(c["pts"]) for c in es.chains)
    es.status     = f"{len(es.chains)} chains, {total} vertices"
    es.status_col = (200, 200, 200)
    es.dirty      = True


def _ex_ink(es: _ExportState) -> np.ndarray:
    return points.ink_mask(es.flat, es.val(0), es.val(2))


def _ex_mark_edited(es: _ExportState) -> None:
    es.edited = True


def _ex_hit_vertex(es: _ExportState, dx: int, dy: int) -> Optional[tuple]:
    """Return (chain_idx, vertex_idx) of the nearest vertex within _EX_HIT_R
    panel px of (dx, dy)."""
    best, bestd = None, _EX_HIT_R ** 2
    for ci, ch in enumerate(es.chains):
        for vi, (x, y) in enumerate(_ex_to_screen(es, ch["pts"])):
            d = (float(x) - dx) ** 2 + (float(y) - dy) ** 2
            if d <= bestd:
                best, bestd = (ci, vi), d
    return best


def _ex_hit_end(es: _ExportState, dx: int, dy: int) -> Optional[tuple]:
    """Return (chain_idx, end) where end is 0 or -1, for open chain ends only."""
    best, bestd = None, _EX_HIT_R ** 2
    for ci, ch in enumerate(es.chains):
        if ch["closed"]:
            continue
        pts = _ex_to_screen(es, ch["pts"])
        for end in (0, -1):
            x, y = pts[end]
            d = (float(x) - dx) ** 2 + (float(y) - dy) ** 2
            if d <= bestd:
                best, bestd = (ci, end), d
    return best


def _ex_join(es: _ExportState, a: tuple, b: tuple) -> None:
    """Join two open ends.  Same chain -> close it; different -> concatenate."""
    ci, ce = a
    cj, je = b
    if ci == cj:
        if ce != je:
            es.chains[ci]["closed"] = True
            es.status     = f"chain {ci + 1} closed - {len(es.chains[ci]['pts'])} vertices"
            es.status_col = _EX_CLOSED_COL
            _ex_mark_edited(es)
        return

    A = es.chains[ci]["pts"].copy()
    B = es.chains[cj]["pts"].copy()
    if ce == 0:
        A = A[::-1]          # armed end must become A's tail
    if je == -1:
        B = B[::-1]          # partner end must become B's head
    merged = np.vstack([A, B]).astype(np.float32)

    for idx in sorted([ci, cj], reverse=True):
        del es.chains[idx]
    es.chains.append({"pts": merged, "closed": False})
    es.status     = f"joined - {len(merged)} vertices"
    es.status_col = (200, 200, 200)
    _ex_mark_edited(es)


def _ex_hit_segment(es: _ExportState, dx: int, dy: int) -> Optional[tuple]:
    """Nearest segment within _EX_SEG_HIT_R panel px.

    Returns (chain_idx, insert_index, (fx, fy)) where (fx, fy) is the
    perpendicular projection of the click onto the segment, in full-image px.
    """
    best, bestd = None, float(_EX_SEG_HIT_R ** 2)
    for ci, ch in enumerate(es.chains):
        pts = _ex_to_screen(es, ch["pts"])
        n   = len(pts)
        if n < 2:
            continue
        last = n if ch["closed"] else n - 1
        for i in range(last):
            ax, ay = float(pts[i][0]), float(pts[i][1])
            bx, by = float(pts[(i + 1) % n][0]), float(pts[(i + 1) % n][1])
            vx, vy = bx - ax, by - ay
            L2 = vx * vx + vy * vy
            if L2 <= 0.0:
                continue
            t = ((dx - ax) * vx + (dy - ay) * vy) / L2
            t = max(0.0, min(1.0, t))
            px, py = ax + t * vx, ay + t * vy
            d = (px - dx) ** 2 + (py - dy) ** 2
            if d <= bestd:
                bestd = d
                best  = (ci, i + 1, _ex_to_full(es, px, py))
    return best


def _ex_delete_vertex(es: _ExportState, ci: int, vi: int) -> None:
    """Remove a single vertex, keeping the chain viable."""
    ch    = es.chains[ci]
    n     = len(ch["pts"])
    floor = 3 if ch["closed"] else 2
    if n <= floor:
        es.status     = f"cannot delete - chain would drop below {floor} vertices"
        es.status_col = (80, 140, 240)
        return
    ch["pts"]    = np.delete(ch["pts"], vi, axis=0)
    es.armed_end = None
    es.status     = f"vertex deleted ({n - 1} left)"
    es.status_col = (160, 160, 160)
    _ex_mark_edited(es)


def _ex_delete_chain(es: _ExportState, ci: int) -> None:
    n = len(es.chains[ci]["pts"])
    del es.chains[ci]
    es.armed_end = None
    es.status     = f"deleted chain ({n} vertices)"
    es.status_col = (160, 160, 160)
    _ex_mark_edited(es)


def _ex_draw_ctrl(es: _ExportState) -> np.ndarray:
    P = np.full((_EX_TOTAL_H, _EX_CTRL_W, 3), 28, dtype=np.uint8)
    cv2.rectangle(P, (0, 0), (_EX_CTRL_W, _EX_CTRL_TOP - 4), (70, 45, 20), -1)
    cv2.putText(P, "SHAPE EXPORT", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    for m in _EX_MODES:
        col = (0, 120, 200) if m == es.mode else (60, 60, 60)
        _draw_button(P, m.upper(), _EX_TAB_CX[m], _EX_TAB_CY, col, _EX_TAB_W, _EX_TAB_H)

    sketch = es.mode == "sketch"
    if not sketch:
        cv2.putText(P, "FILL", (12, _EX_FILL_CY + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
        for f in _EX_FILLS:
            col = (0, 120, 200) if f == es.fill else (60, 60, 60)
            _draw_button(P, _EX_FILL_LABEL[f], _EX_FILL_CX[f], _EX_FILL_CY, col,
                         _EX_FILL_W, _EX_FILL_H)

    for i, sl in enumerate(_ex_sliders(es)):
        ty = _ex_slider_ty(es, i)
        locked = sketch and (i == 1 and es.edited)
        col    = (90, 90, 90) if locked else sl.color
        label  = sl.label + ("  [LOCKED]" if locked else "")
        cv2.putText(P, label, (_TRACK_X0, ty - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
        _help_add(P, sl.label, 10, ty - 36, _EX_CTRL_W - 10, ty + 26, label)
        cv2.line(P, (_TRACK_X0, ty), (_TRACK_X1, ty), (90, 90, 90), 2)
        hx = sl.handle_x()
        cv2.circle(P, (hx, ty), _EX_HANDLE_R, col, -1)
        cv2.circle(P, (hx, ty), _EX_HANDLE_R + 1, (240, 240, 240), 1)
        shown = (es.pending_eps if (sketch and i == 1 and es.pending_eps is not None)
                 else sl.value)
        txt   = str(shown)
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(P, txt, (_TRACK_X1 - tw, ty + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 190, 190), 1, cv2.LINE_AA)

    if not sketch:
        # Explain the sliders in the bands below them.
        y = _ex_slider_ty(es, len(_ex_sliders(es))) - 14
        for line in _EX_FILL_HINTS[es.fill]:
            cv2.putText(P, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (120, 120, 120), 1, cv2.LINE_AA)
            y += 17
        if es.edited and y + 8 < _EX_REGEN_CY - _EX_BTN_H // 2:
            cv2.putText(P, "edited - slider moves need REGEN", (12, y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 140, 240), 1, cv2.LINE_AA)
        _draw_button(P, "REGEN (discards edits)" if es.edited else "REGEN",
                     _EX_BTN_CX, _EX_REGEN_CY,
                     (0, 110, 190) if es.edited else (60, 60, 60), _EX_BTN_W, _EX_BTN_H)
    elif es.pending_eps is not None:
        _draw_button(P, "REGEN (discards edits)", _EX_BTN_CX, _EX_REGEN_CY,
                     (0, 110, 190), _EX_BTN_W, _EX_BTN_H)
    else:
        _draw_button(P, "REGEN", _EX_BTN_CX, _EX_REGEN_CY,
                     (60, 60, 60), _EX_BTN_W, _EX_BTN_H)

    n_closed = sum(1 for c in es.chains if c["closed"])
    exp_col  = (25, 130, 25) if n_closed else (40, 48, 40)
    exp_lbl  = f"EXPORT ({n_closed})" if n_closed else "EXPORT"
    _draw_button(P, exp_lbl, _EX_BTN_CX, _EX_EXPORT_CY, exp_col, _EX_BTN_W, _EX_BTN_H)
    _draw_button(P, "CLOSE", _EX_BTN_CX, _EX_CLOSE_CY, (70, 70, 70), _EX_BTN_W, _EX_BTN_H)

    y = _EX_STATUS_Y
    for line in _ex_wrap(es.status, 34):
        cv2.putText(P, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    es.status_col, 1, cv2.LINE_AA)
        y += 18

    y += 10
    if sketch:
        help_lines = ["L-click end + end = join",
                      "L-drag vertex     = move",
                      "L-click segment   = insert vertex",
                      "R-click vertex    = delete vertex",
                      "Shift+R-click     = delete chain",
                      "Same chain ends   = close"]
    else:
        help_lines = ["L-click inside    = select area",
                      "Shift+L-click     = add area",
                      "L-drag vertex     = move",
                      "L-click outline   = insert vertex",
                      "R-click vertex    = delete vertex",
                      "Shift+R-click     = delete outline"]
    help_lines.append("+ / - / F         = zoom in / out / fit")
    for line in help_lines:
        cv2.putText(P, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (120, 120, 120), 1, cv2.LINE_AA)
        y += 17
    return P


def _ex_wrap(text: str, width: int) -> list:
    out, line = [], ""
    for word in str(text).split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out or [""]


def _ex_draw_chains(es: _ExportState, img: np.ndarray) -> None:
    """Draw every chain, its vertices and open ends onto the work panel *img*."""
    screen = [np.round(_ex_to_screen(es, ch["pts"])).astype(np.int32) for ch in es.chains]
    for ci, ch in enumerate(es.chains):
        col = _EX_CLOSED_COL if ch["closed"] else _EX_CHAIN_COLS[ci % len(_EX_CHAIN_COLS)]
        sp  = screen[ci]
        cv2.polylines(img, [sp.reshape(-1, 1, 2)], ch["closed"], col, 2, cv2.LINE_AA)
        for (x, y) in sp:
            cv2.circle(img, (int(x), int(y)), _EX_VERTEX_R, col, -1)
            cv2.circle(img, (int(x), int(y)), _EX_VERTEX_R, (255, 255, 255), 1)
        if not ch["closed"]:
            for end in (0, -1):
                x, y = sp[end]
                cv2.circle(img, (int(x), int(y)), 9, _EX_END_COL, 2)

    if es.armed_end is not None:
        ci, end = es.armed_end
        if 0 <= ci < len(es.chains):
            x, y = screen[ci][end]
            cv2.circle(img, (int(x), int(y)), 13, _EX_ARM_COL, 2)


def _ex_draw_pins(es: _ExportState, img: np.ndarray) -> None:
    """Pin letters on the work panel *img*, in place."""
    dw, dh = _ex_disp_size(es)
    if es.zoom == 1:
        img[:] = _draw_pin_overlay(img, es.pins, dw, dh, color_override="black")
        return
    for p in es.pins:
        if p.get("retired"):
            continue
        sx = p["x_norm"] * dw * es.zoom - es.pan[0]
        sy = p["y_norm"] * dh * es.zoom - es.pan[1]
        fs = float(p["font_scale"])
        (tw, th), _ = cv2.getTextSize(str(p["id"]), cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.putText(img, str(p["id"]), (int(sx) - tw // 2, int(sy) + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)


def _ex_banner(img: np.ndarray, text: str, color: tuple) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], _EX_BANNER_H), color, -1)
    cv2.putText(img, text, (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)


def _ex_zoom_ui(es: _ExportState, img: np.ndarray) -> np.ndarray:
    """Scroll bars, zoom buttons and the border around the work panel *img*."""
    dw, dh = _ex_disp_size(es)
    if es.zoom > 1:
        for axis in (0, 1):
            start, length, t0, t1 = _ex_sbar_geom(es, axis)
            if axis == 0:
                cv2.rectangle(img, (start, dh - _EX_SBAR), (start + length, dh - 1), (50, 50, 50), -1)
                cv2.rectangle(img, (start + int(t0), dh - _EX_SBAR + 2),
                              (start + int(t1), dh - 3), (190, 190, 190), -1)
            else:
                cv2.rectangle(img, (dw - _EX_SBAR, start), (dw - 1, start + length), (50, 50, 50), -1)
                cv2.rectangle(img, (dw - _EX_SBAR + 2, start + int(t0)),
                              (dw - 3, start + int(t1)), (190, 190, 190), -1)
        cv2.putText(img, f"x{es.zoom}", (dw - 160, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _EX_NAV_COL, 1, cv2.LINE_AA)
    P = _add_border(img, _BORDER)
    for lab, cx, w in _ex_zoom_buttons(dw):
        on  = (lab == "FIT") == (es.zoom == 1)
        col = (0, 120, 200) if (on and lab == "FIT") else (60, 60, 60)
        _draw_button(P, lab, cx + _BORDER, _EX_BANNER_H // 2 + _BORDER, col, w, 18,
                     help_key=_EX_ZOOM_HELP[lab])
    return P


def _ex_draw_nav(es: _ExportState, img: np.ndarray) -> None:
    """Box on a fit-view panel showing what the zoomed work panel shows."""
    if es.zoom == 1:
        return
    dw, dh = _ex_disp_size(es)
    x0, y0 = es.pan[0] / es.zoom, es.pan[1] / es.zoom
    cv2.rectangle(img, (int(x0), int(y0)),
                  (int(x0 + dw / es.zoom), int(y0 + dh / es.zoom)), _EX_NAV_COL, 2)


def _ex_draw_work(es: _ExportState) -> np.ndarray:
    zoomed = es.zoom > 1
    if es.mode == "region":
        if es.fill == "lines":
            img = (_ex_view(es, es.edge_bgr, cv2.INTER_NEAREST, "edge") if zoomed
                   else es.edge_disp.copy())
            banner = "EDGE MAP  -  click inside a shape"
        else:
            img = (_ex_view(es, es.warped_full, cv2.INTER_LINEAR, "paint") if zoomed
                   else es.warped_display.copy())
            banner = "PAINTING  -  click inside a shape"
        if es.region_mask is not None:
            m = _ex_view(es, es.region_mask, cv2.INTER_NEAREST) > 127
            tint = np.array(_EX_FILL_COL, np.float32)
            img[m] = (img[m].astype(np.float32) * 0.45 + tint * 0.55).astype(np.uint8)
        _ex_draw_pins(es, img)
        _ex_draw_chains(es, img)
        _ex_banner(img, banner, (60, 40, 15))
        return _ex_zoom_ui(es, img)

    base = np.clip(255.0 - (255.0 - es.flat.astype(np.float32)) * 2.4,
                   0, 255).astype(np.uint8)
    img  = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if zoomed:
        img = _ex_view(es, img, cv2.INTER_LINEAR, "sketch")
    _ex_draw_chains(es, img)
    _ex_banner(img, "WORKING  -  chains are proposals", (60, 40, 15))
    return _ex_zoom_ui(es, img)


def _ex_draw_right(es: _ExportState) -> np.ndarray:
    """Right panel: the painting with the outline (region) or the ink mask
    (sketch), always the fit view.  When zoomed it also shows, and moves,
    the part the work panel shows."""
    if es.mode != "region":
        return _ex_draw_ink(es)
    img = es.warped_display.copy()
    to_disp = np.array([es.rx, es.ry], np.float32)
    for ch in es.chains:
        pts = np.round(ch["pts"] / to_disp).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, _EX_CLOSED_COL, 2, cv2.LINE_AA)
    _ex_draw_nav(es, img)
    _ex_banner(img, "PAINTING  -  click to move the zoomed view" if es.zoom > 1
               else "PAINTING  -  outline to export", (40, 40, 40))
    return _add_border(img, _BORDER)


def _ex_draw_ink(es: _ExportState) -> np.ndarray:
    ink = _ex_ink(es)
    img = cv2.cvtColor(np.where(ink > 0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    _ex_draw_nav(es, img)
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (40, 40, 40), -1)
    cv2.putText(img, f"INK  T={es.val(0)}  MINPX={es.val(2)}", (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    return _add_border(img, _BORDER)


def _ex_ring_label(es: _ExportState, ring_pts: np.ndarray) -> Optional[str]:
    """Letter of the pin that names this ring (full-image px): the active pin
    deepest inside it, else the nearest one within _EX_PIN_REACH display px
    outside it."""
    dh, dw = es.warped_display.shape[:2]
    contour = (np.asarray(ring_pts, np.float32)
               / np.array([es.rx, es.ry], np.float32)).reshape(-1, 1, 2)
    best, best_d = None, -float(_EX_PIN_REACH)
    for p in es.pins:
        if p.get("retired"):
            continue
        px, py, *_ = _pin_text_box(p, dw, dh)
        d = cv2.pointPolygonTest(contour, (float(px), float(py)), True)
        if d >= best_d:
            best, best_d = str(p["id"]), d
    return best


def _ex_do_export(es: _ExportState, out_dir: Path) -> None:
    """Write every closed ring to its own file."""
    rings = [c for c in es.chains if c["closed"]]
    if not rings:
        es.status     = ("nothing selected - click inside a shape" if es.mode == "region"
                         else "no closed ring - join ends to close a shape")
        es.status_col = (80, 140, 240)
        return

    dest, from_cfg = points.resolve_points_dir(out_dir)
    h_full, w_full = es.warped_full.shape[:2]
    written, refused, names = [], [], []

    for ring in rings:
        full_pts = [(float(x), float(y)) for x, y in ring["pts"]]
        err = points.validate_ring(np.array(full_pts, dtype=np.float32),
                                   w_full, h_full)
        if err is not None:
            print(f"[WARN] Export refused: {err}")
            refused.append(err)
            continue
        label = _ex_ring_label(es, ring["pts"]) if es.mode == "region" else None
        path = points.labelled_points_path(dest, label)
        points.write_points(path, w_full, h_full, full_pts, label=label)
        print(f"[OK]   Points written: {path.resolve()}  ({len(full_pts)} vertices"
              f"{', pin ' + label if label else ''})")
        written.append(path)
        names.append(path.name)

    if written:
        es.status     = f"wrote {', '.join(names)} to {dest}"
        if refused:
            es.status += f"; refused {len(refused)}: {refused[0]}"
        es.status_col = _EX_CLOSED_COL
    else:
        es.status     = f"refused: {refused[0] if refused else 'unknown'}"
        es.status_col = (80, 140, 240)


def _ex_mouse(event, x, y, flags, es: _ExportState) -> None:
    dw, dh = _ex_disp_size(es)
    wx0 = _EX_CTRL_W + _BORDER
    dx  = x - wx0
    dy  = y - _BORDER
    on_work = (0 <= dx < dw) and (0 <= dy < dh)
    nx  = x - (_EX_CTRL_W + dw + 3 * _BORDER)        # right panel, fit-view px
    on_nav  = es.zoom > 1 and (0 <= nx < dw) and (0 <= dy < dh)

    region = es.mode == "region"

    if event == cv2.EVENT_LBUTTONDOWN:
        if x < _EX_CTRL_W:
            for m in _EX_MODES:
                if _hit_button(x, y, _EX_TAB_CX[m], _EX_TAB_CY, _EX_TAB_W, _EX_TAB_H):
                    _ex_set_mode(es, m)
                    return
            if region:
                for f in _EX_FILLS:
                    if _hit_button(x, y, _EX_FILL_CX[f], _EX_FILL_CY, _EX_FILL_W, _EX_FILL_H):
                        _ex_set_fill(es, f)
                        es.dirty = True
                        return
            for i, sl in enumerate(_ex_sliders(es)):
                ty = _ex_slider_ty(es, i)
                if (x - sl.handle_x()) ** 2 + (y - ty) ** 2 <= (_EX_HANDLE_R + 6) ** 2:
                    es.drag_idx = i
                    return
            if _hit_button(x, y, _EX_BTN_CX, _EX_REGEN_CY, _EX_BTN_W, _EX_BTN_H):
                if region:
                    _ex_region_regen(es)
                else:
                    if es.pending_eps is not None:
                        es.sliders[1].value = es.pending_eps
                    _ex_regen(es)
            elif _hit_button(x, y, _EX_BTN_CX, _EX_EXPORT_CY, _EX_BTN_W, _EX_BTN_H):
                es.export_requested = True
            elif _hit_button(x, y, _EX_BTN_CX, _EX_CLOSE_CY, _EX_BTN_W, _EX_BTN_H):
                es.done = True
            es.dirty = True
            return

        if on_nav:
            es.nav_drag = True
            _ex_nav_to(es, nx, dy)
            return

        if not on_work:
            return

        if dy < _EX_BANNER_H:
            for lab, cx, w in _ex_zoom_buttons(dw):
                if _hit_button(dx, dy, cx, _EX_BANNER_H // 2, w, 18):
                    if lab == "FIT":
                        _ex_set_zoom(es, 1)
                    else:
                        _ex_zoom_step(es, 1 if lab == "+" else -1)
                    return

        if es.zoom > 1:
            hit = _ex_sbar_hit(es, dx, dy)
            if hit is not None:
                es.sbar_drag = hit
                _ex_sbar_drag(es, dx, dy)
                return

        if region:
            # Shift+click always adds an area.  A plain click edits the outline
            # when it lands on a vertex or edge of it, otherwise selects anew.
            shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
            if shift or (_ex_hit_vertex(es, dx, dy) is None
                         and _ex_hit_segment(es, dx, dy) is None):
                seed = _ex_to_full(es, dx, dy)
                es.seeds = (es.seeds + [seed]) if shift else [seed]
                _ex_region_regen(es)
                return

        # A press over a vertex or end is ambiguous: it becomes a drag if the
        # mouse moves, and a click (join) if it does not.  Decide on release.
        es.press_pos = (dx, dy)
        es.moved     = False
        es.press_end = _ex_hit_end(es, dx, dy)

        v = _ex_hit_vertex(es, dx, dy)
        if v is not None:
            es.vdrag = v
        elif es.press_end is not None:
            ci, e = es.press_end
            es.vdrag = (ci, 0 if e == 0 else len(es.chains[ci]["pts"]) - 1)
        else:
            seg = _ex_hit_segment(es, dx, dy)
            if seg is not None:
                ci, idx, pt = seg
                es.chains[ci]["pts"] = np.insert(
                    es.chains[ci]["pts"], idx, np.array(pt, dtype=np.float32), axis=0)
                es.vdrag      = (ci, idx)
                es.moved      = True        # insertion is an edit; drag immediately
                es.status     = "vertex inserted - drag to place"
                es.status_col = (200, 200, 200)
                _ex_mark_edited(es)
        es.dirty = True

    elif event == cv2.EVENT_RBUTTONDOWN:
        if not on_work:
            return
        v = _ex_hit_vertex(es, dx, dy)
        if flags & cv2.EVENT_FLAG_SHIFTKEY:
            ci = v[0] if v is not None else None
            if ci is None:
                seg = _ex_hit_segment(es, dx, dy)
                ci  = seg[0] if seg is not None else None
            if ci is not None:
                _ex_delete_chain(es, ci)
        elif v is not None:
            _ex_delete_vertex(es, v[0], v[1])
        es.dirty = True

    elif event == cv2.EVENT_MOUSEMOVE:
        if es.sbar_drag is not None:
            _ex_sbar_drag(es, dx, dy)
        elif es.nav_drag:
            if es.zoom > 1:
                _ex_nav_to(es, max(0, min(nx, dw - 1)), max(0, min(dy, dh - 1)))
        elif es.drag_idx is not None:
            sl = _ex_sliders(es)[es.drag_idx]
            nv = sl.value_from_x(x)
            if nv != sl.value:
                if not region and es.drag_idx == 1 and es.edited:
                    es.pending_eps = nv          # locked: stage, do not apply
                else:
                    sl.value = nv
                es.dirty = True
        elif es.vdrag is not None and on_work:
            if not es.moved and es.press_pos is not None:
                if (abs(dx - es.press_pos[0]) + abs(dy - es.press_pos[1])
                        > _EX_DRAG_SLOP):
                    es.moved = True
            if es.moved:
                ci, vi = es.vdrag
                if 0 <= ci < len(es.chains) and vi < len(es.chains[ci]["pts"]):
                    es.chains[ci]["pts"][vi] = _ex_to_full(es, dx, dy)
                    _ex_mark_edited(es)
                    es.dirty = True

    elif event == cv2.EVENT_LBUTTONUP:
        if es.sbar_drag is not None or es.nav_drag:
            es.sbar_drag = None
            es.nav_drag  = False
            es.dirty     = True
            return
        if es.drag_idx is not None:
            if es.edited:
                es.status     = "sliders changed - REGEN to apply (discards edits)"
                es.status_col = (80, 140, 240)
            elif region:
                _ex_region_regen(es)
            else:
                _ex_regen(es)          # live tuning before any manual edit
        elif not es.moved and es.press_end is not None:
            # a click, not a drag -> join semantics
            if es.armed_end is None:
                es.armed_end  = es.press_end
                es.status     = "end armed - click the partner end"
                es.status_col = _EX_ARM_COL
            else:
                _ex_join(es, es.armed_end, es.press_end)
                es.armed_end = None
        es.drag_idx  = None
        es.vdrag     = None
        es.press_pos = None
        es.press_end = None
        es.moved     = False
        es.dirty     = True

def _run_export(state: "_EdgemapState", out_dir: Path) -> None:
    """Standalone shape-export dialog.  Does not touch the session."""
    dw, dh = _ex_panel_size(state.warped_full)
    disp   = cv2.resize(state.warped_full, (dw, dh), interpolation=cv2.INTER_AREA)
    h_full, w_full = state.warped_full.shape[:2]

    es = _ExportState(
        warped_full    = state.warped_full,
        warped_display = disp,
        flat           = points.prepare(disp),
        rx             = w_full / max(1, dw),
        ry             = h_full / max(1, dh),
    )
    es.sliders = [
        _Slider(label=d[0], min_val=d[1], max_val=d[2], value=d[3], color=d[4])
        for d in _EX_SLIDER_DEFS
    ]
    es.rsliders = [
        _Slider(label=d[0], min_val=d[1], max_val=d[2], value=d[3], color=d[4])
        for d in _EX_REGION_SLIDER_DEFS
    ]
    es.csliders = [
        _Slider(label=d[0], min_val=d[1], max_val=d[2], value=d[3], color=d[4])
        for d in _EX_COLOUR_SLIDER_DEFS
    ]

    # The LINES fill works on the edge map the pin window shows, at its own
    # size; the COLOUR fill on the full-size painting.
    es.edge_inv = _current_edge_inv(state)
    eh, ew = es.edge_inv.shape[:2]
    interp = cv2.INTER_AREA if dw < ew else cv2.INTER_NEAREST
    small  = cv2.resize(es.edge_inv, (dw, dh), interpolation=interp)
    es.edge_disp = cv2.cvtColor(np.where(small < 230, 0, 255).astype(np.uint8),
                                cv2.COLOR_GRAY2BGR)
    es.edge_bgr  = cv2.cvtColor(np.where(es.edge_inv < 230, 0, 255).astype(np.uint8),
                                cv2.COLOR_GRAY2BGR)
    es.lab_full  = points.colour_lab(state.warped_full)
    es.fill      = _ex_last_fill
    es.pins = list(state.pins)

    es.mode = _ex_last_mode
    if es.mode == "region":
        _ex_region_regen(es)
    else:
        _ex_regen(es)

    view = cvview.View(_EX_WINDOW, _ex_mouse, es, help_section="export",
                       role=cvview.DIALOG)
    try:
        while not es.done:
            if es.dirty:
                es.ctrl_panel = _ex_draw_ctrl(es)
                es.work_panel = _ex_draw_work(es)
                es.ink_panel  = _ex_draw_right(es)
                es.dirty = False
            frame, regions = _compose("export", [[es.ctrl_panel, es.work_panel, es.ink_panel]])
            view.show(frame, regions)

            if es.export_requested:
                es.export_requested = False
                _ex_do_export(es, out_dir)
                es.dirty = True

            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(_EX_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if view.handle_key(key):
                continue
            if key == 27 or key in (ord("q"), ord("Q")):
                if es.armed_end is not None:
                    es.armed_end = None
                    es.status    = "join cancelled"
                    es.dirty     = True
                else:
                    break
            elif key in (ord("e"), ord("E")):
                _ex_do_export(es, out_dir)
                es.dirty = True
            elif key in (ord("r"), ord("R")):
                if es.mode == "region":
                    _ex_region_regen(es)
                else:
                    if es.pending_eps is not None:
                        es.sliders[1].value = es.pending_eps
                    _ex_regen(es)
            elif key in (ord("m"), ord("M")):
                _ex_set_mode(es, "sketch" if es.mode == "region" else "region")
            elif key in (ord("+"), ord("=")):
                _ex_zoom_step(es, 1)
            elif key in (ord("-"), ord("_")):
                _ex_zoom_step(es, -1)
            elif key in (ord("f"), ord("F")):
                _ex_set_zoom(es, 1)
    finally:
        try:
            cv2.destroyWindow(_EX_WINDOW)
        except Exception:
            pass

# ===========================================================================
# Public entry point
# ===========================================================================

def edit_edgemap(
    warped: np.ndarray,
    l_lo: int = 50,
    l_hi: int = 150,
    a_lo: int = 30,
    a_hi: int = 90,
    b_lo: int = 30,
    b_hi: int = 90,
    base_image: str = "master",
    initial_patches_data: list | None = None,
    initial_takes_data: list | None = None,
    initial_super_areas_data: list | None = None,
    initial_color_versions: dict | None = None,
    initial_preview_take_idx: int | None = None,
    initial_pins_data: list | None = None,
    out_dir: Path | None = None,

    stem: str | None = None,
    jpg_quality: int = 92,
) -> tuple[list, list, list, Optional[int], list]:

    """Open the three-panel Lab edge-map editor.

    Global mode
    -----------
    T / TAKE  = commit current thresholds as a new Take
    R / RESET = restore sliders to session-open values and clear patches
    O         = overlay toggle
    C         = cycle edge colour palette
    Esc/D/Q   = close session and return

    Local mode  (entered by clicking anywhere on the edge panel)
    ----------
    T / TAKE      = take with global-outside + local-inside merge
    R / RESET     = reset local sliders to their entry values
    L             = commit local patch and exit local mode
    Esc           = discard local work and exit local mode
    EXIT LOCAL    = same as L (commit + exit)

    Filmstrip  (strip below the three panels)
    ---------
    Click a thumbnail  = preview that Take's edge map in the middle panel
    Click again        = deselect (return to live)
    SEED button        = load previewed Take's thresholds into working sliders
    LIVE button        = return to live view without seeding

    Parameters
    ----------
    initial_patches_data:
        Serialised patches from a prior session, restored on re-entry.
    initial_takes_data:
        List of take dicts from a prior session.  When provided the filmstrip
        is pre-populated with historical takes and Take 0 is NOT auto-created
        (it already exists in the list).  When None a fresh Take 0 is recorded.
    out_dir, stem, jpg_quality:
        Required for Print Preview saves.  Safe to omit when not using PP.

    Returns
    -------
    (new_takes, patches_data, super_areas_data, colorize_take_idx)
    """
    initial_vals = [l_lo, l_hi, a_lo, a_hi, b_lo, b_hi]
    sliders = [
        _Slider(
            label   = defn[0],
            min_val = defn[1],
            max_val = defn[2],
            value   = max(defn[1], min(defn[2], iv)),
            color   = defn[4],
        )
        for defn, iv in zip(_SLIDER_DEFS, initial_vals)
    ]

    disp_w, disp_h = _compute_panel_size(warped)
    interp         = cv2.INTER_AREA if disp_w < warped.shape[1] else cv2.INTER_LINEAR
    master_scaled  = cv2.resize(warped, (disp_w, disp_h), interpolation=interp)
    master_panel   = _add_border(master_scaled, _BORDER)

    state = _EdgemapState(
        warped_full    = warped,
        warped_display = master_scaled,
        master_panel   = master_panel,
        sliders        = sliders,
        initial_values = list(initial_vals),
        base_image     = base_image,
        edges_dirty    = True,
    )

    # --- Populate filmstrip from prior session, or leave empty for fresh start ---
    if initial_takes_data:
        for td in initial_takes_data:
            thresholds = (
                int(td.get("l_lo", 50)),  int(td.get("l_hi", 150)),
                int(td.get("a_lo", 30)),  int(td.get("a_hi",  90)),
                int(td.get("b_lo", 30)),  int(td.get("b_hi",  90)),
            )
            take_idx = int(td.get("index", 0))
            diff_of  = td.get("diff_of")
            if diff_of is not None:
                entry_a = next((t for t in state.takes if t.index == diff_of["a"]), None)
                entry_b = next((t for t in state.takes if t.index == diff_of["b"]), None)
                if entry_a is not None and entry_b is not None:
                    _, inv_gray = _make_diff_edge_panel(
                        entry_a, entry_b, diff_of.get("tol", _DIFF_TOL_DEFAULT), 0)
                else:
                    # Parent missing (shouldn't happen — diffs only reference
                    # earlier indices, which restore in order) — fall back.
                    inv_gray = compute_lab_edges(master_scaled, *thresholds)
            else:
                inv_gray = compute_lab_edges(master_scaled, *thresholds)
            thumb     = _generate_thumbnail(inv_gray)
            cvs       = (initial_color_versions or {}).get(take_idx, [])
            state.takes.append(_TakeEntry(
                index             = take_idx,
                edges_full        = None,
                display_inv_gray  = inv_gray,
                global_thresholds = thresholds,
                local_info        = td.get("local_region"),
                seeded_from       = td.get("seeded_from"),
                base_image        = td.get("base_image", base_image),
                thumbnail         = thumb,
                patches_snapshot  = [],
                is_new            = False,
                color_versions    = cvs,
                diff_of           = diff_of,
            ))
        state.has_take_zero = True
        print(f"[INFO] Filmstrip restored: {len(state.takes)} historical take(s)")
    else:
        state.has_take_zero = False

    if initial_pins_data:
        state.pins = list(initial_pins_data)


    # Pre-select a Take (e.g. returning from colorize)
    if initial_preview_take_idx is not None:
        entry0 = next((t for t in state.takes if t.index == initial_preview_take_idx), None)
        if entry0 is not None:
            state.preview_take_idx = initial_preview_take_idx

    # --- Restore committed patches from a previous session ------------------
    if initial_patches_data:
        restored_patches, next_pid = _restore_patches_from_session(
            master_scaled, initial_patches_data, sliders)
        state.patches       = restored_patches
        state.next_patch_id = next_pid
        if state.patches:
            print(f"[INFO] Restored {len(state.patches)} local patch(es) from session")

    # --- Restore super-areas from a previous session ------------------------
    if initial_super_areas_data:
        state.super_areas = _restore_super_areas_from_session(initial_super_areas_data)
        if state.super_areas:
            max_said = max(s["super_area_id"] for s in state.super_areas)
            state.next_super_area_id = max_said + 1
            print(f"[INFO] Restored {len(state.super_areas)} super-area(s) from session")

    # Recompute historical take display_inv_gray with restored patches/SAs.
    if state.patches or state.super_areas:
        for take in state.takes:
            if not take.is_new and take.diff_of is None:
                take_sliders = [
                    _Slider(d[0], d[1], d[2], max(d[1], min(d[2], v)), d[4])
                    for d, v in zip(_SLIDER_DEFS, take.global_thresholds)
                ]
                take.display_inv_gray = _compute_composite_inv_gray(
                    master_scaled, take_sliders, state.patches, state.super_areas)
                take.thumbnail = _generate_thumbnail(take.display_inv_gray)

    view = cvview.View(_EDGEMAP_WINDOW, _edgemap_mouse, state, help_section="edgemap",
                       role=cvview.MAIN)

    # Bootstrap — build the first frame; the view sizes the window to fit it.
    _boot_ctrl = _draw_ctrl_panel(
        state.sliders,
        sum(1 for t in state.takes if t.index > 0),
        state.color_idx, state.overlay_on,
        has_take_zero         = state.has_take_zero,
        print_preview_enabled = (state.preview_take_idx is not None),
    )
    state.edge_panel, state.inv_gray_cache = _make_edge_panel(
        state.warped_display, state.sliders, state.color_idx,
        patches=state.patches, super_areas=state.super_areas)
    state.edges_dirty = False
    _bt_h = max(_boot_ctrl.shape[0], state.edge_panel.shape[0], master_panel.shape[0])
    state.main_panel_h = _bt_h
    _boot_info = _draw_info_panel(state, _bt_h)
    _boot_main = [_boot_ctrl, _boot_info, state.edge_panel, master_panel]
    state.window_w = sum(p.shape[1] for p in _boot_main)
    _boot_film  = _make_filmstrip_panel(state, state.window_w)
    boot_frame, boot_regions = _compose("edgemap", [_boot_main, [_boot_film]])
    view.show(boot_frame, boot_regions)
    cv2.waitKey(1)

    try:
        while True:
            # Rebuild panels when dirty
            if (state.edges_dirty and not state.local_mode and not state.merge_mode
                    and not state.diff_armed):
                state.edge_panel, state.inv_gray_cache = _make_edge_panel(
                    state.warped_display, state.sliders, state.color_idx,
                    patches=state.patches, super_areas=state.super_areas)
                if state.overlay_on:
                    state.overlay_panel = _make_overlay_panel(
                        state.warped_display, state.sliders, state.color_idx,
                        patches=state.patches, super_areas=state.super_areas)
                state.edges_dirty = False

            if state.edges_dirty and state.merge_mode:
                state.edge_panel, state.inv_gray_cache = _make_edge_panel(
                    state.warped_display, state.sliders, state.color_idx,
                    patches=state.patches, super_areas=state.super_areas)
                state.edges_dirty = False

            if state.edges_dirty and state.diff_armed and state.diff_b_idx is not None:
                entry_a = next((t for t in state.takes if t.index == state.diff_a_idx), None)
                entry_b = next((t for t in state.takes if t.index == state.diff_b_idx), None)
                if entry_a is not None and entry_b is not None:
                    state.diff_edge_panel, _ = _make_diff_edge_panel(
                        entry_a, entry_b, state.diff_tol, state.color_idx)
                state.edges_dirty = False

            if state.local_dirty:
                if state.local_mode and state.local_mask is not None:
                    state.local_edge_panel = _make_local_edge_panel(
                        state.warped_display, state.sliders, state.local_sliders,
                        state.local_mask, state.color_idx,
                        patches=state.patches, super_areas=state.super_areas,
                        base_inv=state.local_base_inv)
                    if state.local_bbox is not None:
                        state.local_zoom_panel = _make_zoom_panel(
                            state.warped_display, state.local_bbox)
                state.local_dirty = False

            if state.merge_dirty and state.merge_mode:
                state.merge_edge_panel = _make_merge_edge_panel(
                    state.warped_display, state.sliders,
                    state.patches, state.super_areas,
                    state.color_idx, state.merge_active_sa_id)
                state.merge_dirty = False

            # Choose display panels
            if state.merge_mode and state.merge_edge_panel is not None:
                mid_panel   = state.merge_edge_panel
                right_panel = state.master_panel
            elif state.local_mode and state.local_edge_panel is not None:
                mid_panel   = state.local_edge_panel
                right_panel = (state.local_zoom_panel
                               if state.local_zoom_panel is not None
                               else state.master_panel)
            elif (state.diff_armed and state.diff_b_idx is not None
                  and state.diff_edge_panel is not None):
                mid_panel   = state.diff_edge_panel
                right_panel = state.master_panel
            elif state.preview_take_idx is not None:
                entry = next((t for t in state.takes if t.index == state.preview_take_idx), None)
                if entry is not None:
                    mid_panel = _render_inv_gray(entry.display_inv_gray, state.color_idx)
                    # Right panel: overlay of this Take's edges on master, or color version, or master
                    if state.overlay_on:
                        _name, edge_bgr, _bg = _EDGE_COLORS[state.color_idx]
                        ovl = state.warped_display.copy()
                        ovl[entry.display_inv_gray == 0] = edge_bgr
                        right_panel = _add_border(ovl, _BORDER)
                    elif state.preview_color_ver_id is not None:
                        cv_rec = next(
                            (c for c in entry.color_versions
                             if c.get("version_id") == state.preview_color_ver_id), None)
                        if cv_rec is not None and cv_rec.get("thumbnail") is not None:
                            try:
                                th = np.array(cv_rec["thumbnail"], dtype=np.uint8)
                                right_panel = _add_border(
                                    cv2.resize(th, (master_scaled.shape[1], master_scaled.shape[0]),
                                               interpolation=cv2.INTER_LINEAR), _BORDER)
                            except Exception:
                                right_panel = state.master_panel
                        else:
                            right_panel = state.master_panel
                    else:
                        right_panel = state.master_panel
                else:
                    mid_panel   = state.edge_panel
                    right_panel = state.master_panel
            elif state.overlay_on and state.overlay_panel is not None:
                mid_panel   = state.edge_panel
                right_panel = state.overlay_panel
            else:
                mid_panel   = state.edge_panel
                right_panel = state.master_panel

            ctrl_panel = _draw_ctrl_panel(
                state.sliders,
                sum(1 for t in state.takes if t.index > 0),
                state.color_idx,
                state.overlay_on,
                local_mode            = state.local_mode,
                local_sliders         = state.local_sliders or None,
                local_seal            = state.local_seal,
                patch_count           = len(state.patches),
                local_patch_idx       = state.local_patch_idx,
                merge_mode            = state.merge_mode,
                merge_sliders         = state.merge_sliders or None,
                merge_active_sa_id    = state.merge_active_sa_id,
                super_area_count      = len(state.super_areas),
                has_take_zero         = state.has_take_zero,
                print_preview_enabled = (state.preview_take_idx is not None),
            )

            target_h           = max(ctrl_panel.shape[0], mid_panel.shape[0], right_panel.shape[0])
            state.main_panel_h = target_h
            info_panel         = _draw_info_panel(state, target_h)

            main_panels    = [ctrl_panel, info_panel, mid_panel, right_panel]
            state.window_w = sum(p.shape[1] for p in main_panels)
            film_panel     = _make_filmstrip_panel(state, state.window_w)
            frame, regions = _compose("edgemap", [main_panels, [film_panel]])
            view.show(frame, regions)

            # Key handling
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(_EDGEMAP_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                state.done = True
            if view.handle_key(key):
                key = 0xFF                # consumed: matches no binding below

            if key in (ord("t"), ord("T")):
                _do_take(state)

            elif key in (ord("r"), ord("R")):
                if state.local_mode:
                    for sl, iv in zip(state.local_sliders, state.local_init_vals):
                        sl.value = iv
                    state.local_dirty = True
                else:
                    for sl, iv in zip(state.sliders, state.initial_values):
                        sl.value = iv
                    state.edges_dirty = True

            elif key == 27:           # Esc
                if state.diff_armed:
                    state.diff_armed   = False
                    state.diff_a_idx   = None
                    state.diff_b_idx   = None
                    state.edges_dirty  = True
                elif state.local_mode:
                    _exit_local_mode(state)
                    state.edges_dirty = True
                elif state.merge_mode:
                    if state.merge_active_sa_id is not None:
                        _exit_sa_edit(state)
                        state.merge_dirty = True
                    else:
                        state.merge_mode       = False
                        state.merge_edge_panel = None
                        state.edges_dirty      = True
                elif state.preview_take_idx is not None:
                    state.preview_take_idx     = None
                    state.preview_color_ver_id = None
                    state.edges_dirty          = True
                else:
                    state.done = True

            elif key in (ord("m"), ord("M")):
                if not state.local_mode:
                    if state.merge_mode:
                        if state.merge_active_sa_id is not None:
                            _exit_sa_edit(state)
                        state.merge_mode       = False
                        state.merge_edge_panel = None
                        state.edges_dirty      = True
                    elif len(state.patches) >= 1 and state.has_take_zero:
                        state.merge_mode  = True
                        state.merge_dirty = True

            elif key in (ord("l"), ord("L")):
                if state.local_mode:
                    _commit_local_patch(state)
                    _exit_local_mode(state)
                    state.edges_dirty = True

            elif key in (ord("d"), ord("D"), ord("q"), ord("Q")):
                state.done = True

            elif key in (ord("o"), ord("O")):
                if not state.local_mode:
                    state.overlay_on  = not state.overlay_on
                    state.edges_dirty = True

            elif key in (ord("c"), ord("C")):
                state.color_idx = (state.color_idx + 1) % len(_EDGE_COLORS)
                if state.local_mode:
                    state.local_dirty = True
                else:
                    state.edges_dirty = True

            # Handle done -- check for print preview or pin labels re-entry
            if state.done:
                if (state.print_preview_take_idx is not None
                        and out_dir is not None):
                    _run_print_preview(state, out_dir, stem or "output", jpg_quality)
                    state.print_preview_take_idx = None
                    state.done = False
                    continue
                if state.pin_labels_requested and out_dir is not None:
                    _run_pin_labels(state, out_dir, stem or "output", jpg_quality)
                    state.pin_labels_requested = False
                    state.done = False
                    continue
                if state.export_requested and out_dir is not None:
                    _run_export(state, out_dir)
                    state.export_requested = False
                    state.done = False
                    continue
                break


    finally:
        view.close()

    new_takes = [
        {
            "index":             t.index,
            "edges_full":        t.edges_full,
            "display_inv_gray":  t.display_inv_gray,
            "global_thresholds": t.global_thresholds,
            "local_info":        t.local_info,
            "seeded_from":       t.seeded_from,
            "base_image":        t.base_image,
            "patches_snapshot":  t.patches_snapshot,
            "diff_of":           t.diff_of,
        }
        for t in state.takes
        if t.is_new
    ]

    return (new_takes,
            _patches_to_session_data(state.patches),
            _super_areas_to_session_data(state.super_areas),
            state.colorize_take_idx,
            state.pins)