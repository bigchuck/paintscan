"""
layout.py -- every screen dimension of paintscan's dialogs, in one place.

Values are logical pixels of the frame each dialog draws; cvview then fits
that frame to the window (FIT) or shows it 1:1 (SCROLL).  Positions that
follow from these (button rows below slider bands, etc.) are derived in
interact.py and are not listed here.

Override any value in config.json, beside this module:

    "layout": {
        "edgemap":   {"ctrl_w": 320},
        "filmstrip": {"thumb_w": 90, "thumb_h": 90, "slot_w": 98}
    }

Unknown sections or keys are reported once at start-up and ignored.  Run
``python layout.py`` to print the full table with overrides applied, ready
to copy into config.json.

Note: edgemap ctrl_w / info_w / border, filmstrip h and screen os_chrome_h
feed the size the painting is shown at.  Patches in a saved session are
re-flood-filled at that size, so changing them can shift restored patches
slightly.
"""
from __future__ import annotations

import copy
import json

import points

DEFAULTS: dict = {
    "screen": {
        "os_chrome_h": 72,       # height reserved for title bar + taskbar when sizing image panels
    },
    "view": {
        "tip_delay_ms": 500,     # hover time before a tooltip appears
        "tip_font":     0.50,    # tooltip / help popup font scale
        "tip_wrap":     52,      # help popup line length, characters
    },
    "edgemap": {
        "ctrl_w":   300,         # Lab control column
        "info_w":   240,         # info / Take-detail column
        "border":   10,          # white frame around image panels
        "total_h":  772,         # control column height
        "ctrl_top": 38,          # title bar height
        "band_h":   85,          # height of one slider band
        "track_x0": 28,
        "track_x1": 272,
        "handle_r": 9,
        "btn_w":    72,          # RESET / TAKE / DONE
        "btn_h":    34,
        "btn_reset_cx": 50,
        "btn_take_cx":  150,
        "btn_done_cx":  250,
        "oc_btn_w":  116,        # OVL / CLR
        "oc_btn_h":  28,
        "oc_btn_cy": 678,
        "btn_ovl_cx": 75,
        "btn_clr_cx": 220,
        "seal_row_y":    714,
        "seal_minus_cx": 60,
        "seal_plus_cx":  240,
        "seal_btn_w":    38,
        "seal_btn_h":    24,
        "patch_btn_w":   160,    # CLR THIS PATCH
        "clr_ptch_btn_w": 100,   # CLR PTCH
        "merge_btn_cy":  750,
        "merge_btn_w":   100,    # MERGE
        "exit_merge_btn_w": 160, # EXIT MERGE
        "print_btn_w":  200,
        "print_btn_h":  26,
        "print_btn_cy": 784,
        "pin_btn_w":    200,
        "pin_btn_h":    26,
        "pin_btn_cy":   820,
        "info_btn_w":   150,     # info column: OVL / CLR / EXIT LOCAL
        "info_btn_w2":  200,     # info column: PRINT PREVIEW / PIN LABELS / DIFF / EXPORT
        "info_ovl_cy":  185,
        "info_clr_cy":  229,
        "info_pp_cy":   273,
        "info_pin_cy":  317,
        "info_diff_cy": 361,
        "info_tol_cy":  399,
        "info_tol_btn_w": 36,
        "info_tol_btn_h": 24,
        "info_tol_dx":    40,    # TOL -/+ distance from the column centre
        "info_export_cy": 443,
    },
    "filmstrip": {
        "row_h":   108,          # one row (Takes, colour versions)
        "h":       216,          # whole strip
        "slot_w":  82,
        "thumb_h": 76,
        "thumb_w": 74,
        "start_x": 4,
        "btn_w":   64,           # LIVE / SEED
        "btn_h":   32,
        "live_r":  42,           # LIVE centre, from the right edge
        "seed_r":  116,          # SEED centre, from the right edge
        "clr_r":   90,           # COLORIZE centre, from the right edge
        "clr_btn_w": 88,
    },
    "colorize": {
        "ctrl_top": 38,
        "band_h":   110,
        "reset_cx": 75,
        "apply_cx": 225,
        "wide_btn_w": 120,       # SAVE / CLR ALL
    },
    "pins": {
        "ctrl_w": 300,
        "ctrl_h": 720,
        "btn_w":  180,
        "btn_h":  30,
        "y_assign":   95,
        "y_pop":      150,
        "y_clear":    198,
        "y_text":     262,
        "y_font":     338,
        "font_dx":    70,        # font -/+ distance from centre
        "font_btn_w": 40,
        "font_btn_h": 26,
        "y_ret_lbl":  392,
        "y_ret_row0": 414,       # first row of retired-letter buttons
        "ret_btn_w":  34,
        "ret_btn_h":  22,
        "ret_step_x": 38,
        "ret_step_y": 28,
        "ret_per_row": 7,
        "ret_rows":   2,
        "y_import":   504,
        "y_save_e":   568,
        "y_save_c":   612,
        "y_done":     680,
        "pick_y0":    80,        # centre of the first session row
        "pick_step":  52,
        "pick_rows":  9,
        "pick_w":     270,
        "pick_h":     44,
        "page_y":     600,       # session page < > buttons
        "page_dx":    70,
        "page_btn_w": 60,
        "page_btn_h": 26,
        "y_confirm":  200,       # CONFIRM REPLACE
        "y_cancel":   250,
        "y_browse":   636,
    },
    "preview": {
        "ctrl_w": 300,
        "disp_h": 700,           # target height of the two image panels
        "gray_slider_y":  80,
        "gamma_slider_y": 118,
        "floor_slider_y": 156,
        "thick_slider_y": 194,
        "slider_inset":   20,    # track starts / ends this far from the column edges
        "border_btn_cy":  264,
        "gray_btn_cy":    302,
        "ovl_btn_cy":     340,
        "save_btn_cy":    414,
        "close_btn_cy":   456,
        "btn_w": 180,
        "btn_h": 30,
    },
    "export": {
        "ctrl_w":   300,
        "ctrl_top": 38,
        "disp_h":   700,         # target height of the two image panels
        "band_h":   58,
        "handle_r": 9,
        "tab_w":    70,
        "tab_h":    22,
        "tab_cy":   17,
        "tab_region_cx": 186,
        "tab_sketch_cx": 262,
        "btn_w":    200,
        "btn_h":    30,
    },
}


def _load_overrides() -> dict:
    raw = points.load_config().get("layout", {})
    if not isinstance(raw, dict):
        print("[WARN] config.json 'layout' is not an object -- ignored")
        return {}
    out: dict = {}
    for sec, vals in raw.items():
        if sec not in DEFAULTS or not isinstance(vals, dict):
            print(f"[WARN] config.json layout: unknown section {sec!r} -- ignored")
            continue
        for key, val in vals.items():
            if key not in DEFAULTS[sec]:
                print(f"[WARN] config.json layout.{sec}: unknown key {key!r} -- ignored")
                continue
            default = DEFAULTS[sec][key]
            try:
                val = type(default)(val)
                if isinstance(val, bool) or val < 0:
                    raise ValueError
            except (TypeError, ValueError):
                print(f"[WARN] config.json layout.{sec}.{key} = {val!r} is not a "
                      f"non-negative number -- using {default}")
                continue
            out.setdefault(sec, {})[key] = val
    return out


_OVERRIDES = _load_overrides()


def get(section: str, key: str):
    """The value for section.key: config.json override, else the default."""
    return _OVERRIDES.get(section, {}).get(key, DEFAULTS[section][key])


def merged() -> dict:
    out = copy.deepcopy(DEFAULTS)
    for sec, vals in _OVERRIDES.items():
        out[sec].update(vals)
    return out


if __name__ == "__main__":
    print(json.dumps({"layout": merged()}, indent=2))
