"""ZED Mini camera stand, SYMMETRIC candidate (review/codex_to_claude_011.md + 013.md, configs/project_scope.json). Round 9.

Reuses the validated part builders and checkers of cad/build_cad.py (cradle, angle blocks, tubes, pins, cable clip,
Scene, sweeps, retention, pad contacts, view check, manifest rebuild) and adds:
  * clamp_base: ONE desk-edge C-clamp on the centreline with the post boss on its top arm and a wedge on an inclined
    bottom arm. Round 9 retention (FR7-01/02/03): the wedge carries side flanges that hang over the arm (lateral
    capture); VERTICAL snap pins from below through fully enclosed bores (centre row + mirror pair row, effective
    5 mm pitch) stand behind the wedge heel (back-out stop, radial capture by the bore, pull-out capture by the snap
    shoulder behind the arm top face). Every desk thickness in the declared range is checked (0.5 mm steps and both
    sides of every hole-switch threshold): zero installed interference, +Y back-out blocked, +-X exit blocked, pin
    radial/pull-out escape blocked, free play and stop height within limits, insertion/release path clear.
  * t_head: one printed symmetric head on the column (post pocket from below, forward arm, yoke + two prongs
    carrying a centred 30 mm bar); the existing angle block / cradle set sits at the bar centre on the symmetry plane.
  * free-state TPU pad parts bound by the BOM, installed-state references in the assembly (FR5-02).
  * symmetry check: main-structure instances coincide with their mirror image about x = camera.x; clamp, column,
    bar and camera centres lie on the plane. Declared local asymmetries: USB side cable clip / plug envelope.
  * per-part BOM with qty, bbox, volume, mass estimate, print orientation, support need and assembly step.

Writes cad/camera_stand/out/{stl,step,drawings}/..., parts_manifest.json, mesh_report.json, assembly_manifest.json,
assembly_sequence.json, bom.json, interference_report.json. Exit 0 only if every gate passes.
The round-7 one-sided candidate and the old full-bench generator/outputs are history (git), not rebuilt here.

Run:  .venv-cad\\Scripts\\python.exe cad\\camera_stand\\build_camera_stand.py
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import cadquery as cq
from cadquery import exporters

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "cad"))
import build_cad as B  # noqa: E402  (part builders, Scene, checks; it has no import side effects)

OUT = HERE / "out"
B.OUT = OUT                     # Scene.export writes drawings under B.OUT
S = json.loads((HERE / "stand_parameters.json").read_text(encoding="utf-8"))
D, L = B.D, B.L
C, PIN_D, PIN_HEAD_D, PIN_HEAD_H = B.C, B.PIN_D, B.PIN_HEAD_D, B.PIN_HEAD_H
box, cyl_x, cyl_y, cyl_z, place, add, PARTS = B.box, B.cyl_x, B.cyl_y, B.cyl_z, B.place, B.add, B.PARTS
L["shared_workspace_mm"]["z_top"] = 0.0      # no platform any more: the workspace lies on the desk top
REL = "cad/camera_stand/out"
SHOULDER = B.SNAP["barb_lead_in"] + B.SNAP["barb_length"]
TOL = 0.01


# ============================================================================= 2-D helpers
def hull2d(pts):
    """Convex hull (monotone chain) of (y, z) points, counter-clockwise."""
    pts = sorted(set((round(y, 6), round(z, 6)) for y, z in pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def prism_yz(pts, x0, x1):
    """Extrude a (y, z) polygon along X from x0 to x1."""
    return cq.Workplane("YZ").polyline(list(pts)).close().extrude(x1 - x0).translate((x0, 0, 0))


# ============================================================================= new parts
def build_clamp_base() -> dict:
    """Desk-edge C-clamp (local frame: x centred, y=0 at the desk edge face, arms toward +y = into the desk, z=0 desk top)."""
    c, dk = S["clamp"], S["desk"]
    W, Lt, Lb = c["width_x"], c["top_arm_depth"], c["bottom_arm_depth"]
    tt, tw, tb = c["top_arm_thickness"], c["web_thickness"], c["bottom_arm_thickness"]
    s, t0, wl = c["wedge_slope"], c["wedge_min_thickness"], c["wedge_length"]
    t_lo, t_hi = dk["thickness_range_design"]
    if abs(t0 - (t_hi - t_lo)) > 1e-9:
        raise ValueError(f"wedge_min_thickness must equal the desk range span: {t0} != {t_hi} - {t_lo}")
    travel = (t_hi - t_lo) / s
    if travel + wl > Lb + 1e-9:
        raise ValueError("bottom_arm_depth too short for the wedge travel + wedge length")
    z_face0 = -t_hi                                  # arm face at the web clears the THICKEST desk

    def z_arm(y):
        return z_face0 - s * y

    z_bot = z_arm(Lb) - tb
    pts = [(-tw, tt), (Lt, tt), (Lt, 0), (0, 0), (0, z_arm(0)), (Lb, z_arm(Lb)), (Lb, z_bot), (-tw, z_bot)]
    body = prism_yz(pts, -W / 2, W / 2)
    bs, bh, sd, yb = c["boss"], c["boss_height"], c["socket_depth"], c["socket_centre_y"]
    po = D["post"]["outer"]
    body = body.union(box(bs, bs, bh).translate((0, yb, tt)))
    body = body.cut(box(po + 2 * C, po + 2 * C, sd + 0.01).translate((0, yb, tt + bh - sd)))
    boss_pin_z = tt + bh - sd + 10
    body = body.cut(cyl_y(PIN_D + 2 * C, bs + 2, z=boss_pin_z).translate((0, yb, 0)))
    # vertical stop-pin bores (fully enclosed): centre row + mirror pair row
    holes = [("centre", 0.0, y) for y in c["stop_pin_centre_row_y"]] + [("pair", sx * c["stop_pin_pair_row_x"], y) for y in c["stop_pin_pair_row_y"] for sx in (-1, 1)]
    for _, x, y in holes:
        if y + PIN_D / 2 + C > Lb - 1.5:
            raise ValueError(f"stop pin hole y={y} too close to the arm tip")
        body = body.cut(cyl_z(PIN_D + 2 * C, (z_arm(y) + 1) - (z_bot - 1), x=x, y=y, z0=z_bot - 1))
    shaft = c["stop_pin_shaft"]
    z_tip = z_bot + shaft                             # tip height when the head sits against the arm bottom
    crest_min = min(z_tip - z_arm(y) for _, _, y in holes)
    if crest_min < SHOULDER + B.MIN_ENGAGE:
        raise ValueError(f"stop pin shaft too short: crest above the arm face {crest_min:.2f} < shoulder {SHOULDER} + {B.MIN_ENGAGE}")
    if z_tip > -t_hi - 1:
        raise ValueError("stop pin tip would reach the thickest desk's underside")
    add("clamp_base", body, group="stand", color="foot", printed=True, material="PETG candidate",
        boss_pin_z=boss_pin_z, stop_pin_holes=[[k, x, y, round(z_arm(y), 4)] for k, x, y in holes], stop_pin_tip_z=z_tip, arm_face_z_at_web=z_face0, arm_slope=s,
        arm_bottom_z=z_bot, desk_range=[t_lo, t_hi],
        note=f"single centred desk-edge clamp; carries the post boss; wedge on the inclined bottom arm; desk thickness range {t_lo}-{t_hi} mm (nominal {dk['thickness_nominal']}): "
             f"thinnest = wedge fully in at the web, thickest = wedge {travel:.0f} mm out; vertical snap stop pins from below (centre row {c['stop_pin_centre_row_y']}, pair row +-{c['stop_pin_pair_row_x']} {c['stop_pin_pair_row_y']}); pending_measurement: desk thickness/edge profile")
    # wedge: flat top (z=0), inclined underside, side flanges hanging over the arm (lateral capture)
    ft, fd, fc = c["wedge_flange_thickness"], c["wedge_flange_depth"], c["wedge_flange_clearance"]
    x_in = W / 2 + fc
    x_out = x_in + ft
    body_pts = [(0, 0), (wl, 0), (wl, -(t0 + s * wl)), (0, -t0)]
    fl_pts = [(0, -t0), (wl, -(t0 + s * wl)), (wl, -(t0 + s * wl) - fd), (0, -t0 - fd)]
    wedge = prism_yz(body_pts, -x_out, x_out).union(prism_yz(fl_pts, x_in, x_out)).union(prism_yz(fl_pts, -x_out, -x_in))
    add("clamp_wedge", wedge, group="stand", color="brace", printed=True, material="PETG candidate", heel_thickness=t0 + s * wl, thin_end_thickness=t0, flange=[ft, fd, fc], width_over_flanges=2 * x_out,
        note="flanged wedge: inserted thin-end-first from the arm tip toward the web until it jams; flanges ride the arm's side faces (no sideways exit); the vertical stop pin(s) behind its heel block backing out; release = squeeze the pin tines above the arm face, push the pin down, slide the wedge out toward the tip")
    add("clamp_wedge_NO_FLANGE_negative_control", prism_yz(body_pts, -(W / 2 - 1), W / 2 - 1), group="negative_control", color="brace", printed=False, note="checker negative control: wedge without flanges must leave sideways")
    add("pin_stop_24", B.snap_pin_solid(PIN_D, shaft, PIN_HEAD_D, PIN_HEAD_H), group="stand", color="pin", shaft=shaft, note="vertical wedge stop pin: inserted from below through the bottom arm, snap tip above the arm face")
    return {"z_arm": z_arm, "z_bot": z_bot, "boss_pin_z": boss_pin_z, "holes": holes, "z_tip": z_tip, "shaft": shaft, "t_lo": t_lo, "t_hi": t_hi, "s": s, "t0": t0, "wl": wl, "Lb": Lb, "Lt": Lt, "W": W,
            "x_in": x_in, "x_out": x_out, "fd": fd, "body_pts": body_pts, "fl_pts": fl_pts, "yb": yb, "boss_top": tt + bh, "socket_depth": sd, "tt": tt, "travel": travel}


def wedge_y_start(cl: dict, t_desk: float) -> float:
    """y of the wedge thin end (clamp frame): its top touches the desk underside and its underside the arm face."""
    return (t_desk - cl["t_lo"]) / cl["s"]


def stop_pins_for_thickness(cl: dict, t_desk: float) -> dict:
    """First hole (centre or mirror pair) fully behind the wedge heel; play and stop height; the stop height is the pin tip
    above the arm face AT THE HEEL (independent of the chosen hole because the tip height is absolute)."""
    c = S["clamp"]
    y_h = wedge_y_start(cl, t_desk) + cl["wl"]
    r = PIN_D / 2 + C
    cands = sorted({(y, "centre") for y in c["stop_pin_centre_row_y"]} | {(y, "pair") for y in c["stop_pin_pair_row_y"]})
    for y, kind in cands:
        if y - r >= y_h + c["stop_pin_selection_margin"]:
            xs = [0.0] if kind == "centre" else [-c["stop_pin_pair_row_x"], c["stop_pin_pair_row_x"]]
            return {"found": True, "kind": kind, "hole_y": y, "xs": xs, "heel_y": round(y_h, 4), "backout_play_mm": round(y - r - y_h, 4),
                    "stop_height_mm": round(cl["z_tip"] - cl["z_arm"](y_h), 4), "crest_above_face_at_hole_mm": round(cl["z_tip"] - cl["z_arm"](y), 4)}
    return {"found": False, "heel_y": round(y_h, 4)}


def hole_switch_thresholds(cl: dict) -> list[float]:
    """Desk thicknesses at which the selected hole changes (heel + margin == hole - r)."""
    c = S["clamp"]
    r = PIN_D / 2 + C
    ys = sorted(set(c["stop_pin_centre_row_y"]) | set(c["stop_pin_pair_row_y"]))
    out = []
    for y in ys:
        t = cl["t_lo"] + cl["s"] * (y - r - c["stop_pin_selection_margin"] - cl["wl"])
        if cl["t_lo"] < t < cl["t_hi"]:
            out.append(round(t, 4))
    return out


def wedge_sweep_y(cl: dict, travel: float) -> cq.Workplane:
    """Exact volume swept by the flanged wedge moving +y by `travel` (part frame): each X-prism component is convex in YZ,
    so its sweep is the prism of the hull of the polygon and its translate."""
    def sw(pts):
        return hull2d(list(pts) + [(y + travel, z) for y, z in pts])
    return prism_yz(sw(cl["body_pts"]), -cl["x_out"], cl["x_out"]).union(prism_yz(sw(cl["fl_pts"]), cl["x_in"], cl["x_out"])).union(prism_yz(sw(cl["fl_pts"]), -cl["x_out"], -cl["x_in"]))


def wedge_sweep_x(cl: dict, travel: float, pts_body=None, x_half=None) -> cq.Workplane:
    """Exact volume swept by the wedge moving along X by `travel` (sign = direction)."""
    lo, hi = min(0.0, travel), max(0.0, travel)
    if pts_body is not None:                           # plain (negative-control) wedge
        return prism_yz(pts_body, -x_half + lo, x_half + hi)
    return (prism_yz(cl["body_pts"], -cl["x_out"] + lo, cl["x_out"] + hi)
            .union(prism_yz(cl["fl_pts"], cl["x_in"] + lo, cl["x_out"] + hi))
            .union(prism_yz(cl["fl_pts"], -cl["x_out"] + lo, -cl["x_in"] + hi)))


def build_t_head() -> dict:
    """Symmetric head on top of the column: post-plug pocket from below, forward arm, yoke + prongs, centred 30 mm bar."""
    h, po, cb = S["t_head"], D["post"], D["crossbar"]
    po_inner = po["outer"] - 2 * po["wall"]
    bs, bh = h["boss"], h["boss_height"]
    head = box(bs, bs, bh)
    F = h["forward_offset"]
    cb_o = cb["outer"]
    arm_len = F + cb_o / 2
    # the arm is TWO rails (centre gap = post pin exit): the Y-axis post pin leaves the boss front face between them
    rail_w, gap = h["arm_rail_width_x"], h["arm_rail_gap_x"]
    for sx in (-1, 1):
        head = head.union(box(rail_w, arm_len, h["arm_height"]).translate((sx * (gap / 2 + rail_w / 2), -arm_len / 2, h["arm_z0"])))
    yz0, yt = h["yoke_z0"], h["yoke_thickness"]
    head = head.union(box(h["yoke_span_x"], cb_o, yt).translate((0, -F, yz0)))
    bar_z0 = bh
    for sx in (-1, 1):
        head = head.union(box(h["prong_width_x"], cb_o, bar_z0 - (yz0 + yt)).translate((sx * h["prong_x"], -F, yz0 + yt)))
    head = head.union(box(h["bar_length"], cb_o, cb_o).translate((0, -F, bar_z0)))
    bar_axis_z = bar_z0 + cb_o / 2
    for hx in h["bar_hole_x"]:
        head = head.cut(cyl_y(PIN_D + 2 * C, cb_o + 2, x=hx, z=bar_axis_z).translate((0, -F, 0)))
    # pocket and pin hole LAST so the arm union cannot refill them
    head = head.cut(box(po_inner + 2 * C, po_inner + 2 * C, po["plug_length"] + C).translate((0, 0, -0.01)))
    head = head.cut(cyl_y(PIN_D + 2 * C, bs + 2, z=h["post_pin_z"]))
    if h["arm_z0"] + h["arm_height"] > bar_z0 - 1.5:
        raise ValueError("arm top must stay below the bar bottom (saddle legs)")
    if h["prong_x"] - h["prong_width_x"] / 2 < D["angle_block"]["size_x"] / 2 + 2:
        raise ValueError("prongs would collide with the camera saddle")
    add("t_head", head, group="stand", color="connector", printed=True, material="PETG candidate", bar_axis_z=bar_axis_z, bar_y=-F, bar_hole_x=h["bar_hole_x"],
        note="symmetric T-head: pocket for the top post plug (pinned along Y at post_pin_z), forward arm, yoke + two prongs outside the saddle, centred 30 mm bar with Y holes at bar_hole_x")
    return {"bar_axis_z": bar_axis_z, "bar_y": -F, "boss": bs, "post_pin_z": h["post_pin_z"]}


def build_free_pads(cr: dict) -> dict:
    """FR5-02: manufacturable FREE-state pads; the installed-state pads stay as assembly references with an explicit mapping."""
    z = D["zed_cradle"]
    pad, pad_free, pk = cr["pad_installed"], cr["pad_free"], cr["rear_pocket"]
    cav_L = cr["cav_L"]
    bar_w = z["retention_bar"]["width"]
    mat = S["pads"]["material"]
    specs = {
        "soft_pad_floor": ("soft_pad_floor_free", box(cav_L - 2 * C, cr["y_rear_in"] - cr["y_cam_front"] - 0.2, pad_free), "z", pad_free, pad),
        "soft_pad_rear": ("soft_pad_rear_free", box(cav_L - 2 * C - 0.4, pad_free + pk, z["camera_envelope_LxDxH"][2]), "y", pad_free + pk, pad + pk),
        "soft_pad_top": ("soft_pad_top_free", box(cav_L - 2 * C - 0.4, bar_w - 2, pad_free + pk), "z", pad_free + pk, pad + pk),
    }
    mapping = {}
    for inst_part, (free_name, wp, axis, free_t, inst_t) in specs.items():
        add(free_name, wp, group="zed", color="pad", printed=True, material=mat, thickness_axis=axis, free_thickness=free_t, installed_thickness=inst_t,
            compression_mm=round(free_t - inst_t, 3), installed_reference_part=inst_part, note="FREE-state manufacturing part (print this); compressed in the assembly by compression_mm")
        meta = PARTS[inst_part][1]
        meta.update(printed=False, status="installed_compressed_reference", manufactured_as=free_name, thickness_axis=axis, material=mat + " (installed-state reference, not a print file)")
        mapping[inst_part] = {"manufactured_as": free_name, "thickness_axis": axis, "free_thickness_mm": free_t, "installed_thickness_mm": inst_t, "compression_mm": round(free_t - inst_t, 3)}
    return mapping


def build_desk_reference() -> None:
    dk = S["desk"]
    add("desk_nominal_reference", box(dk["width_x"], dk["depth_y"], dk["thickness_nominal"]), group="reference", color="tile", printed=False,
        note=f"nominal desk slab {dk['width_x']} x {dk['depth_y']} x {dk['thickness_nominal']} (pending_measurement); top at z=0")


# ============================================================================= stand scene
def stand_scene(cr, blocks, pitch, cl, head):
    cam, col, dk, th = S["camera"], S["column"], S["desk"], S["t_head"]
    t_d = dk["thickness_nominal"]
    po = D["post"]["outer"]
    seg, nseg = col["segment_length"], col["segments"]
    x_c = cam["x"]
    y_edge = dk["depth_y"]
    y_col = y_edge - cl["yb"]
    sc = B.Scene(f"assembly_camera_stand_{int(pitch)}deg")
    sc.add("desk_nominal_reference", "desk_nominal_reference", t=(dk["width_x"] / 2, dk["depth_y"] / 2, -t_d), status="reference")
    sc.add("clamp_base", "clamp_base", t=(x_c, y_edge, 0), rot=(0, 0, 180), status="placeholder_pending_measurement")     # local +y -> global -y
    y_s = wedge_y_start(cl, t_d)
    sc.add("clamp_wedge", "clamp_wedge", t=(x_c, y_edge - y_s, -t_d), rot=(0, 0, 180), status="placeholder_pending_measurement", wedge_y_start_local=y_s)
    sel = stop_pins_for_thickness(cl, t_d)
    assert sel["found"], sel
    for i, x in enumerate(sel["xs"]):
        sc.add(f"pin_stop_{i}", "pin_stop_24", t=(x_c - x, y_edge - sel["hole_y"], cl["z_tip"]), rot=(180, 0, 0), stop_hole=[sel["kind"], x, sel["hole_y"]])   # tip up, head under the arm
    z_bot = [cl["boss_top"] - cl["socket_depth"] + i * seg for i in range(nseg)]
    for i, zb in enumerate(z_bot):
        sc.add(f"post_{i + 1}", "post_segment_150", t=(x_c, y_col, zb + seg / 2), rot=(0, -90, 0))
    sc.add("pin_boss", "pin_foot_62", t=(x_c, y_col + S["clamp"]["boss"] / 2 - 62, cl["boss_pin_z"]), rot=(-90, 0, 0))
    for i in range(1, nseg):
        sc.add(f"pin_post_joint_{i}", "pin_tube_52", t=(x_c, y_col + po / 2 - 52, z_bot[i] + 10), rot=(-90, 0, 0))
    z_head = z_bot[-1] + seg
    sc.add("t_head", "t_head", t=(x_c, y_col, z_head))
    sc.add("pin_head_post", "pin_conn_68", t=(x_c, y_col + head["boss"] / 2 - 68, z_head + head["post_pin_z"]), rot=(-90, 0, 0))
    y_bar = y_col + head["bar_y"]
    z_axis = z_head + head["bar_axis_z"]
    mount, mrep = B.camera_mount_scene(pitch, cr, blocks[pitch], origin=(x_c, y_bar, z_axis), name="camera_mount_in_stand", include_crossbar=False)
    for inst in mount.instances:
        sc.instances.append(dict(inst, instance="cam_" + inst["instance"]))
        sc.solids["cam_" + inst["instance"]] = mount.solids[inst["instance"]]
    clip_x = x_c + th["cable_clip_hole_x"]
    oy_clip = PARTS["cable_clip"][1]["outer_y"]
    cb_o = D["crossbar"]["outer"]
    sc.add("cable_clip", "cable_clip", t=(clip_x, y_bar, z_axis - cb_o / 2))
    sc.add("pin_cable_clip", "pin_long_60", t=(clip_x, y_bar + oy_clip / 2 - 60, z_axis), rot=(-90, 0, 0))
    for inst in sc.instances:
        inst["stl"], inst["step"] = f"{REL}/stl/{inst['part']}.stl", f"{REL}/step/{inst['part']}.step"
    skip = {frozenset(("cam_" + p_, "cam_camera_envelope_nominal")) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")}
    skip |= {frozenset(("cam_soft_pad_top", "cam_retention_bar")), frozenset(("cam_soft_pad_floor", "cam_cradle")), frozenset(("cam_soft_pad_rear", "cam_cradle"))}
    report = {
        "symmetry_plane_x": x_c, "column_x": x_c, "column_y": y_col, "camera_x": mrep["camera_centre_mm"][0], "bar_y": y_bar, "bar_axis_z": round(z_axis, 3), "head_bottom_z": z_head, "post_bottoms_z": z_bot,
        "forward_offset_mm": -head["bar_y"], "achieved_camera_centre_mm": mrep["camera_centre_mm"], "camera_height_above_desk_mm": round(mrep["camera_centre_mm"][2], 2),
        "desk_edge_y": y_edge, "wedge_y_start_local_nominal": y_s, "stop_pins_nominal": sel, "pitch_deg": pitch,
        "skip_pairs": sorted(sorted(p_) for p_ in skip), "skip_pairs_reason": "intended pad contacts are checked by distance/penetration in camera_mount_checks",
    }
    report["pairwise"] = sc.pairwise_interference(skip_pairs=skip)
    report["camera_mount_checks"] = mrep
    report["view_check"] = {f"{p}deg": B.view_check(mrep["camera_centre_mm"], p) for p in S["camera"]["pitch_options_deg"]}
    report["view_check_default_pass"] = report["view_check"][f"{pitch}deg"]["all_workspace_corners_visible"]
    return sc, report, skip


def assembly_steps(sc):
    names = [i["instance"] for i in sc.instances]

    def pick(*prefixes):
        return [n for n in names if any(n.startswith(p) for p in prefixes)]

    seq = [
        {"step": 0, "title": "reference: desk", "instances": ["desk_nominal_reference"], "note": "existing desk; the robot bases keep their original clamps and are not part of this stand"},
        {"step": 1, "title": "clamp body over the rear desk edge (centreline)", "instances": ["clamp_base"], "note": "top arm on the desk top, web against the edge; the inclined bottom arm under the desk"},
        {"step": 2, "title": "wedge", "instances": ["clamp_wedge"], "note": "slide in thin-end-first from the arm tip toward the web, flanges over the arm sides, until it jams (position depends on desk thickness)"},
        {"step": 3, "title": "stop pin(s)", "instances": pick("pin_stop_"), "note": "vertical snap pin(s) from below through the first free bore behind the heel (centre hole or the +-15 pair); tips stand above the arm face"},
        {"step": 4, "title": "post 1 + boss pin", "instances": ["post_1", "pin_boss"], "note": "socket end of post 1 into the boss pocket; snap pin from +Y through boss and post"},
        {"step": 5, "title": "posts 2..n + joint pins", "instances": pick("post_2", "post_3", "pin_post_joint_"), "note": "plug up; snap pins from +Y"},
        {"step": 6, "title": "T-head + pin", "instances": ["t_head", "pin_head_post"], "note": "pocket over the top plug, bar toward the workspace; snap pin from +Y"},
        {"step": 7, "title": "camera angle block", "instances": pick("cam_angle_block", "cam_pin_block_crossbar"), "note": "full-wrap saddle at the bar centre hole; snap pin from +Y"},
        {"step": 8, "title": "cradle + lock pin", "instances": ["cam_cradle", "cam_pin_dovetail_lock"], "note": "slide the cradle onto the dovetail (+X); lock pin from the EMPTY cavity"},
        {"step": 9, "title": "pads + camera + bar + ear pins", "instances": ["cam_soft_pad_floor", "cam_soft_pad_rear", "cam_camera_envelope_nominal", "cam_soft_pad_top", "cam_retention_bar", "cam_pin_ear_left", "cam_pin_ear_right", "cam_usb_plug_envelope"],
         "note": "floor and rear pads, camera; the FREE-state top pad (2.5 mm) is seated in the bar's underside pocket and the bar + pad slide in from +X through the ear notches and wall slots, pre-compressing the pad from the moment it enters the ear notch (~0.2 mm) to the full 0.5 mm over the camera top (FR14-01 channel; force/friction untested); then the ear snap pins from above; USB plug on the +X side last"},
        {"step": 10, "title": "cable clip + pin", "instances": ["cable_clip", "pin_cable_clip"], "note": "strain relief on the +X bar hole (declared local asymmetry); snap pin from +Y"},
    ]
    covered = {n for st in seq for n in st["instances"]}
    seq.append({"step": 11, "title": "unassigned (must be empty)", "instances": sorted(set(names) - covered), "note": ""})
    return seq


# ============================================================================= wedge + pin checks (FR5-01 / FR7-01 / FR7-02 / FR7-03)
def _evaluate_case(sc, cl, t_d, pins_override=None, wedge_part="clamp_wedge", lateral_only=False):
    dk, c = S["desk"], S["clamp"]
    by_name = {i["instance"]: i for i in sc.instances}
    clamp_inst = by_name["clamp_base"]
    rot, t_clamp = tuple(clamp_inst["rotation_deg_xyz"]), tuple(clamp_inst["translation_mm"])
    x_c, y_edge = t_clamp[0], t_clamp[1]
    clamp = sc.solids["clamp_base"]
    y_s = wedge_y_start(cl, t_d)
    sel = stop_pins_for_thickness(cl, t_d)
    case = {"wedge_y_start_local": round(y_s, 4), "wedge_on_arm": (y_s >= -1e-9) and (y_s + cl["wl"] <= cl["Lb"] + 1e-9), "pins": sel}
    if not sel["found"]:
        case["pass"] = False
        return case
    if pins_override is None:
        pins = [place(PARTS["pin_stop_24"][0], (180, 0, 0), (x_c - x, y_edge - sel["hole_y"], cl["z_tip"])) for x in sel["xs"]]
    else:
        pins = pins_override

    def placed(wp):
        return place(wp.translate((0, y_s, -t_d)), rot, t_clamp)

    wedge = placed(PARTS[wedge_part][0])
    desk = place(box(dk["width_x"], dk["depth_y"], t_d), (0, 0, 0), (dk["width_x"] / 2, dk["depth_y"] / 2, -t_d))
    lateral = {}
    for sx in (-1, 1):
        for T in (2.0, 80.0):
            if wedge_part == "clamp_wedge":
                sw = placed(wedge_sweep_x(cl, sx * T))
            else:
                sw = placed(wedge_sweep_x(cl, sx * T, pts_body=cl["body_pts"], x_half=cl["W"] / 2 - 1))
            lateral[f"{'+' if sx > 0 else '-'}X_{int(T)}mm"] = round(B.intersect_volume(sw, clamp, f"lateral{t_d}"), 3)
    case["lateral_sweep_hits_clamp_mm3"] = lateral
    case["lateral_exit_blocked"] = all(v > 1.0 for v in lateral.values())
    if lateral_only:
        return case
    v_pin = sum(B.intersect_volume(wedge, p, f"wedge{t_d}|pin") for p in pins)
    v_clamp = B.intersect_volume(wedge, clamp, f"wedge{t_d}|clamp")
    v_desk = B.intersect_volume(wedge, desk, f"wedge{t_d}|desk")
    v_pin_clamp = sum(B.intersect_volume(p, clamp, f"pin{t_d}|clamp") for p in pins)
    t_exit = cl["Lb"] + 10 - y_s
    hull_exit = placed(wedge_sweep_y(cl, t_exit))
    blocked = sum(B.intersect_volume(hull_exit, p, f"backout{t_d}|pin") for p in pins)
    t_play = max(sel["backout_play_mm"] - 0.2, 0.0)
    hull_play = placed(wedge_sweep_y(cl, t_play))
    play_free = sum(B.intersect_volume(hull_play, p, f"play{t_d}|pin") for p in pins)
    ins = {}
    for n, s_ in sc.solids.items():
        if n in ("clamp_wedge",) or n.startswith("pin_stop_"):
            continue
        s_ = desk if n == "desk_nominal_reference" else s_
        v = B.intersect_volume(hull_exit, s_, f"insert{t_d}|{n}")
        if not (v == v and v <= TOL):
            ins[n] = round(v, 3)
    # pin capture: radial (+-X, +-Y by 2 mm) and pull-out (-Z by 5 mm: barbs meet the bore) must hit the clamp
    cap = {}
    pull = sel["crest_above_face_at_hole_mm"] + 0.5          # pull the pin down until its barbs are fully inside the bore
    for lbl, d in (("+X2", (2, 0, 0)), ("-X2", (-2, 0, 0)), ("+Y2", (0, 2, 0)), ("-Y2", (0, -2, 0)), (f"pull-Z{pull:.1f}", (0, 0, -pull))):
        cap[lbl] = round(sum(B.intersect_volume(p.translate(d), clamp, f"pincap{t_d}{lbl}") for p in pins), 3)
    case.update({
        "installed_interference_mm3": {"wedge_pins": round(v_pin, 4), "wedge_clamp": round(v_clamp, 4), "wedge_desk": round(v_desk, 4), "pins_clamp": round(v_pin_clamp, 4)},
        "backout_to_exit_blocked_by_pins_mm3": round(blocked, 3), "free_play_sweep_hits_pins_mm3": round(play_free, 4),
        "insertion_release_path_without_pins_blocked_by": ins, "pin_escape_blocked_mm3": cap,
        "pass": bool(case["wedge_on_arm"] and v_pin <= TOL and v_clamp <= TOL and v_desk <= TOL and v_pin_clamp <= TOL and blocked > 1.0 and play_free <= TOL and not ins
                     and case["lateral_exit_blocked"] and all(v > 1.0 for v in cap.values())
                     and sel["stop_height_mm"] >= c["min_stop_height_mm"] and sel["backout_play_mm"] <= c["max_backout_play_mm"]),
    })
    return case


def wedge_checks(sc, cl) -> dict:
    dk, c = S["desk"], S["clamp"]
    step = dk["thickness_check_step"]
    ts = set()
    t = cl["t_lo"]
    while t <= cl["t_hi"] + 1e-9:
        ts.add(round(t, 4))
        t += step
    ts.add(dk["thickness_nominal"])
    thresholds = hole_switch_thresholds(cl)
    for th in thresholds:
        ts.add(round(th - 0.01, 4))
        ts.add(round(th + 0.01, 4))
    out = {"desk_thickness_range_mm": [cl["t_lo"], cl["t_hi"]], "nominal": dk["thickness_nominal"], "step": step, "hole_switch_thresholds_mm": thresholds,
           "holes": {"centre_row_y": c["stop_pin_centre_row_y"], "pair_row_y": c["stop_pin_pair_row_y"], "pair_row_x": c["stop_pin_pair_row_x"]},
           "stop_pin_tip_z": cl["z_tip"], "stop_height_formula": "tip_z - arm_face(heel) = const + slope * heel (independent of the selected hole)",
           "min_stop_height_mm": c["min_stop_height_mm"], "max_backout_play_mm": c["max_backout_play_mm"], "cases": {}}
    for t_d in sorted(ts):
        out["cases"][f"{t_d}mm"] = _evaluate_case(sc, cl, t_d)
    stops = [v["pins"]["stop_height_mm"] for v in out["cases"].values() if v["pins"].get("found")]
    plays = [v["pins"]["backout_play_mm"] for v in out["cases"].values() if v["pins"].get("found")]
    out["n_cases"] = len(out["cases"])
    out["min_stop_height_found_mm"] = min(stops) if stops else None
    out["max_backout_play_found_mm"] = max(plays) if plays else None
    out["pass"] = all(v["pass"] for v in out["cases"].values())
    out["release_action"] = "squeeze the stop pin tines above the arm face (through the open +-X sides of the gap behind the heel), push the pin(s) down and out, then slide the wedge out toward the arm tip"
    return out


def install_channel_check(sc, cl) -> dict:
    """codex_015: with wedge and stop pins ABSENT, the clamp must leave a vertical channel of desk thickness + 2 mm (total) between the
    desk top and the bottom-arm face at the web, measured on the exported clamp solid with probe boxes."""
    dk, c = S["desk"], S["clamp"]
    need = dk["thickness_nominal"] + c["install_clearance_total_mm"]
    by_name = {i["instance"]: i for i in sc.instances}
    inst = by_name["clamp_base"]
    rot, t = tuple(inst["rotation_deg_xyz"]), tuple(inst["translation_mm"])
    clamp = sc.solids["clamp_base"]

    def probe(h):
        return place(box(cl["W"] - 0.2, cl["Lb"] - 0.2, h).translate((0, cl["Lb"] / 2, -h)), rot, t)   # channel from the desk top down by h over the whole bottom arm

    v_need = B.intersect_volume(probe(need), clamp, "install_channel_need")
    v_more = B.intersect_volume(probe(need + 0.5), clamp, "install_channel_more")
    return {"required_channel_mm": need, "arm_face_at_web_mm_below_desk_top": -cl["z_arm"](0), "probe_hits_clamp_mm3_at_required": round(v_need, 4), "probe_hits_clamp_mm3_at_required_plus_0_5": round(v_more, 3),
            "pass": v_need <= TOL and v_more > 1.0, "note": "geometric channel only; print shrinkage / desk edge radius unmeasured; the wedge then closes the gap on the real thickness"}


def negative_controls(sc, cl, seq) -> dict:
    out = {}
    a, b = box(10, 10, 10), box(10, 10, 10).translate((5, 0, 0))
    v = B.intersect_volume(a, b, "selftest_overlap")
    out["overlap_detected"] = {"volume_mm3": round(v, 3), "pass": 450 < v < 550}

    class Broken:
        def val(self):
            raise RuntimeError("injected invalid shape")

    n_err = len(B.CHECK_ERRORS)
    v2 = B.intersect_volume(Broken(), a, "selftest_broken")  # type: ignore[arg-type]
    ok2 = math.isnan(v2) and len(B.CHECK_ERRORS) == n_err + 1
    out["broken_shape_reported_as_error"] = {"nan": math.isnan(v2), "error_recorded": len(B.CHECK_ERRORS) == n_err + 1, "pass": ok2}
    if ok2:
        B.CHECK_ERRORS.pop()
    t_d = S["desk"]["thickness_nominal"]
    by_name = {i["instance"]: i for i in sc.instances}
    clamp_inst = by_name["clamp_base"]
    t_clamp = tuple(clamp_inst["translation_mm"])
    sel = stop_pins_for_thickness(cl, t_d)
    # (1) stop pins lowered until their tips are below the arm face -> the back-out check must FAIL
    low = [place(PARTS["pin_stop_24"][0], (180, 0, 0), (t_clamp[0] - x, t_clamp[1] - sel["hole_y"], cl["z_tip"] - (sel["crest_above_face_at_hole_mm"] + 0.5))) for x in sel["xs"]]
    r_low = _evaluate_case(sc, cl, t_d, pins_override=low)
    out["lowered_pins_fail_backout_check"] = {"backout_blocked_mm3": r_low["backout_to_exit_blocked_by_pins_mm3"], "case_pass": r_low["pass"], "pass": r_low["pass"] is False and r_low["backout_to_exit_blocked_by_pins_mm3"] <= TOL}
    # (2) stop pins removed -> the same evaluator must FAIL (blocked volume 0)
    r_none = _evaluate_case(sc, cl, t_d, pins_override=[])
    out["removed_pins_fail_backout_check"] = {"backout_blocked_mm3": r_none["backout_to_exit_blocked_by_pins_mm3"], "case_pass": r_none["pass"], "pass": r_none["pass"] is False and r_none["backout_to_exit_blocked_by_pins_mm3"] <= TOL}
    # (3) wedge without flanges -> lateral sweep must be free -> lateral check FAILS
    r_plain = _evaluate_case(sc, cl, t_d, wedge_part="clamp_wedge_NO_FLANGE_negative_control", lateral_only=True)
    out["flangeless_wedge_fails_lateral_check"] = {"lateral_sweeps_mm3": r_plain["lateral_sweep_hits_clamp_mm3"], "pass": r_plain["lateral_exit_blocked"] is False}
    # (4) bore opened to the side face -> the pin radial escape check must FAIL on that clamp
    c = S["clamp"]
    x_loc, y_loc = sel["xs"][0], sel["hole_y"]
    face_z = cl["z_arm"](y_loc)
    slot = box(cl["W"] / 2 + 1 - abs(x_loc) + 1, PIN_D + 2 * C, (face_z + 1) - (cl["z_bot"] - 1)).translate(((abs(x_loc) + cl["W"] / 2 + 1) / 2 * (1 if x_loc >= 0 else -1) if x_loc != 0 else (cl["W"] / 2 + 1) / 2, y_loc, cl["z_bot"] - 1))
    clamp_open = place(PARTS["clamp_base"][0].cut(slot), tuple(clamp_inst["rotation_deg_xyz"]), t_clamp)
    pin0 = place(PARTS["pin_stop_24"][0], (180, 0, 0), (t_clamp[0] - x_loc, t_clamp[1] - y_loc, cl["z_tip"]))
    esc_dir = (-40, 0, 0) if x_loc >= 0 else (40, 0, 0)      # local +X side opened; global X is mirrored by the 180 deg placement
    v_open = B.intersect_volume(pin0.translate(esc_dir), clamp_open, "neg_open_bore")
    v_closed = B.intersect_volume(pin0.translate((2, 0, 0)), sc.solids["clamp_base"], "neg_closed_bore")
    out["opened_bore_lets_pin_escape"] = {"escape_translation_hits_opened_clamp_mm3": round(v_open, 3), "real_clamp_2mm_hit_mm3": round(v_closed, 3), "pass": v_open <= TOL and v_closed > 1.0}
    # (5) short snap pin -> retention engagement fails (stop pin and a column pin)
    for probe in ("pin_stop_0", "pin_post_joint_1"):
        inst = by_name[probe]
        g = B.pin_geometry(inst)
        d = g["dir_tip_to_head"]
        short = dict(inst, translation_mm=[inst["translation_mm"][i] + d[i] * 10 for i in range(3)])
        r = B.retention_engagement(sc, short, [n for n in sc.solids if n != probe])
        out[f"retention_detects_insufficient_engagement_{probe}"] = {"engagement": r.get("engagement_beyond_exit_face"), "pass": r.get("pass") is False}
    # (6) injected blocker in a pin corridor
    stage_of = {n: st["step"] for st in seq for n in st["instances"]}
    inst = by_name["pin_post_joint_1"]
    g = B.pin_geometry(inst)
    d = g["dir_tip_to_head"]
    blocker = box(20, 20, 20, cz=True).translate(tuple(g["head_outer_face"][i] + d[i] * 20 for i in range(3)))
    tmp = B.Scene("negative")
    tmp.solids = dict(sc.solids, INJECTED_BLOCKER=blocker)
    present = {n for n, s_ in stage_of.items() if s_ <= stage_of["pin_post_joint_1"] and n != "pin_post_joint_1"} | {"INJECTED_BLOCKER"}
    res = tmp.sweep_check("injected blocker", B.approach_corridor(inst), {"pin_post_joint_1"}, only=present)
    out["blocker_blocks_sweep"] = {"pass": any(h["blocked_by"] == "INJECTED_BLOCKER" for h in res["blocked"])}
    # (7) symmetry checker: the REAL check function must flag the REAL angle block with 15 mm shaved off one side (FR9-01)
    blk = _resolve_instance(sc, "cam_angle_block")
    x_p = S["camera"]["x"]
    mutated = dict(sc.solids)
    mutated[blk] = sc.solids[blk].cut(box(15, 200, 200, cz=True).translate((x_p + 30 - 7.5, by_name[blk]["translation_mm"][1], by_name[blk]["translation_mm"][2])))
    rep_stub = {"column_x": x_p, "camera_x": x_p, "symmetry_plane_x": x_p, "pitch_deg": S["camera"]["pitch_default_deg"]}
    r_mut = symmetry_check(sc, rep_stub, solids_override=mutated)
    out["symmetry_check_detects_mutated_angle_block"] = {"instance": blk, "mutated_fraction": r_mut["instances"]["cam_angle_block"]["symmetric_fraction"], "checker_pass": r_mut["pass"], "pass": r_mut["pass"] is False and r_mut["instances"]["cam_angle_block"]["symmetric_fraction"] < 0.9}
    # (8) a configured-but-missing instance must FAIL the check, not be skipped
    without = {k: v for k, v in sc.solids.items() if k != blk}
    r_missing = symmetry_check(sc, rep_stub, solids_override=without)
    out["symmetry_check_fails_on_missing_instance"] = {"missing_required": r_missing["missing_required"], "pass": r_missing["pass"] is False and "cam_angle_block" in r_missing["missing_required"]}
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v)
    return out


def _resolve_instance(sc, name: str) -> str | None:
    """Exact instance name, else the unique instance that starts with `name` + '_' (e.g. cam_angle_block -> cam_angle_block_75deg)."""
    if name in sc.solids:
        return name
    cands = [n for n in sc.solids if n.startswith(name + "_")]
    return cands[0] if len(cands) == 1 else None


def mirror_fraction(solid, plane_x: float, label: str) -> float:
    v = B.volume(solid)
    if not (v == v) or v <= 0:
        return 0.0
    vi = B.intersect_volume(solid, solid.mirror("YZ", basePointVector=(plane_x, 0, 0)), label)
    return (vi / v) if vi == vi else 0.0


def symmetry_check(sc, rep, solids_override: dict | None = None) -> dict:
    """Main-structure instances must coincide with their mirror image about x = camera.x (FR9-01: configured names are resolved
    to the actual variant instance; a configured instance that does not exist FAILS instead of being skipped)."""
    x_p = S["camera"]["x"]
    solids = solids_override if solids_override is not None else sc.solids
    out = {"plane_x": x_p, "instances": {}, "centres_on_plane": {}, "missing_required": []}
    for name in S["symmetry"]["main_structure_instances"]:
        actual = _resolve_instance(sc, name)
        if actual is None or actual not in solids:
            out["missing_required"].append(name)
            out["instances"][name] = {"resolved": None, "pass": False, "reason": "configured instance not found in the scene"}
            continue
        frac = mirror_fraction(solids[actual], x_p, f"sym:{actual}")
        required = name != "cam_cradle"
        out["instances"][name] = {"resolved": actual, "volume_mm3": round(B.volume(solids[actual]), 1), "symmetric_fraction": round(frac, 5), "required": required, "pass": (frac >= 0.995) if required else True}
    for key in ("column_x", "camera_x", "symmetry_plane_x"):
        out["centres_on_plane"][key] = {"x": rep[key], "pass": abs(rep[key] - x_p) < 1e-6}
    by_name = {i["instance"]: i for i in sc.instances}
    for nm in ("clamp_base", "t_head", "cam_angle_block", "cam_cradle"):
        actual = _resolve_instance(sc, nm)
        if actual is None or actual not in by_name:
            out["centres_on_plane"][nm] = {"x": None, "pass": False}
        else:
            out["centres_on_plane"][nm] = {"instance": actual, "x": by_name[actual]["translation_mm"][0], "pass": abs(by_name[actual]["translation_mm"][0] - x_p) < 1e-6}
    out["declared_local_asymmetry"] = S["symmetry"]["declared_local_asymmetry"]
    out["pass"] = not out["missing_required"] and all(v["pass"] for v in out["instances"].values()) and all(v["pass"] for v in out["centres_on_plane"].values())
    return out


# ============================================================================= export / BOM
def export_parts(used: set[str]) -> dict:
    manifest = {}
    for name in sorted(used):
        wp, meta = PARTS[name]
        rec = {k: v for k, v in meta.items() if k != "datums"}
        try:
            stl, step = OUT / "stl" / f"{name}.stl", OUT / "step" / f"{name}.step"
            exporters.export(wp, str(stl), tolerance=0.01, angularTolerance=0.1)
            exporters.export(wp, str(step))
            bb = wp.val().BoundingBox()
            rec.update({"stl": f"{REL}/stl/{name}.stl", "step": f"{REL}/step/{name}.step", "bbox_mm": [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)],
                        "bbox_min": [round(bb.xmin, 2), round(bb.ymin, 2), round(bb.zmin, 2)], "cad_volume_mm3": round(B.volume(wp), 1), "exported": True})
        except Exception:  # noqa: BLE001
            rec.update({"exported": False, "error": traceback.format_exc()})
        manifest[name] = rec
    return manifest


def orientation_for(part: str) -> str:
    o = S["print"]["orientation"]
    if part.startswith("pin_"):
        return o["pins"]
    if part.startswith("angle_block"):
        return o["angle_block"]
    if part.endswith("_free"):
        return o["soft_pad_free"]
    return o.get(part, "see stand_parameters.json print.orientation")


def write_bom(sc, manifest, seq, pad_map) -> dict:
    from collections import Counter, defaultdict

    stage_of = {n: st["step"] for st in seq for n in st["instances"]}
    counts, by_part = Counter(), defaultdict(list)
    for i in sc.instances:
        part = i["part"]
        meta = PARTS[part][1]
        if not meta.get("printed", True):
            if meta.get("manufactured_as"):
                part = meta["manufactured_as"]
            else:
                continue
        counts[part] += 1
        by_part[part].append(i["instance"])
    dens = S["print"]["material_density_g_cm3"]
    goal = S["print"]["max_edge_goal_mm"]
    rows = []
    for part, n in sorted(counts.items()):
        meta, rec = PARTS[part][1], manifest[part]
        mat = meta.get("material", "PETG candidate")
        rho = next((v for k, v in dens.items() if mat.startswith(k.split(" (")[0])), 1.27)
        vol = rec.get("cad_volume_mm3")
        bbox = rec.get("bbox_mm")
        orient = orientation_for(part)
        rows.append({
            "part": part, "qty": n, "material": mat, "group": meta.get("group"), "stl": rec["stl"], "step": rec["step"], "bbox_mm": bbox, "max_edge_mm": max(bbox) if bbox else None,
            "within_200mm_goal": (max(bbox) <= goal) if bbox else None, "volume_mm3_each": vol, "mass_g_each_solid_estimate": round(vol / 1000 * rho, 1) if vol else None,
            "mass_g_total_solid_estimate": round(vol / 1000 * rho * n, 1) if vol else None, "print_orientation": orient,
            "supports": "no" if "no supports" in orient else "yes", "supports_note": "declared from the orientation text; not slicer-verified",
            "assembly_step": sorted({stage_of[i] for i in by_part[part] if i in stage_of}),
            "instances": by_part[part], **({"pad_mapping": pad_map[meta["installed_reference_part"]]} if meta.get("installed_reference_part") else {}),
        })
    total_mass = round(sum(r["mass_g_total_solid_estimate"] or 0 for r in rows), 1)
    bom = {"status": "geometry-only BOM; mass = solid CAD volume x density (upper bound), print settings not chosen; support flags come from the declared orientation, not from a slicer; nothing print-fit or strength validated",
           "max_edge_goal_mm": goal, "parts_over_goal": [r["part"] for r in rows if r["within_200mm_goal"] is False],
           "distinct_printed_parts": len(rows), "printed_instances": sum(r["qty"] for r in rows), "total_mass_g_solid_estimate": total_mass,
           "pad_free_vs_installed": pad_map, "parts": rows}
    (OUT / "bom.json").write_text(json.dumps(bom, indent=2, ensure_ascii=False), encoding="utf-8")
    return bom


def verify_pad_bom(bom: dict) -> dict:
    """FR5-02 closure: read the STL the BOM points to and measure the free thickness along the declared axis."""
    import trimesh

    ax = {"x": 0, "y": 1, "z": 2}
    out = {"checks": [], "pass": True}
    for r in bom["parts"]:
        pm = r.get("pad_mapping")
        if not pm:
            continue
        m = trimesh.load(ROOT / r["stl"], force="mesh")
        measured = float(m.extents[ax[pm["thickness_axis"]]])
        ok = abs(measured - pm["free_thickness_mm"]) <= 0.02 and abs(pm["free_thickness_mm"] - pm["installed_thickness_mm"] - S["pads"]["compression_mm"]) <= 1e-6
        out["checks"].append({"print_part": r["part"], "stl": r["stl"], "axis": pm["thickness_axis"], "stl_thickness_mm": round(measured, 3), "declared_free_mm": pm["free_thickness_mm"],
                              "installed_reference_mm": pm["installed_thickness_mm"], "compression_mm": pm["compression_mm"], "pass": ok})
        out["pass"] = out["pass"] and ok
    out["n"] = len(out["checks"])
    out["pass"] = out["pass"] and out["n"] == 3
    return out


# ============================================================================= main
def main() -> int:
    t0 = time.perf_counter()
    for sub in ("stl", "step", "drawings"):
        d = OUT / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    errors: dict[str, str] = {}
    pitch = S["camera"]["pitch_default_deg"]

    def step(name, fn):
        try:
            r = fn()
            print(f"built {name}")
            return r
        except Exception:  # noqa: BLE001
            errors[name] = traceback.format_exc()
            print(f"FAILED {name}\n{errors[name]}")
            return None

    cr = step("cradle", B.build_cradle)
    pad_map = step("free_pads", lambda: build_free_pads(cr)) if cr else None
    blocks = {p: step(f"angle_block_{p}", lambda p=p: B.build_angle_block(p)) for p in S["camera"]["pitch_options_deg"]}
    step("post", lambda: B.build_tube("post_segment_150", D["post"], "gantry", "post", ln=S["column"]["segment_length"]))
    step("pins", B.build_pins)
    step("cable_clip", B.build_cable_clip)
    step("desk_reference", build_desk_reference)
    cl = step("clamp_base", build_clamp_base)
    head = step("t_head", build_t_head)

    report: dict = {"tolerance_mm3": TOL, "pitch_variants": {}, "stand": None}
    sc, srep, skip, seq, bom, manifest_assembly = None, None, set(), None, None, None
    if cr and all(blocks.values()) and cl and head:
        for p in S["camera"]["pitch_options_deg"]:
            try:
                sc_p, rep_p, skip_p = stand_scene(cr, blocks, p, cl, head)
                sym_p = symmetry_check(sc_p, rep_p)
                report["pitch_variants"][f"{int(p)}deg"] = {"pairwise_pass": rep_p["pairwise"]["pass"], "pairs_checked": rep_p["pairwise"]["pairs_checked"], "interferences": rep_p["pairwise"]["interferences"],
                                                            "symmetry_pass": sym_p["pass"], "symmetry_instances": {k: v.get("resolved") for k, v in sym_p["instances"].items()},
                                                            "camera_mount_scene_pass": rep_p["camera_mount_checks"]["scene_pass"], "camera_centre_mm": rep_p["achieved_camera_centre_mm"],
                                                            "optical_axis_hits_desk_at": rep_p["view_check"][f"{int(p)}deg"]["optical_axis_hits_platform_at"], "all_workspace_corners_visible": rep_p["view_check_default_pass"]}
                print(f"stand @ {p} deg: pairwise={rep_p['pairwise']['pass']} mount={rep_p['camera_mount_checks']['scene_pass']} axis_hit={rep_p['view_check'][f'{int(p)}deg']['optical_axis_hits_platform_at']}")
                if p == pitch:
                    sc, srep, skip = sc_p, rep_p, skip_p
            except Exception:  # noqa: BLE001
                errors[f"stand_{p}"] = traceback.format_exc()
                print(errors[f"stand_{p}"])
        if sc is not None:
            try:
                seq = assembly_steps(sc)
                srep["assembly_sequence_unassigned"] = seq[-1]["instances"]
                srep["staged_pin_sweeps"] = B.staged_pin_sweeps(sc, seq)
                srep["staged_sweeps_pass"] = all(v["pass"] for v in srep["staged_pin_sweeps"].values())
                pin_names = [i["instance"] for i in sc.instances if (i["instance"][4:] if i["instance"].startswith("cam_") else i["instance"]).startswith("pin_") and "shaft" in PARTS[i["part"]][1]]
                by_name = {i["instance"]: i for i in sc.instances}
                srep["retention"] = [B.retention_engagement(sc, by_name[nm], [n for n in sc.solids if n != nm]) for nm in pin_names]
                srep["retention_pass"] = all(r.get("pass") for r in srep["retention"])
                srep["wedge_checks"] = wedge_checks(sc, cl)
                srep["install_channel"] = install_channel_check(sc, cl)
                srep["symmetry"] = symmetry_check(sc, srep)
                srep["negative_controls"] = negative_controls(sc, cl, seq)
                sc.name = "assembly_camera_stand"
                sc.export(OUT / "step" / "assembly_camera_stand.step", {"iso": (1, -1, 0.7), "front": (0, -1, 0.05), "side": (1, 0, 0.05)})
                report["stand"] = srep
                print(f"stand: pairwise={srep['pairwise']['pass']} ({srep['pairwise']['pairs_checked']} pairs, {len(sc.instances)} inst) sweeps={srep['staged_sweeps_pass']} retention={srep['retention_pass']} "
                      f"wedge={srep['wedge_checks']['pass']} ({srep['wedge_checks']['n_cases']} thicknesses) symmetry={srep['symmetry']['pass']} neg={srep['negative_controls']['all_pass']} view={srep['view_check_default_pass']}")
            except Exception:  # noqa: BLE001
                errors["stand_checks"] = traceback.format_exc()
                print(errors["stand_checks"])

    used = {i["part"] for i in sc.instances} if sc else set()
    used |= {v["manufactured_as"] for v in (pad_map or {}).values()}
    used |= {f"angle_block_{int(p)}deg" for p in S["camera"]["pitch_options_deg"]}
    used |= {"clamp_wedge_NO_FLANGE_negative_control", "zed_cradle_NO_PAD_CHANNEL_negative_control"} & set(PARTS)
    manifest = export_parts(used)
    mesh = B.mesh_checks(manifest)
    goal = S["print"]["max_edge_goal_mm"]
    size_goal = {n: {"max_edge_mm": max(r["bbox_mm"]), "within_goal": max(r["bbox_mm"]) <= goal} for n, r in manifest.items() if r.get("exported") and r.get("printed", True)}
    rebuild, pad_check = None, None
    if sc is not None and not errors.get("stand_checks"):
        try:
            manifest_assembly = {
                "units": "mm",
                "frame": S["frame"],
                "pose_convention": "solid = rotate(part, global X, rx) -> rotate(global Y, ry) -> rotate(global Z, rz), rotations about the part origin in degrees (right-hand rule), then translate by translation_mm",
                "precision": "translation_mm and rotation_deg_xyz at full double precision; the published file is re-imported and re-checked (interference_report.json stand.manifest_rebuild)",
                "part_local_frames": "see parts_manifest.json bbox_min; clamp_base: x centred, y=0 at the desk edge face (arms toward +y), z=0 desk top; clamp_wedge: thin end at y=0, flat top at z=0, heel at y=wedge_length, flanges below; t_head: post axis at x=y=0, bottom at z=0, bar toward -y; tubes axis-centred along X; pins tip at z=0 shaft along +Z (stop pins placed tip-up with rot 180 about X)",
                "status": "GEOMETRY ONLY; nothing print-fit, strength, snap-force, clamp-force, stiffness or hardware validated; desk size/thickness pending_measurement",
                "scope": S["status"], "revision": S["revision"],
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "instances": sc.instances, "instance_count": len(sc.instances),
                "achieved": {k: srep[k] for k in ("symmetry_plane_x", "column_x", "column_y", "camera_x", "bar_y", "bar_axis_z", "forward_offset_mm", "achieved_camera_centre_mm", "camera_height_above_desk_mm", "desk_edge_y", "pitch_deg", "stop_pins_nominal")},
                "view_check": srep["view_check"],
                "symmetry": srep["symmetry"],
                "reference_only_instances": [i["instance"] for i in sc.instances if not i["printed"]],
                "installed_state_pad_references": pad_map,
            }
            (OUT / "assembly_manifest.json").write_text(json.dumps(manifest_assembly, indent=2, ensure_ascii=False), encoding="utf-8")
            (OUT / "assembly_sequence.json").write_text(json.dumps({"status": "nominal assembly path over instance names; fit not validated", "steps": seq}, indent=2, ensure_ascii=False), encoding="utf-8")
            bom = write_bom(sc, manifest, seq, pad_map)
            pad_check = verify_pad_bom(bom)
            rebuild = B.manifest_rebuild_check(OUT / "assembly_manifest.json", skip)
            report["stand"]["manifest_rebuild"] = rebuild
            report["stand"]["pad_bom_check"] = pad_check
            print(f"manifest rebuild: pass={rebuild['pass']} ({rebuild['pairs_checked']} pairs, {rebuild['instances_rebuilt']} instances); pad BOM check pass={pad_check['pass']}")
        except Exception:  # noqa: BLE001
            errors["manifest"] = traceback.format_exc()
            print(errors["manifest"])

    variants = list(report["pitch_variants"].values())
    variants_pass = len(variants) == len(S["camera"]["pitch_options_deg"]) and all(v["pairwise_pass"] and v["camera_mount_scene_pass"] and v["symmetry_pass"] for v in variants)
    stand_pass = bool(srep) and "wedge_checks" in srep and srep["pairwise"]["pass"] and srep["staged_sweeps_pass"] and srep["retention_pass"] and srep["wedge_checks"]["pass"] and srep["symmetry"]["pass"] and srep["install_channel"]["pass"] \
        and srep["negative_controls"]["all_pass"] and srep["camera_mount_checks"]["scene_pass"] and not srep["assembly_sequence_unassigned"] and srep["view_check_default_pass"]
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cadquery": cq.__version__, "seconds": round(time.perf_counter() - t0, 1),
        "scope": S["status"], "revision": S["revision"], "parts_exported": len(manifest), "mesh_ok": sum(1 for v in mesh.values() if v.get("ok")), "mesh_failed": [k for k, v in mesh.items() if not v.get("ok")],
        "printed_parts_over_200mm_goal": [n for n, v in size_goal.items() if not v["within_goal"]],
        "pitch_variants_pass": variants_pass, "stand_pass": stand_pass, "manifest_rebuild_pass": bool(rebuild) and rebuild["pass"], "pad_bom_pass": bool(pad_check) and pad_check["pass"],
        "wedge_pass": bool(srep) and "wedge_checks" in srep and srep["wedge_checks"]["pass"], "wedge_thicknesses_checked": srep["wedge_checks"]["n_cases"] if srep and "wedge_checks" in srep else 0,
        "symmetry_pass": bool(srep) and "symmetry" in srep and srep["symmetry"]["pass"], "negative_controls_pass": bool(srep) and "negative_controls" in srep and srep["negative_controls"]["all_pass"],
        "camera_height_above_desk_mm": srep["camera_height_above_desk_mm"] if srep else None, "instances": len(sc.instances) if sc else 0,
        "bom": {k: bom[k] for k in ("distinct_printed_parts", "printed_instances", "total_mass_g_solid_estimate", "parts_over_goal")} if bom else None,
        "check_errors": B.CHECK_ERRORS, "build_errors": errors,
        "not_validated": ["print fit, snap force, clamp force / slip, column stiffness and vibration, TPU pad stiffness/creep, real desk thickness/edge, real ZED Mini envelope/USB position, occlusion by the arms, arm sweep vs the head"],
    }
    report["summary"] = summary
    report["size_goal_200mm"] = size_goal
    (OUT / "parts_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "mesh_report.json").write_text(json.dumps({"summary": summary, "parts": mesh}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "interference_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k not in ("not_validated",)}, indent=2, ensure_ascii=False, default=str))
    ok = not errors and not summary["mesh_failed"] and variants_pass and stand_pass and summary["manifest_rebuild_pass"] and summary["pad_bom_pass"] and not B.CHECK_ERRORS
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
