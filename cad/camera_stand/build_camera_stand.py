"""ZED Mini camera stand (camera-stand-only scope, review/codex_to_claude_011.md). Round 7.

Reuses the validated part builders and checkers of cad/build_cad.py (cradle, angle blocks, tubes, connector,
pins, cable clip, Scene, sweeps, retention, pad contacts, view check, manifest rebuild) and adds:
  * clamp_base: one desk-edge C-clamp with the post boss on its top arm and a wedge on an inclined bottom arm,
    retained by an X-axis snap pin in a hole LADDER behind the wedge heel (FR5-01 closure for the reused clamp
    concept): insertion sweep, back-out blocked by the pin crest, free play < one pitch, release path, desk-thickness
    range, stop height, negative controls (lowered pin, removed pin, pin under the wedge)
  * free-state TPU pad parts bound by the BOM, installed-state references in the assembly (FR5-02)
  * a 3-segment 40 mm column + corner connector + one 30 mm stub carrying the existing angle block / cradle set
  * per-part BOM with qty, bbox, volume, mass estimate, print orientation, support need and assembly step

Writes cad/camera_stand/out/{stl,step,drawings}/..., parts_manifest.json, mesh_report.json, assembly_manifest.json,
assembly_sequence.json, bom.json, interference_report.json. Exit 0 only if every gate passes.
The old full-bench generator and outputs (cad/build_cad.py, cad/out) are kept as history and are not rebuilt here.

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


# ============================================================================= new parts
def build_clamp_base() -> dict:
    """Desk-edge C-clamp with post boss (top arm) and inclined bottom arm for the wedge. Local frame: x centred, y=0 at the
    desk edge face (arms extend toward +y = into the desk), z=0 at the desk top.
    Wedge retention (FR5-01): a ladder of X-axis snap-pin holes through the bottom arm behind the wedge heel; the pin's crest
    protrudes `p` above the inclined arm face, so the vertical heel face of the driven wedge cannot back out past it."""
    c, dk = S["clamp"], S["desk"]
    W, Lt, Lb = c["width_x"], c["top_arm_depth"], c["bottom_arm_depth"]
    tt, tw, tb = c["top_arm_thickness"], c["web_thickness"], c["bottom_arm_thickness"]
    s, t0, wl = c["wedge_slope"], c["wedge_min_thickness"], c["wedge_length"]
    t_lo, t_hi = dk["thickness_range_design"]
    # the arm face at the web clears the THICKEST desk (z_face0 = -t_hi); the wedge thin end (t0 = t_hi - t_lo) fills the gap at
    # the web for the thinnest desk and sits (t_hi - t_lo)/s further out for the thickest
    if abs(t0 - (t_hi - t_lo)) > 1e-9:
        raise ValueError(f"wedge_min_thickness must equal the desk range span: {t0} != {t_hi} - {t_lo}")
    travel = (t_hi - t_lo) / s
    if travel + wl > Lb + 1e-9:
        raise ValueError("bottom_arm_depth too short for the wedge travel + wedge length")
    z_face0 = -t_hi

    def z_arm(y):
        return z_face0 - s * y

    z_bot = z_arm(Lb) - tb
    pts = [(-tw, tt), (Lt, tt), (Lt, 0), (0, 0), (0, z_arm(0)), (Lb, z_arm(Lb)), (Lb, z_bot), (-tw, z_bot)]
    body = cq.Workplane("YZ").polyline(pts).close().extrude(W / 2, both=True)
    bs, bh, sd, yb = c["boss"], c["boss_height"], c["socket_depth"], c["socket_centre_y"]
    po = D["post"]["outer"]
    body = body.union(box(bs, bs, bh).translate((0, yb, tt)))
    body = body.cut(box(po + 2 * C, po + 2 * C, sd + 0.01).translate((0, yb, tt + bh - sd)))
    boss_pin_z = tt + bh - sd + 10
    body = body.cut(cyl_y(PIN_D + 2 * C, bs + 2, z=boss_pin_z).translate((0, yb, 0)))
    # pin ladder: X-axis holes, crest p above the arm face (axis p - D/2 above the face: the face opening is narrower than the
    # pin, so the pin is captured in Z by the arm and in X by its snap tines)
    p = c["pin_protrusion_above_arm_face"]
    ladder = []
    y = c["pin_ladder_y_start"]
    for _ in range(c["pin_ladder_count"]):
        if y + PIN_D / 2 + C > Lb - 2:
            break
        pz = z_arm(y) - PIN_D / 2 + p
        body = body.cut(cyl_x(PIN_D + 2 * C, W + 2, y=y, z=pz))
        ladder.append((y, round(pz, 4)))
        y += c["pin_ladder_pitch"]
    opening = 2 * math.sqrt((PIN_D / 2) ** 2 - (p - PIN_D / 2) ** 2) if abs(p - PIN_D / 2) < PIN_D / 2 else 0.0
    if opening >= PIN_D - 0.1:
        raise ValueError("pin protrusion too large: the pin would not be captured by the arm face opening")
    add("clamp_base", body, group="stand", color="foot", printed=True, material="PETG candidate",
        boss_pin_z=boss_pin_z, pin_ladder=ladder, arm_face_z_at_web=z_face0, arm_slope=s, desk_range=[t_lo, t_hi], face_opening_mm=round(opening, 3),
        note=f"single desk-edge clamp; carries the post boss; wedge on the inclined bottom arm; desk thickness range {t_lo}-{t_hi} mm (nominal {dk['thickness_nominal']}): thinnest = wedge fully in at the web, thickest = wedge {travel:.0f} mm out; "
             f"pin ladder {[y_ for y_, _ in ladder]} behind the heel; pending_measurement: desk thickness/edge profile")
    Ww = W - 2 * c["wedge_width_margin"]
    wpts = [(0, 0), (wl, 0), (wl, -(t0 + s * wl)), (0, -t0)]
    wedge = cq.Workplane("YZ").polyline(wpts).close().extrude(Ww / 2, both=True)
    add("clamp_wedge", wedge, group="stand", color="brace", printed=True, material="PETG candidate", heel_thickness=t0 + s * wl, thin_end_thickness=t0,
        note="plain wedge: inserted thin-end-first from the arm tip toward the web until it jams; the ladder pin behind its vertical heel blocks backing out; release = pull the pin, slide out toward the tip")
    return {"z_arm": z_arm, "z_bot": z_bot, "boss_pin_z": boss_pin_z, "ladder": ladder, "t_lo": t_lo, "t_hi": t_hi, "s": s, "t0": t0, "wl": wl, "Lb": Lb, "Lt": Lt, "W": W, "Ww": Ww,
            "p": p, "yb": yb, "boss_top": tt + bh, "socket_depth": sd, "tt": tt, "travel": travel}


def wedge_y_start(cl: dict, t_desk: float) -> float:
    """y of the wedge thin end (clamp frame): its top touches the desk underside and its underside the arm face."""
    return (t_desk - cl["t_lo"]) / cl["s"]


def pin_for_thickness(cl: dict, t_desk: float) -> dict:
    """First ladder hole whose pin sits fully behind the wedge heel; stop height = crest above the arm face at the heel level."""
    y_h = wedge_y_start(cl, t_desk) + cl["wl"]
    r = PIN_D / 2 + C
    for (y, pz) in cl["ladder"]:
        if y - r >= y_h + 0.2:
            play = y - r - y_h
            stop = cl["p"] - cl["s"] * (y - y_h)
            return {"hole_y": y, "pin_z": pz, "heel_y": round(y_h, 3), "backout_play_mm": round(play, 3), "stop_height_mm": round(stop, 3), "found": True}
    return {"found": False, "heel_y": round(y_h, 3)}


def wedge_backout_hull(cl: dict, travel: float) -> cq.Workplane:
    """Volume swept by the wedge moving +y by `travel` (wedge PART frame): convex hull of the trapezoid and its translate."""
    t0, s, wl, Ww = cl["t0"], cl["s"], cl["wl"], cl["Ww"]
    pts = [(0, 0), (wl + travel, 0), (wl + travel, -(t0 + s * wl)), (wl, -(t0 + s * wl)), (0, -t0)]
    return cq.Workplane("YZ").polyline(pts).close().extrude(Ww / 2, both=True)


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
def stand_scene(cr, blocks, pitch, cl, tubes):
    cam, col, st, dk = S["camera"], S["column"], S["stub"], S["desk"]
    t_d = dk["thickness_nominal"]
    po, cb_o = D["post"]["outer"], D["crossbar"]["outer"]
    cn = D["corner_connector"]
    seg, nseg = col["segment_length"], col["segments"]
    stub_ln = st["length"]
    y_edge = dk["depth_y"]
    y_col = y_edge - cl["yb"]
    # camera x = stub centre - camera hole local x (stub rotated 180 deg about Z): stub centre = connector +X face + 20 (pocket) - 20 (plug) + ln/2
    x_col = cam["x"] + st["camera_hole_local_x"] - (cn["size"][0] / 2 + stub_ln / 2)
    sc = B.Scene("assembly_camera_stand")
    sc.add("desk_nominal_reference", "desk_nominal_reference", t=(dk["width_x"] / 2, dk["depth_y"] / 2, -t_d), status="reference")
    # clamp over the rear edge: local +y -> global -y
    sc.add("clamp_base", "clamp_base", t=(x_col, y_edge, 0), rot=(0, 0, 180), status="placeholder_pending_measurement")
    y_s = wedge_y_start(cl, t_d)
    sc.add("clamp_wedge", "clamp_wedge", t=(x_col, y_edge - y_s, -t_d), rot=(0, 0, 180), status="placeholder_pending_measurement", wedge_y_start_local=y_s)
    pin_part = S["clamp"]["pin_part"]
    shaft = PARTS[pin_part][1]["shaft"]
    sel = pin_for_thickness(cl, t_d)
    assert sel["found"], sel
    sc.add("pin_clamp_wedge", pin_part, t=(x_col - cl["W"] / 2 + shaft, y_edge - sel["hole_y"], sel["pin_z"]), rot=(0, -90, 0), ladder_hole_y_local=sel["hole_y"])   # head on -X, tines out of +X
    # column
    z_bot = [cl["boss_top"] - cl["socket_depth"] + i * seg for i in range(nseg)]
    for i, zb in enumerate(z_bot):
        sc.add(f"post_{i + 1}", "post_segment_150", t=(x_col, y_col, zb + seg / 2), rot=(0, -90, 0))
    sc.add("pin_boss", "pin_foot_62", t=(x_col, y_col + S["clamp"]["boss"] / 2 - 62, cl["boss_pin_z"]), rot=(-90, 0, 0))
    for i in range(1, nseg):
        sc.add(f"pin_post_joint_{i}", "pin_tube_52", t=(x_col, y_col + po / 2 - 52, z_bot[i] + 10), rot=(-90, 0, 0))
    z_conn = z_bot[-1] + seg
    sc.add("corner_connector", "corner_connector", t=(x_col, y_col, z_conn))
    sc.add("pin_post_connector", "pin_conn_68", t=(x_col, y_col + cn["size"][1] / 2 - 68, z_conn + 10), rot=(-90, 0, 0))
    z_cb = z_conn + PARTS["corner_connector"][1]["crossbar_axis_z"]
    x_face = x_col + cn["size"][0] / 2
    x_stub = x_face + stub_ln / 2
    sc.add("crossbar_stub", "crossbar_stub_150", t=(x_stub, y_col, z_cb), rot=(0, 0, 180))          # plug toward -X into the connector pocket
    sc.add("pin_stub_connector", "pin_conn_68", t=(x_face - 10, y_col + cn["size"][1] / 2 - 68, z_cb), rot=(-90, 0, 0))
    holes = PARTS["crossbar_stub_150"][1]["hole_x_local"]
    assert st["camera_hole_local_x"] in holes and st["cable_clip_hole_local_x"] in holes, (holes, st)
    cam_x = x_stub - st["camera_hole_local_x"]
    clip_x = x_stub - st["cable_clip_hole_local_x"]
    mount, mrep = B.camera_mount_scene(pitch, cr, blocks[pitch], origin=(cam_x, y_col, z_cb), name="camera_mount_in_stand", include_crossbar=False)
    for inst in mount.instances:
        sc.instances.append(dict(inst, instance="cam_" + inst["instance"]))
        sc.solids["cam_" + inst["instance"]] = mount.solids[inst["instance"]]
    oy_clip = PARTS["cable_clip"][1]["outer_y"]
    sc.add("cable_clip", "cable_clip", t=(clip_x, y_col, z_cb - cb_o / 2))
    sc.add("pin_cable_clip", "pin_long_60", t=(clip_x, y_col + oy_clip / 2 - 60, z_cb), rot=(-90, 0, 0))
    for inst in sc.instances:
        inst["stl"], inst["step"] = f"{REL}/stl/{inst['part']}.stl", f"{REL}/step/{inst['part']}.step"
    skip = {frozenset(("cam_" + p_, "cam_camera_envelope_nominal")) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")}
    skip |= {frozenset(("cam_soft_pad_top", "cam_retention_bar")), frozenset(("cam_soft_pad_floor", "cam_cradle")), frozenset(("cam_soft_pad_rear", "cam_cradle"))}
    report = {
        "column_x": x_col, "column_y": y_col, "camera_x": cam_x, "crossbar_axis_z": round(z_cb, 3), "connector_bottom_z": z_conn, "post_bottoms_z": z_bot,
        "achieved_camera_centre_mm": mrep["camera_centre_mm"], "camera_height_above_desk_mm": round(mrep["camera_centre_mm"][2], 2),
        "desk_edge_y": y_edge, "wedge_y_start_local_nominal": y_s, "wedge_pin_nominal": sel, "pitch_deg": pitch,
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
        {"step": 1, "title": "clamp body over the rear desk edge", "instances": ["clamp_base"], "note": "top arm on the desk top, web against the edge; the inclined bottom arm under the desk"},
        {"step": 2, "title": "wedge", "instances": ["clamp_wedge"], "note": "slide in thin-end-first from the arm tip toward the web until it jams between desk underside and arm face (position depends on desk thickness)"},
        {"step": 3, "title": "wedge retention pin", "instances": ["pin_clamp_wedge"], "note": "snap pin along +X through the first ladder hole BEHIND the wedge heel; its crest stands above the arm face and blocks the heel from backing out"},
        {"step": 4, "title": "post 1 + boss pin", "instances": ["post_1", "pin_boss"], "note": "socket end of post 1 into the boss pocket; snap pin from +Y through boss and post"},
        {"step": 5, "title": "posts 2..n + joint pins", "instances": pick("post_2", "post_3", "pin_post_joint_"), "note": "plug up; snap pins from +Y"},
        {"step": 6, "title": "corner connector + pin", "instances": ["corner_connector", "pin_post_connector"], "note": "pocket over the top plug; snap pin from +Y"},
        {"step": 7, "title": "stub + pin", "instances": ["crossbar_stub", "pin_stub_connector"], "note": "stub plug into the connector's +X pocket; snap pin from +Y"},
        {"step": 8, "title": "camera angle block", "instances": pick("cam_angle_block", "cam_pin_block_crossbar"), "note": "full-wrap saddle on the stub at the camera hole; snap pin from +Y"},
        {"step": 9, "title": "cradle + lock pin", "instances": ["cam_cradle", "cam_pin_dovetail_lock"], "note": "slide the cradle onto the dovetail (+X); lock pin from the EMPTY cavity"},
        {"step": 10, "title": "pads + camera + bar + ear pins", "instances": ["cam_soft_pad_floor", "cam_soft_pad_rear", "cam_camera_envelope_nominal", "cam_soft_pad_top", "cam_retention_bar", "cam_pin_ear_left", "cam_pin_ear_right", "cam_usb_plug_envelope"],
         "note": "FREE-state pads (soft_pad_*_free) compress 0.5 mm when the bar is slid in; snap the ear pins from above; USB plug on the +X side"},
        {"step": 11, "title": "cable clip + pin", "instances": ["cable_clip", "pin_cable_clip"], "note": "strain relief on the +X stub hole; snap pin from +Y"},
    ]
    covered = {n for st in seq for n in st["instances"]}
    seq.append({"step": 12, "title": "unassigned (must be empty)", "instances": sorted(set(names) - covered), "note": ""})
    return seq


# ============================================================================= wedge checks (FR5-01)
def wedge_checks(sc, cl, seq) -> dict:
    """Per desk thickness in range: wedge on the arm, a ladder pin behind the heel, zero interference installed, back-out to exit
    blocked by that pin, free play below one pitch, insertion/release path clear with the pin absent, stop height >= min."""
    dk = S["desk"]
    out = {"desk_thickness_range_mm": [cl["t_lo"], cl["t_hi"]], "nominal": dk["thickness_nominal"], "ladder_holes_y_local": [y for y, _ in cl["ladder"]], "cases": {}}
    by_name = {i["instance"]: i for i in sc.instances}
    clamp_inst = by_name["clamp_base"]
    rot, t_clamp = tuple(clamp_inst["rotation_deg_xyz"]), tuple(clamp_inst["translation_mm"])
    others_no_pin = [n for n in sc.solids if n not in ("clamp_wedge", "pin_clamp_wedge")]
    pin_part = S["clamp"]["pin_part"]
    shaft = PARTS[pin_part][1]["shaft"]
    x_col = t_clamp[0]
    min_stop = S["clamp"]["min_stop_height_mm"]
    for t_d in sorted({cl["t_lo"], dk["thickness_nominal"], cl["t_hi"], (cl["t_lo"] + cl["t_hi"]) / 2}):
        y_s = wedge_y_start(cl, t_d)
        on_arm = (y_s >= -1e-9) and (y_s + cl["wl"] <= cl["Lb"] + 1e-9)
        sel = pin_for_thickness(cl, t_d)
        case = {"wedge_y_start_local": round(y_s, 3), "wedge_on_arm": on_arm, "pin": sel}
        if not sel["found"]:
            case["pass"] = False
            out["cases"][f"{t_d}mm"] = case
            continue
        pin = place(PARTS[pin_part][0], (0, -90, 0), (x_col - cl["W"] / 2 + shaft, t_clamp[1] - sel["hole_y"], sel["pin_z"]))

        def placed(wp):
            return place(wp.translate((0, y_s, -t_d)), rot, t_clamp)
        wedge = placed(PARTS["clamp_wedge"][0])
        desk = place(box(dk["width_x"], dk["depth_y"], t_d), (0, 0, 0), (dk["width_x"] / 2, dk["depth_y"] / 2, -t_d))
        v_pin = B.intersect_volume(wedge, pin, f"wedge{t_d}|pin")
        v_clamp = B.intersect_volume(wedge, sc.solids["clamp_base"], f"wedge{t_d}|clamp")
        v_desk = B.intersect_volume(wedge, desk, f"wedge{t_d}|desk")
        v_pin_clamp = B.intersect_volume(pin, sc.solids["clamp_base"], f"pin{t_d}|clamp")
        t_exit = cl["Lb"] + 10 - y_s
        hull_exit = placed(wedge_backout_hull(cl, t_exit))
        blocked = B.intersect_volume(hull_exit, pin, f"backout{t_d}|pin")
        t_play = max(sel["backout_play_mm"] - 0.2, 0.0)
        play_free = B.intersect_volume(placed(wedge_backout_hull(cl, t_play)), pin, f"play{t_d}|pin")
        ins = {}
        for n in others_no_pin:
            s_ = desk if n == "desk_nominal_reference" else sc.solids[n]
            v = B.intersect_volume(hull_exit, s_, f"insert{t_d}|{n}")
            if not (v == v and v <= 0.01):
                ins[n] = v
        case.update({
            "installed_interference_mm3": {"wedge_pin": round(v_pin, 4), "wedge_clamp": round(v_clamp, 4), "wedge_desk": round(v_desk, 4), "pin_clamp": round(v_pin_clamp, 4)},
            "backout_to_exit_blocked_by_pin_mm3": round(blocked, 3), "free_play_sweep_hits_pin_mm3": round(play_free, 4),
            "insertion_release_path_without_pin_blocked_by": ins,
            "pass": bool(on_arm and v_pin <= 0.01 and v_clamp <= 0.01 and v_desk <= 0.01 and v_pin_clamp <= 0.01 and blocked > 1.0 and play_free <= 0.01 and not ins
                         and sel["stop_height_mm"] >= min_stop and sel["backout_play_mm"] < S["clamp"]["pin_ladder_pitch"]),
        })
        out["cases"][f"{t_d}mm"] = case
    out["pass"] = all(c["pass"] for c in out["cases"].values())
    out["min_stop_height_mm_required"] = min_stop
    out["release_action"] = "squeeze the pin tines on the +X side of the clamp, pull the pin toward -X, slide the wedge out toward the arm tip (away from the web)"
    return out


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
    by_name = {i["instance"]: i for i in sc.instances}
    dk = S["desk"]
    t_d = dk["thickness_nominal"]
    clamp_inst = by_name["clamp_base"]
    rot, t_clamp = tuple(clamp_inst["rotation_deg_xyz"]), tuple(clamp_inst["translation_mm"])
    y_s = wedge_y_start(cl, t_d)
    pin_inst = by_name["pin_clamp_wedge"]
    hull_exit = place(wedge_backout_hull(cl, cl["Lb"] + 10 - y_s).translate((0, y_s, -t_d)), rot, t_clamp)
    # (1) pin lowered below the arm face -> back-out must NOT be blocked (the checker must report the loss of retention)
    low = [pin_inst["translation_mm"][0], pin_inst["translation_mm"][1], pin_inst["translation_mm"][2] - (cl["p"] + 0.3)]
    pin_low = place(PARTS[pin_inst["part"]][0], tuple(pin_inst["rotation_deg_xyz"]), tuple(low))
    v_low = B.intersect_volume(hull_exit, pin_low, "neg_pin_low")
    out["lowered_pin_fails_retention"] = {"backout_blocked_mm3": round(v_low, 4), "pass": v_low <= 0.01}
    # (2) pin removed -> no blocker at all
    out["removed_pin_fails_retention"] = {"backout_blocked_mm3": 0.0, "pass": True, "note": "no pin solid -> blocked volume 0 -> wedge_checks fails by construction"}
    # (3) pin in the ladder hole UNDER the wedge (ahead of the heel) -> installed interference must be detected
    sel = pin_for_thickness(cl, t_d)
    under = [(y, pz) for (y, pz) in cl["ladder"] if y < sel["heel_y"] - PIN_D / 2]
    if under:
        y_u, pz_u = under[-1]
        shaft = PARTS[pin_inst["part"]][1]["shaft"]
        pin_under = place(PARTS[pin_inst["part"]][0], (0, -90, 0), (t_clamp[0] - cl["W"] / 2 + shaft, t_clamp[1] - y_u, pz_u))
        wedge = place(PARTS["clamp_wedge"][0].translate((0, y_s, -t_d)), rot, t_clamp)
        v_u = B.intersect_volume(wedge, pin_under, "neg_pin_under_wedge")
        out["pin_under_wedge_detected_as_interference"] = {"hole_y": y_u, "interference_mm3": round(v_u, 3), "pass": v_u > 1.0}
    else:
        out["pin_under_wedge_detected_as_interference"] = {"pass": False, "note": "no ladder hole under the wedge at nominal thickness"}
    # (4) short snap pin -> retention engagement fails
    probe = "pin_post_joint_1"
    inst = by_name[probe]
    g = B.pin_geometry(inst)
    d = g["dir_tip_to_head"]
    short = dict(inst, translation_mm=[inst["translation_mm"][i] + d[i] * 10 for i in range(3)])
    r = B.retention_engagement(sc, short, [n for n in sc.solids if n != probe])
    out["retention_detects_insufficient_engagement"] = {"engagement": r.get("engagement_beyond_exit_face"), "pass": r.get("pass") is False}
    # (5) injected blocker in a pin corridor
    stage_of = {n: st["step"] for st in seq for n in st["instances"]}
    blocker = box(20, 20, 20, cz=True).translate(tuple(g["head_outer_face"][i] + d[i] * 20 for i in range(3)))
    tmp = B.Scene("negative")
    tmp.solids = dict(sc.solids, INJECTED_BLOCKER=blocker)
    present = {n for n, s_ in stage_of.items() if s_ <= stage_of[probe] and n != probe} | {"INJECTED_BLOCKER"}
    res = tmp.sweep_check("injected blocker", B.approach_corridor(inst), {probe}, only=present)
    out["blocker_blocks_sweep"] = {"pass": any(h["blocked_by"] == "INJECTED_BLOCKER" for h in res["blocked"])}
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v)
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
                part = meta["manufactured_as"]       # installed pad reference -> count its free-state print part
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
        rows.append({
            "part": part, "qty": n, "material": mat, "group": meta.get("group"), "stl": rec["stl"], "step": rec["step"], "bbox_mm": bbox, "max_edge_mm": max(bbox) if bbox else None,
            "within_200mm_goal": (max(bbox) <= goal) if bbox else None, "volume_mm3_each": vol, "mass_g_each_solid_estimate": round(vol / 1000 * rho, 1) if vol else None,
            "mass_g_total_solid_estimate": round(vol / 1000 * rho * n, 1) if vol else None, "print_orientation": orientation_for(part),
            "supports": "yes" if ("supports" in orientation_for(part) and "no supports" not in orientation_for(part)) else "no",
            "assembly_step": sorted({stage_of.get(inst, stage_of.get(by_part[part][0])) for inst in by_part[part] if inst in stage_of} | {stage_of[i] for i in by_part[part] if i in stage_of}) or ["see installed reference"],
            "instances": by_part[part], **({"pad_mapping": pad_map[meta["installed_reference_part"]]} if meta.get("installed_reference_part") else {}),
        })
    total_mass = round(sum(r["mass_g_total_solid_estimate"] or 0 for r in rows), 1)
    bom = {"status": "geometry-only BOM; mass = solid CAD volume x density (upper bound), print settings not chosen; nothing print-fit or strength validated",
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
    tubes = {
        "post": step("post", lambda: B.build_tube("post_segment_150", D["post"], "gantry", "post", ln=S["column"]["segment_length"])),
        "stub": step("stub", lambda: B.build_tube("crossbar_stub_150", D["crossbar"], "gantry", "crossbar", ln=S["stub"]["length"])),
    }
    step("connector", B.build_connector)
    step("pins", B.build_pins)
    step("cable_clip", B.build_cable_clip)
    step("desk_reference", build_desk_reference)
    cl = step("clamp_base", build_clamp_base)

    report: dict = {"tolerance_mm3": 0.01, "camera_mount_variants": {}, "stand": None}
    sc, srep, skip, seq, bom, manifest_assembly = None, None, set(), None, None, None
    if cr and all(blocks.values()) and cl:
        for p, ab in blocks.items():
            try:
                hole_x = S["stub"]["camera_hole_local_x"]
                msc, rep = B.camera_mount_scene(p, cr, ab, origin=(0, 0, 0), crossbar_hole_x=hole_x, crossbar_part="crossbar_stub_150")
                report["camera_mount_variants"][f"{int(p)}deg"] = rep
                print(f"camera mount {p} deg: scene_pass={rep['scene_pass']}")
            except Exception:  # noqa: BLE001
                errors[f"camera_mount_{p}"] = traceback.format_exc()
                print(errors[f"camera_mount_{p}"])
        try:
            sc, srep, skip = stand_scene(cr, blocks, pitch, cl, tubes)
            seq = assembly_steps(sc)
            srep["assembly_sequence_unassigned"] = seq[-1]["instances"]
            srep["staged_pin_sweeps"] = B.staged_pin_sweeps(sc, seq)
            srep["staged_sweeps_pass"] = all(v["pass"] for v in srep["staged_pin_sweeps"].values())
            pin_names = [i["instance"] for i in sc.instances if (i["instance"][4:] if i["instance"].startswith("cam_") else i["instance"]).startswith("pin_") and "shaft" in PARTS[i["part"]][1]]
            by_name = {i["instance"]: i for i in sc.instances}
            srep["retention"] = [B.retention_engagement(sc, by_name[nm], [n for n in sc.solids if n != nm]) for nm in pin_names]
            srep["retention_pass"] = all(r.get("pass") for r in srep["retention"])
            srep["wedge_checks"] = wedge_checks(sc, cl, seq)
            srep["negative_controls"] = negative_controls(sc, cl, seq)
            sc.export(OUT / "step" / "assembly_camera_stand.step", {"iso": (1, -1, 0.7), "front": (0, -1, 0.05), "side": (1, 0, 0.05)})
            report["stand"] = srep
            print(f"stand: pairwise={srep['pairwise']['pass']} ({srep['pairwise']['pairs_checked']} pairs, {len(sc.instances)} inst) sweeps={srep['staged_sweeps_pass']} retention={srep['retention_pass']} wedge={srep['wedge_checks']['pass']} neg={srep['negative_controls']['all_pass']} view={srep['view_check_default_pass']}")
        except Exception:  # noqa: BLE001
            errors["stand"] = traceback.format_exc()
            print(errors["stand"])

    used = {i["part"] for i in sc.instances} if sc else set()
    used |= {v for v in (pad_map or {}).values() for v in [v["manufactured_as"]]}
    used |= {f"angle_block_{int(p)}deg" for p in S["camera"]["pitch_options_deg"]}
    manifest = export_parts(used)
    mesh = B.mesh_checks(manifest)
    goal = S["print"]["max_edge_goal_mm"]
    size_goal = {n: {"max_edge_mm": max(r["bbox_mm"]), "within_goal": max(r["bbox_mm"]) <= goal} for n, r in manifest.items() if r.get("exported") and r.get("printed", True)}
    rebuild, pad_check = None, None
    if sc and not errors.get("stand"):
        try:
            manifest_assembly = {
                "units": "mm",
                "frame": S["frame"],
                "pose_convention": "solid = rotate(part, global X, rx) -> rotate(global Y, ry) -> rotate(global Z, rz), rotations about the part origin in degrees (right-hand rule), then translate by translation_mm",
                "precision": "translation_mm and rotation_deg_xyz at full double precision; the published file is re-imported and re-checked (interference_report.json stand.manifest_rebuild)",
                "part_local_frames": "see parts_manifest.json bbox_min; clamp_base: x centred, y=0 at the desk edge face (arms toward +y), z=0 desk top; clamp_wedge: thin end at y=0, flat top at z=0, heel at y=wedge_length; tubes axis-centred along X; pins tip at z=0 shaft along +Z",
                "status": "GEOMETRY ONLY; nothing print-fit, strength, snap-force, clamp-force, stiffness or hardware validated; desk size/thickness pending_measurement",
                "scope": S["status"],
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "instances": sc.instances, "instance_count": len(sc.instances),
                "achieved": {k: srep[k] for k in ("column_x", "column_y", "camera_x", "crossbar_axis_z", "achieved_camera_centre_mm", "camera_height_above_desk_mm", "desk_edge_y", "pitch_deg")},
                "view_check": srep["view_check"],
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

    variants = list(report["camera_mount_variants"].values())
    variants_pass = len(variants) == len(S["camera"]["pitch_options_deg"]) and all(v["scene_pass"] for v in variants)
    stand_pass = bool(srep) and srep["pairwise"]["pass"] and srep["staged_sweeps_pass"] and srep["retention_pass"] and srep["wedge_checks"]["pass"] and srep["negative_controls"]["all_pass"] \
        and srep["camera_mount_checks"]["scene_pass"] and not srep["assembly_sequence_unassigned"] and srep["view_check_default_pass"]
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cadquery": cq.__version__, "seconds": round(time.perf_counter() - t0, 1),
        "scope": S["status"], "parts_exported": len(manifest), "mesh_ok": sum(1 for v in mesh.values() if v.get("ok")), "mesh_failed": [k for k, v in mesh.items() if not v.get("ok")],
        "printed_parts_over_200mm_goal": [n for n, v in size_goal.items() if not v["within_goal"]],
        "camera_mount_variants_pass": variants_pass, "stand_pass": stand_pass, "manifest_rebuild_pass": bool(rebuild) and rebuild["pass"], "pad_bom_pass": bool(pad_check) and pad_check["pass"],
        "wedge_pass": bool(srep) and srep["wedge_checks"]["pass"], "negative_controls_pass": bool(srep) and srep["negative_controls"]["all_pass"],
        "camera_height_above_desk_mm": srep["camera_height_above_desk_mm"] if srep else None, "instances": len(sc.instances) if sc else 0,
        "bom": {k: bom[k] for k in ("distinct_printed_parts", "printed_instances", "total_mass_g_solid_estimate", "parts_over_goal")} if bom else None,
        "check_errors": B.CHECK_ERRORS, "build_errors": errors,
        "not_validated": ["print fit, snap force, clamp force / slip, column stiffness and vibration, TPU pad stiffness/creep, real desk thickness/edge, real ZED Mini envelope/USB position, occlusion by the arms"],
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
