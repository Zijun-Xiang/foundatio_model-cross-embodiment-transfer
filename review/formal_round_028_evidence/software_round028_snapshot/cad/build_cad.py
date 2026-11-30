"""Parametric CAD generator v5 (CadQuery) for the NexArm / ZED Mini bench.
Round 5: FR3-01..05 + codex_005/006/007 (180x120 keep-out, YZ braces, foot anchoring, desk clamps, BOM, sequence).

Reads  cad/design_parameters.json (layout-level) and cad/detail_parameters.json (part-level).
Writes cad/out/stl/*.stl, cad/out/step/*.step, cad/out/drawings/*.svg,
       cad/out/parts_manifest.json      per-part bbox / volume / status
       cad/out/mesh_report.json         trimesh checks per STL (volume consistency is part of ok)
       cad/out/assembly_manifest.json   every instance: part, translation, rotation (full precision), color
       cad/out/bom.json, cad/out/assembly_sequence.json
       cad/out/interference_report.json pairwise booleans (errors fail), staged insertion sweeps from the real pin
                                        axes, retention engagement, pad contact distances, view footprint,
                                        checker self-test (negative controls), manifest rebuild re-check

Conventions
  * Units mm. Part local frames: bottom face on z=0, centred in X/Y unless stated in parts_manifest.
  * Bench frame: origin = front-left-bottom corner of the platform (= desk front edge); X right, Y into the
    desk (away from the operator), Z up. Camera looks toward -Y / down.
  * Instance pose = rotate about GLOBAL X by rx, then GLOBAL Y by ry, then GLOBAL Z by rz (through the part
    origin, degrees, right-hand rule), then translate by t. See place().
  * Pins: shaft along local +Z from the TIP at z=0 to the head at z=L; snap tines at the tip. The insertion
    direction is -Z (head pushed toward the tip side).
  * pitch = depression angle of the camera optical axis below horizontal.

Status: GEOMETRY ONLY. Interfaces marked pending_measurement are placeholders. Nothing is print-fit validated,
load tested or hardware-fit. Zero interference, passing sweeps and retention bookkeeping prove geometric
consistency of the nominal design, not strength, printability, snap-fit force or real fit.

Run:  .venv-cad\\Scripts\\python.exe cad\\build_cad.py
"""
from __future__ import annotations

import itertools
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import cadquery as cq
from cadquery import exporters, importers

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad"
OUT = CAD / "out"

L = json.loads((CAD / "design_parameters.json").read_text(encoding="utf-8"))
D = json.loads((CAD / "detail_parameters.json").read_text(encoding="utf-8"))
C = D["default_clearance"]
PIN_D = D["pin"]["diameter"]
PIN_HEAD_D = D["pin"]["head_diameter"]
PIN_HEAD_H = D["pin"]["head_height"]
SNAP = D["pin"]["snap_tip"]
MIN_ENGAGE = SNAP["min_engagement_beyond_exit_face"]

PARTS: dict[str, tuple[cq.Workplane, dict]] = {}
CHECK_ERRORS: list[dict] = []
COLORS = {
    "tile": (0.72, 0.70, 0.45, 1.0), "cutout": (0.80, 0.65, 0.40, 1.0), "foot": (0.35, 0.35, 0.40, 1.0),
    "post": (0.55, 0.55, 0.60, 1.0), "connector": (0.30, 0.45, 0.70, 1.0), "crossbar": (0.60, 0.60, 0.65, 1.0),
    "block": (0.20, 0.50, 0.80, 1.0), "cradle": (0.90, 0.50, 0.20, 1.0), "bar": (0.30, 0.70, 0.30, 1.0),
    "pin": (0.85, 0.20, 0.20, 1.0), "pad": (0.10, 0.10, 0.10, 0.9), "camera": (0.05, 0.05, 0.05, 0.5),
    "usb": (0.90, 0.10, 0.90, 0.5), "brace": (0.45, 0.60, 0.45, 1.0), "clip": (0.70, 0.40, 0.70, 1.0),
    "plug": (0.40, 0.40, 0.75, 1.0), "coupon": (0.6, 0.6, 0.6, 1.0), "robot": (0.25, 0.25, 0.30, 0.6), "baseplate": (0.15, 0.15, 0.15, 0.8),
}


def add(name: str, wp: cq.Workplane, **meta) -> None:
    PARTS[name] = (wp, meta)


def box(x, y, z, cz=False):
    return cq.Workplane("XY").box(x, y, z, centered=(True, True, cz))


def cyl_z(d, h, x=0.0, y=0.0, z0=0.0):
    return cq.Workplane("XY").circle(d / 2).extrude(h).translate((x, y, z0))


def cyl_y(d, length, x=0.0, z=0.0, y0=None):
    y0 = -length / 2 if y0 is None else y0
    return cq.Workplane("XZ").circle(d / 2).extrude(-length).translate((x, y0, z))


def cyl_x(d, length, y=0.0, z=0.0, x0=None):
    x0 = -length / 2 if x0 is None else x0
    return cq.Workplane("YZ").circle(d / 2).extrude(length).translate((x0, y, z))


def trapezoid_prism(root_w, tip_w, h, length, clearance=0.0):
    rw, tw, hh = root_w + 2 * clearance, tip_w + 2 * clearance, h + clearance
    pts = [(-rw / 2, 0), (rw / 2, 0), (tw / 2, -hh), (-tw / 2, -hh)]
    return cq.Workplane("YZ").polyline(pts).close().extrude(length / 2, both=True)


def notches(wp, n, x_len, y_pos, z_top, size):
    for i in range(n):
        x = -x_len / 2 + size * 2 + i * size * 2.5
        wp = wp.cut(box(size, size * 2, size * 2, cz=True).translate((x, y_pos, z_top)))
    return wp


def snap_pin_solid(d: float, length: float, head_d: float, head_h: float) -> cq.Workplane:
    """Pin along +Z with a positive snap tip (FR3-01): two tines (slot along Y) with external barbs on their +/-X faces.
    Tip at z=0, head at [length, length+head_h]. Barb shoulder at z = barb_lead + barb_len from the tip; the shoulder
    must sit beyond the exit face of the last part by >= MIN_ENGAGE. Release: squeeze the tines together and push back."""
    tl, slot, barb, lead, blen = SNAP["tine_length"], SNAP["slot_width"], SNAP["barb_height"], SNAP["barb_lead_in"], SNAP["barb_length"]
    p = cyl_z(d, length).union(cyl_z(head_d, head_h, z0=length))
    cone = cq.Workplane("XY").circle(d / 2).workplane(offset=lead).circle(d / 2 + barb).loft()
    ring = cyl_z(d + 2 * barb, blen, z0=lead)
    barbs = cone.union(ring)
    keep = box(d + 2 * barb + 2, d - 1.0, lead + blen + 2).translate((0, 0, -1))   # keep only the +/-X portions of the barb ring
    barbs = barbs.intersect(keep)
    p = p.union(barbs)
    p = p.cut(box(slot, d + 2 * barb + 2, tl).translate((0, 0, -0.01)))             # slot thin in X -> tines bend along X
    return p


def place(wp: cq.Workplane, rot_xyz=(0, 0, 0), t=(0, 0, 0)) -> cq.Workplane:
    rx, ry, rz = rot_xyz
    if rx:
        wp = wp.rotate((0, 0, 0), (1, 0, 0), rx)
    if ry:
        wp = wp.rotate((0, 0, 0), (0, 1, 0), ry)
    if rz:
        wp = wp.rotate((0, 0, 0), (0, 0, 1), rz)
    return wp.translate(tuple(t))


def rot_vec(v, rot_xyz):
    x, y, z = v
    rx, ry, rz = (math.radians(a) for a in rot_xyz)
    if rx:
        y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
    if ry:
        x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
    if rz:
        x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
    return (x, y, z)


def volume(wp) -> float:
    """Volume or NaN (never silently 0): callers treat NaN as a failed check (FR3-02)."""
    try:
        v = wp.val().Volume()
        return float(v) if math.isfinite(v) else float("nan")
    except Exception as e:  # noqa: BLE001
        CHECK_ERRORS.append({"op": "volume", "error": repr(e)})
        return float("nan")


def bboxes_disjoint(a, b) -> bool:
    ba, bb = a.val().BoundingBox(), b.val().BoundingBox()
    return ba.xmax < bb.xmin or bb.xmax < ba.xmin or ba.ymax < bb.ymin or bb.ymax < ba.ymin or ba.zmax < bb.zmin or bb.zmax < ba.zmin


def intersect_volume(a, b, label: str = "") -> float:
    """Boolean intersection volume. Exceptions / non-finite results return NaN and are recorded (FR3-02)."""
    try:
        if bboxes_disjoint(a, b):
            return 0.0
        r = a.intersect(b)
        try:
            v = float(r.val().Volume())
        except Exception:  # noqa: BLE001
            if len(r.solids().vals()) == 0:
                return 0.0
            raise
        return v if math.isfinite(v) else float("nan")
    except Exception as e:  # noqa: BLE001
        CHECK_ERRORS.append({"op": "intersect", "pair": label, "error": repr(e)})
        return float("nan")


def distance(a, b, label: str = "") -> float:
    try:
        return float(a.val().distance(b.val()))
    except Exception as e:  # noqa: BLE001
        CHECK_ERRORS.append({"op": "distance", "pair": label, "error": repr(e)})
        return float("nan")


# ============================================================================= coupons
def build_coupons() -> None:
    cp, dv, pin = D["coupons"], D["dovetail"], D["pin"]
    ln, nz = cp["coupon_length"], cp["notch_mm"]
    plate = box(ln, 30, 4)
    rail = trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], ln)
    add("coupon_dovetail_male", plate.union(rail), group="coupon", color="coupon", clearance=0.0)
    for c in cp["dovetail_clearances"]:
        blk = box(ln, 36, dv["height"] + 8)
        cav = trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], ln + 2, clearance=c).translate((0, 0, dv["height"] + 8))
        blk = notches(blk.cut(cav), round(c * 10), ln, 18, dv["height"] + 8, nz)
        add(f"coupon_dovetail_female_c{c:.1f}", blk, group="coupon", color="coupon", clearance=c)
    add("coupon_pin", snap_pin_solid(pin["diameter"], pin["length"], pin["head_diameter"], pin["head_height"]), group="coupon", color="coupon", clearance=0.0, note="snap-tip pin coupon; print lying on its side with the slot horizontal")
    for c in cp["pin_hole_clearances"]:
        pl = notches(box(20, 20, 6).cut(cyl_z(pin["diameter"] + 2 * c, 10, z0=-1)), round(c * 10), 20, 10, 6, nz)
        add(f"coupon_pin_hole_c{c:.1f}", pl, group="coupon", color="coupon", clearance=c, note="6 mm plate: the snap shoulder must clear the far face by >= %.1f mm" % MIN_ENGAGE)
    inner = D["crossbar"]["outer"] - 2 * D["crossbar"]["wall"]
    add("coupon_square_socket", box(inner + 10, inner + 10, 22).cut(box(inner, inner, 22).translate((0, 0, 2))), group="coupon", color="coupon", clearance=0.0)
    for c in cp["square_key_clearances"]:
        k = inner - 2 * c
        plug = notches(box(k, k, 20).union(box(inner + 10, inner + 10, 3).translate((0, 0, 20))), round(c * 10), inner + 10, (inner + 10) / 2, 23, nz)
        add(f"coupon_square_plug_c{c:.1f}", plug, group="coupon", color="coupon", clearance=c)


# ============================================================================= ZED cradle set (FR1-05/07, FR3-05)
def build_cradle() -> dict:
    z = D["zed_cradle"]
    Lc, Dc, Hc = z["camera_envelope_LxDxH"]
    w, f, rw = z["wall"], z["floor"], z["rear_wall"]
    pad = z["contact_pad_thickness"]            # INSTALLED (compressed) thickness
    pad_free = z["contact_pad_free_thickness"]  # free thickness -> preload = pad_free - pad
    bar, ear, usb, dv = z["retention_bar"], z["bar_ear"], z["usb_keepout"], D["dovetail"]
    lip_h, lip_t = z["front_lip_height"], z["front_lip_thickness"]
    pk = z["pad_pocket_depth"]

    cav_L = Lc + 2 * C
    body_L = cav_L + 2 * w
    cav_D = pad + Dc + C
    body_D = lip_t + cav_D + rw
    y_rear_out = body_D / 2
    y_rear_in = y_rear_out - rw
    y_cam_back = y_rear_in - pad
    y_cam_front = y_cam_back - Dc
    y_lip_in = y_cam_front - C
    y_lip_out = -body_D / 2
    z_cam_bot = f + pad
    z_cam_top = z_cam_bot + Hc
    bar_z0 = z_cam_top + pad                    # bar underside sits ON the compressed top pad (0 gap)
    body_H = bar_z0 + bar["thickness"] + 2 * C + w
    ear_y_c = y_cam_back - bar["width"] / 2 - 1.0
    ear_h = bar_z0                              # ears carry the bar at exactly bar_z0
    ear_x = body_L / 2 + ear["width_x"] / 2

    body = box(body_L, body_D, body_H)
    body = body.cut(box(cav_L, y_rear_in - y_lip_in, body_H).translate((0, (y_lip_in + y_rear_in) / 2, z_cam_bot)))
    body = body.cut(box(cav_L, lip_t + 2, body_H).translate((0, y_lip_out + lip_t / 2 - 1, z_cam_bot + lip_h)))
    body = body.cut(box(cav_L, y_rear_in - y_lip_in, pad + 0.01).translate((0, (y_lip_in + y_rear_in) / 2, f)))                                          # floor pad pocket from the lip inner face (no ridge under the camera)
    body = body.cut(box(cav_L - 2 * C - 0.4, pk + 0.01, Hc).translate((0, y_rear_in + pk / 2 - 0.005, z_cam_bot)))                                       # rear pad pocket INTO the rear wall
    # FR14-01: the top pad travels WITH the bar (seated in the bar's underside pocket) and protrudes `pad` below the bar bottom,
    # so the wall slots and the ear tops must pass bar + pad: slot deepened and ears notched by pad_pass (pad protrusion + clearance)
    pad_pass = pad + C
    pad_w = bar["width"] - 2
    for sx in (-1, 1):
        body = body.union(box(ear["width_x"], ear["depth_y"], ear_h).translate((sx * ear_x, ear_y_c, 0)))
        body = body.cut(cyl_z(PIN_D + 2 * C, ear_h + 2, x=sx * ear_x, y=ear_y_c, z0=-1))                                                                  # THROUGH hole for the snap tip
    body_old = body.cut(box(body_L + 2, bar["width"] + 2 * C, bar["thickness"] + 2 * C).translate((0, ear_y_c, bar_z0 - C)))                            # round-5 slot (bar only): kept as the checker's negative control
    body = body.cut(box(body_L + 2, bar["width"] + 2 * C, bar["thickness"] + 2 * C + pad_pass).translate((0, ear_y_c, bar_z0 - C - pad_pass)))          # bar slot: passes bar + protruding pad
    for sx in (-1, 1):
        body = body.cut(box(ear["width_x"] + 2, pad_w + 2 * C, pad_pass + 1).translate((sx * ear_x, ear_y_c, ear_h - pad_pass)))                         # ear-top notch for the pad; the bar rests on the two remaining ledges
    kx = 1 if usb["side"] == "+X" else -1
    usb_y_c = y_cam_front + usb["y_offset_from_camera_front"] + usb["width_y"] / 2
    body = body.cut(box(w + 2, usb["width_y"], body_H).translate((kx * (body_L / 2 - w / 2), usb_y_c, z_cam_bot - 0.01)))
    body = body.union(trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], dv["rail_length"]))
    body = body.cut(cyl_z(PIN_D + 2 * C, dv["height"] + f + 1, z0=-dv["height"] - 0.5))
    body = body.cut(cyl_z(PIN_HEAD_D + 2 * C, PIN_HEAD_H + 0.5, z0=f - PIN_HEAD_H))
    ear_pin_len = int(math.ceil(bar["thickness"] + ear_h + SNAP["barb_lead_in"] + SNAP["barb_length"] + MIN_ENGAGE + 1))
    dat = dict(body_L=body_L, body_D=body_D, body_H=body_H, cav_L=cav_L, y_rear_out=y_rear_out, y_rear_in=y_rear_in, y_cam_back=y_cam_back,
               y_cam_front=y_cam_front, y_lip_in=y_lip_in, y_lip_out=y_lip_out, z_cam_bot=z_cam_bot, z_cam_top=z_cam_top, bar_z0=bar_z0,
               ear_y_c=ear_y_c, ear_h=ear_h, ear_x=ear_x, usb_y_c=usb_y_c, usb_side=kx, lip_h=lip_h, bar_len=body_L + 2 * ear["width_x"],
               pad_installed=pad, pad_free=pad_free, pad_preload=round(pad_free - pad, 3), ear_pin=f"pin_ear_{ear_pin_len}", ear_pin_len=ear_pin_len, rear_pocket=pk)
    add("zed_cradle", body, group="zed", color="cradle", datums=dat, pad_pass_channel_mm=pad_pass, ear_ledges_y_mm=round((ear["depth_y"] - pad_w - 2 * C) / 2, 2),
        note="cavity from NOMINAL envelope + default clearance; wall slots and ear tops pass the bar WITH its top pad (FR14-01); pending_measurement")
    add("zed_cradle_NO_PAD_CHANNEL_negative_control", body_old, group="negative_control", color="cradle", printed=False, note="checker negative control: round-5 bar-only slot; the bar + pad group sweep must hit it")
    bar_wp = box(dat["bar_len"], bar["width"], bar["thickness"])
    for sx in (-1, 1):
        bar_wp = bar_wp.cut(cyl_z(PIN_D + 2 * C, bar["thickness"] + 2, x=sx * ear_x, z0=-1))
    bar_wp = bar_wp.cut(box(cav_L - 2 * C - 0.4, bar["width"] - 2, pk + 0.01).translate((0, 0, -0.01)))     # top-pad pocket on the bar underside, exactly pk deep
    add("zed_retention_bar", bar_wp, group="zed", color="bar", note="slides along X through the wall slots; snap pins through both ears; top-pad pocket on the underside")
    add(dat["ear_pin"], snap_pin_solid(PIN_D, ear_pin_len, PIN_HEAD_D, PIN_HEAD_H), group="zed", color="pin", shaft=ear_pin_len, note="ear pin: through bar + ear, snap tip below the ear")
    add("pin_lock_14", cyl_z(PIN_D, 14).union(cyl_z(PIN_HEAD_D, PIN_HEAD_H, z0=14)), group="zed", color="pin", shaft=14, note="dovetail lock pin, plain: captured by the floor pad + camera above its recessed head (no snap)")
    # pads modelled in the INSTALLED (compressed) state; the parts of the pads that sit in pockets are included
    add("soft_pad_floor", box(cav_L - 2 * C, y_rear_in - y_cam_front - 0.2, pad), group="zed", color="pad", material="TPU candidate", free_thickness=pad_free, installed_thickness=pad)
    add("soft_pad_rear", box(cav_L - 2 * C - 0.4, pad + pk, Hc), group="zed", color="pad", material="TPU candidate", free_thickness=pad_free + pk, installed_thickness=pad + pk)
    add("soft_pad_top", box(cav_L - 2 * C - 0.4, bar["width"] - 2, pad + pk), group="zed", color="pad", material="TPU candidate", free_thickness=pad_free + pk, installed_thickness=pad + pk)
    add("camera_envelope_nominal", box(Lc, Dc, Hc), group="reference", color="camera", printed=False, note="Stereolabs nominal 124.5 x 30.5 x 26.5; pending_measurement")
    up = usb["plug_envelope"]
    plug = box(up["length_x"], up["width_y"], up["height_z"]).union(
        box(up["cable_stub_x"], up["cable_d"], up["cable_d"]).translate((up["length_x"] / 2 + up["cable_stub_x"] / 2, 0, (up["height_z"] - up["cable_d"]) / 2)))
    add("usb_plug_envelope", plug, group="reference", color="usb", printed=False, note="assumed USB-C plug + straight cable stub; position pending_measurement")
    return dat


# ============================================================================= angle block
def build_angle_block(pitch: float) -> dict:
    a, dv, cb = D["angle_block"], D["dovetail"], D["crossbar"]
    sx, sy = a["size_x"], a["size_y"]
    p = math.radians(pitch)
    sp, cpz = math.sin(p), math.cos(p)
    saddle_d = cb["outer"] + C
    half_face = (dv["tip_width"] + 2 * C) / 2 + a["face_margin"]
    depth = dv["height"] + C + a["min_material_under_slot"]
    y_c = -sy / 2 + 2 + half_face * cpz
    y_c = max(y_c, -sy / 2 + 2 + depth * sp - half_face * cpz)
    z_c = saddle_d + 2 + depth * cpz + half_face * sp
    sz = max(z_c + half_face * sp + 2, saddle_d + a["min_material_under_slot"] + 6)
    blk = box(sx, sy, sz)
    blk = blk.cut(box(3 * sx, 3 * sy, 2 * sz).rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, y_c, z_c)))
    blk = blk.cut(trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], sx + 4, clearance=C).rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, y_c, z_c)))
    bd = a["lock_pin_blind_depth"]
    blk = blk.cut(cyl_z(PIN_D + 2 * C, bd + dv["height"] + 2, z0=-(dv["height"] + C) - bd).rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, y_c, z_c)))
    blk = blk.cut(box(sx + 2, cb["outer"] + 2 * C, saddle_d))
    pin_z = cb["outer"] / 2
    blk = blk.cut(cyl_y(PIN_D + 2 * C, sy + 2, z=pin_z))
    add(f"angle_block_{int(pitch)}deg", blk, group="gantry", color="block", pitch_deg=pitch, face_centre=[0, round(y_c, 3), round(z_c, 3)], size=[sx, sy, round(sz, 2)], pin_z=pin_z, saddle_depth=saddle_d)
    return {"y_c": y_c, "z_c": z_c, "sz": sz, "pin_z": pin_z}


# ============================================================================= tubes, connector, foot, brace, clamp, clip, pins
def tube_holes(ln, pl, pitch):
    xs = {-ln / 2 + 10, ln / 2 - 10, ln / 2 + 10}
    x = -ln / 2 + 10
    while x <= ln / 2 - 10 + 1e-9:
        xs.add(round(x, 3))
        x += pitch
    return sorted(xs)


def tube_holes_z(ln, pitch, offset):
    xs = []
    x = -ln / 2 + 10 + offset
    while x <= ln / 2 - 10 + 1e-9:
        xs.append(round(x, 3))
        x += pitch
    return xs


def build_tube(name, p, group, color, ln=None):
    o, w, pl = p["outer"], p["wall"], p["plug_length"]
    ln = p["segment_length"] if ln is None else ln
    inner = o - 2 * w
    cap = 5
    tube = box(ln, o, o, cz=True).cut(box(ln - cap + 1, inner, inner, cz=True).translate((-(cap + 1) / 2, 0, 0)))
    k = inner - 2 * C
    tube = tube.union(box(pl, k, k, cz=True).translate((ln / 2 + pl / 2, 0, 0)))
    holes = tube_holes(ln, pl, p["hole_pitch"])
    for xh in holes:
        tube = tube.cut(cyl_y(PIN_D + 2 * C, o + 2, x=xh, z=0))
    holes_z = []
    if p.get("x_hole_offset") is not None:
        holes_z = tube_holes_z(ln, p["hole_pitch"], p["x_hole_offset"])
        for xh in holes_z:
            tube = tube.cut(cyl_z(PIN_D + 2 * C, o + 2, x=xh, z0=-o / 2 - 1))
    add(name, tube, group=group, color=color, length=ln, outer=o, wall=w, inner=inner, plug=pl, hole_x_local=holes, hole_x_local_zrow=holes_z,
        note="axis-centred; x from -L/2 (socket end) to +L/2+plug; cross holes along Y (hole_x_local) and, for posts, along local Z = global X when stood up")
    return {"holes": holes, "holes_z": holes_z, "inner": inner, "outer": o, "plug": pl, "length": ln}


def build_connector():
    cn, cb, po = D["corner_connector"], D["crossbar"], D["post"]
    sx, sy, sz = cn["size"]
    cb_inner = cb["outer"] - 2 * cb["wall"]
    po_inner = po["outer"] - 2 * po["wall"]
    blk = box(sx, sy, sz)
    blk = blk.cut(box(po_inner + 2 * C, po_inner + 2 * C, po["plug_length"] + C).translate((0, 0, -0.01)))
    blk = blk.cut(cyl_y(PIN_D + 2 * C, sy + 2, z=10))
    cb_z = sz - cn["crossbar_axis_from_top"]
    for sxn in (-1, 1):
        blk = blk.cut(box(cn["pocket_depth"] + 0.02, cb_inner + 2 * C, cb_inner + 2 * C, cz=True).translate((sxn * (sx / 2 - cn["pocket_depth"] / 2 + 0.01), 0, cb_z)))
        blk = blk.cut(cyl_y(PIN_D + 2 * C, sy + 2, x=sxn * (sx / 2 - 10), z=cb_z))
    add("corner_connector", blk, group="gantry", color="connector", size=[sx, sy, sz], crossbar_axis_z=cb_z, note="post plug pocket from below; crossbar plug / double plug pockets on both X faces")
    k = cb_inner - 2 * C
    dp = box(cn["double_plug_length"], k, k, cz=True)
    for xh in (-cn["double_plug_length"] / 2 + 10, cn["double_plug_length"] / 2 - 10):
        dp = dp.cut(cyl_y(PIN_D + 2 * C, k + 2, x=xh))
    add("double_plug", dp, group="gantry", color="plug", note="joins the left connector pocket and the first crossbar socket end")
    return {"cb_z": cb_z, "size": [sx, sy, sz]}


def build_foot():
    fp, po = D["foot"], D["post"]
    px, py, pz = fp["plate"]
    foot = box(px, py, pz).union(box(fp["boss"], fp["boss"], fp["boss_height"]).translate((0, 0, pz)))
    foot = foot.cut(box(po["outer"] + 2 * C, po["outer"] + 2 * C, fp["socket_depth"] + 0.01).translate((0, 0, pz + fp["boss_height"] - fp["socket_depth"])))
    top = pz + fp["boss_height"]
    pin_z = top - fp["socket_depth"] + 10
    foot = foot.cut(cyl_y(PIN_D + 2 * C, fp["boss"] + 2, z=pin_z))
    a = fp["anchor_pin_square"] / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            foot = foot.cut(cyl_z(PIN_D + 2 * C, pz + 2, x=sx * a, y=sy * a, z0=-1))
            foot = foot.cut(cyl_z(PIN_HEAD_D + 2 * C, PIN_HEAD_H + 0.5, x=sx * a, y=sy * a, z0=pz - PIN_HEAD_H))
    lug = fp["rear_lug"]
    lug_x = -(po["outer"] / 2 + D["brace"]["thickness"] + lug["width_x"] / 2)   # outside the brace plane: clear of the boss pin corridor
    foot = foot.union(box(lug["width_x"], lug["thickness_y"], lug["height"]).translate((lug_x, lug["y_from_centre"], pz)))
    lug_hole_z = pz + lug["height"] - 10
    foot = foot.cut(cyl_x(PIN_D + 2 * C, lug["width_x"] + 2, y=lug["y_from_centre"], z=lug_hole_z).translate((lug_x, 0, 0)))
    meta = dict(group="gantry", color="foot", pin_z=pin_z, socket_depth=fp["socket_depth"], top=top, anchor_half=a, lug_y=lug["y_from_centre"], lug_hole_z=lug_hole_z)
    add("foot_L", foot, lug_x=lug_x, note=fp["note"], **meta)
    add("foot_R", foot.mirror("YZ"), lug_x=-lug_x, note=fp["note"] + " (mirror of foot_L)", **meta)
    return {"pin_z": pin_z, "socket_depth": fp["socket_depth"], "top": top, "anchor_half": a, "lug_x": lug_x, "lug_y": lug["y_from_centre"], "lug_hole_z": lug_hole_z}


def build_brace(name, pitch):
    b = D["brace"]
    ln = pitch + 2 * b["end_margin"]
    bar = box(ln, b["width"], b["thickness"])
    for sx in (-1, 1):
        bar = bar.cut(cyl_z(PIN_D + 2 * C, b["thickness"] + 2, x=sx * pitch / 2, z0=-1))
    add(name, bar, group="gantry", color="brace", hole_pitch=pitch, length=ln, note="flat bar; local: along X, thickness along Z (z in [0,t])")


def build_spacer():
    b = D["brace"]
    add("brace_spacer", box(b["width"], b["width"], b["spacer_thickness"]).cut(cyl_z(PIN_D + 2 * C, b["spacer_thickness"] + 2, z0=-1)), group="gantry", color="brace", note="5 mm face offset between the 40 post and the 30 crossbar")


def build_desk_clamp():
    """Wedge-locked C-clamp over the tile front edge + desk edge. Local: x centred, y=0 at the desk edge (tile front face), z=0 at
    the desk top. The wedge is captured by a snap pin through the clamp's bottom arm sitting in the wedge's heel notch (FR3-01)."""
    dc = D["desk_edge_clamp"]
    th = D["tile"]["height"]
    W, L_arm = dc["width_x"], dc["arm_depth_y"]
    t_top, t_web, t_bot = dc["top_arm_thickness"], dc["web_thickness"], dc["bottom_arm_thickness"]
    t_desk, travel = dc["desk_thickness_nominal"], dc["clamp_travel"]
    z_bot_face = -(t_desk + travel)
    pts = [(-t_web, th + t_top), (L_arm, th + t_top), (L_arm, th), (0, th), (0, z_bot_face + travel), (L_arm, z_bot_face), (L_arm, z_bot_face - t_bot), (-t_web, z_bot_face - t_bot)]
    clamp = cq.Workplane("YZ").polyline(pts).close().extrude(W / 2, both=True)
    pin_y = L_arm - 15
    slope_at_pin = z_bot_face + travel * (1 - pin_y / L_arm)          # inclined arm top face at the pin's y
    pin_z = slope_at_pin - t_bot / 2 + 0.5                            # inside the bottom arm, just under its inclined face
    clamp = clamp.cut(cyl_x(PIN_D + 2 * C, W + 2, y=pin_y, z=pin_z))
    add("desk_edge_clamp", clamp, group="platform", color="foot", printed=True, wedge_pin=[pin_y, pin_z], note=dc["note"] + f"; nominal desk {t_desk} mm, travel {travel} mm")
    wl = dc["wedge_length"]
    wpts = [(0, -t_desk), (wl, -t_desk), (wl, z_bot_face + travel * (1 - wl / L_arm)), (0, z_bot_face + travel)]
    wedge = cq.Workplane("YZ").polyline(wpts).close().extrude(W / 2 - 1, both=True)
    # heel notch: half-round groove in the wedge underside above the pin so the (protruding) pin blocks the wedge from backing out
    wedge = wedge.cut(cyl_x(PIN_D + 2 * C + 0.6, W, y=pin_y, z=pin_z))
    add("clamp_wedge", wedge, group="platform", color="brace", printed=True, note="driven in from the desk edge; retained by the clamp's cross pin in its heel notch; final position depends on the real desk thickness")
    return {"z_bottom": z_bot_face - t_bot, "top_arm_z": th + t_top, "pin_y": pin_y, "pin_z": pin_z}


def build_pins():
    sp = snap_pin_solid
    add("pin_long_60", sp(PIN_D, 60, PIN_HEAD_D, PIN_HEAD_H), group="gantry", color="pin", shaft=60, note="angle block / cable clip through the crossbar; snap tip")
    add("pin_tube_52", sp(PIN_D, 52, PIN_HEAD_D, PIN_HEAD_H), group="gantry", color="pin", shaft=52, note="40 post joints; snap tip")
    add("pin_foot_62", sp(PIN_D, 62, PIN_HEAD_D, PIN_HEAD_H), group="gantry", color="pin", shaft=62, note="54 foot boss + post; snap tip")
    add("pin_conn_68", sp(PIN_D, 68, PIN_HEAD_D, PIN_HEAD_H), group="gantry", color="pin", shaft=68, note="60 connector; snap tip")
    add("pin_tube_42", sp(PIN_D, 42, PIN_HEAD_D, PIN_HEAD_H), group="gantry", color="pin", shaft=42, note="30 crossbar joints / brace+lug; snap tip")
    add("pin_brace_70", sp(PIN_D, 70, PIN_HEAD_D, PIN_HEAD_H), group="gantry", color="pin", shaft=70, note="brace (+spacer) + tube; snap tip")
    add("pin_clamp_52", sp(PIN_D, 52, PIN_HEAD_D, PIN_HEAD_H), group="platform", color="pin", shaft=52, note="desk clamp wedge retention across the 40 mm clamp; snap tip")
    add("pin_tile_28", cyl_z(PIN_D, 28).union(cyl_z(PIN_HEAD_D, PIN_HEAD_H, z0=28)), group="platform", color="pin", shaft=28, note="vertical tile / anchor pin, plain: captured by gravity + recessed head + blind hole or desk below (no snap)")


def build_cable_clip():
    cc, cb = D["cable_clip"], D["crossbar"]
    ch = cb["outer"] + 2 * C
    w = cc["wall"]
    sad = cb["outer"] + C
    body = box(cc["length_x"], ch + 2 * w, sad + w)
    body = body.cut(box(cc["length_x"] + 2, ch, sad).translate((0, 0, -0.01)))
    loop_h = cc["cable_diameter"] + 2 * w
    loop = box(cc["length_x"], loop_h, loop_h).translate((0, 0, sad + w - 0.01))
    loop = loop.cut(box(cc["length_x"] + 2, cc["cable_diameter"] + 2 * C, cc["cable_diameter"] + 2 * C, cz=True).translate((0, 0, sad + w + loop_h / 2)))
    loop = loop.cut(box(cc["length_x"] + 2, 2.5, loop_h / 2).translate((0, 0, sad + w + loop_h * 0.75)))
    body = body.union(loop)
    body = body.cut(cyl_y(PIN_D + 2 * C, ch + 2 * w + 2, z=cb["outer"] / 2))
    add("cable_clip", body, group="gantry", color="clip", outer_y=ch + 2 * w, note="full-wrap saddle on the crossbar, pinned at crossbar centre height")


# ============================================================================= tiles
def tile_body(top_plate, solid_zone=None):
    t = D["tile"]
    s, h, w, rib = t["size"], t["height"], t["wall"], t["rib"]
    body = box(s, s, h)
    pocket = (s - 2 * w - rib) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            off = (pocket + rib) / 2
            body = body.cut(box(pocket, pocket, h - top_plate).translate((sx * off, sy * off, -0.01)))
    if solid_zone is not None:
        zx, zy, zw, zd = solid_zone
        body = body.union(box(zw, zd, h).translate((zx, zy, 0)))
    return body


def add_keys(body):
    t = D["tile"]
    s, h, k = t["size"], t["height"], t["key"]
    pin_d = PIN_D + 2 * C
    zc = h / 2
    for off in (-k["offset"], k["offset"]):
        body = body.union(box(k["protrusion"], k["length"], k["height"], cz=True).translate((s / 2 + k["protrusion"] / 2, off, zc)))
        body = body.union(box(k["length"], k["protrusion"], k["height"], cz=True).translate((off, s / 2 + k["protrusion"] / 2, zc)))
        body = body.cut(box(k["protrusion"] + C, k["length"] + 2 * C, k["height"] + 2 * C, cz=True).translate((-s / 2 + (k["protrusion"] + C) / 2 - 0.01, off, zc)))
        body = body.cut(box(k["length"] + 2 * C, k["protrusion"] + C, k["height"] + 2 * C, cz=True).translate((off, -s / 2 + (k["protrusion"] + C) / 2 - 0.01, zc)))
        for (hx, hy) in ((s / 2 + k["protrusion"] / 2, off), (off, s / 2 + k["protrusion"] / 2), (-s / 2 + k["protrusion"] / 2, off), (off, -s / 2 + k["protrusion"] / 2)):
            body = body.cut(cyl_z(pin_d, h + 2, x=hx, y=hy, z0=-1))
            body = body.cut(cyl_z(PIN_HEAD_D + 2 * C, PIN_HEAD_H + 0.5, x=hx, y=hy, z0=h - PIN_HEAD_H))
    return body


def build_tiles(foot):
    t = D["tile"]
    cut = t["cutout"]
    s, h = t["size"], t["height"]
    add("platform_tile", add_keys(tile_body(t["top_plate"])), group="platform", color="tile", size=s, note="ribbed underside; rests on the desk")
    fx, fy = cut["design_keepout_xy"]
    cl = cut["clearance"]
    half_w = fx / 2 + cl
    rear_local = (s / 2 + fy / 2 + cl) - s / 2
    base = add_keys(tile_body(t["top_plate"]))
    kp = t["key"]["protrusion"] + 1
    cut_w = half_w + kp
    cR = base.cut(box(cut_w, (rear_local + s / 2) + 1, h + 2).translate((s / 2 + kp - cut_w / 2, (rear_local - s / 2) / 2 - 0.5, -1)))
    cL = base.cut(box(cut_w, (rear_local + s / 2) + 1, h + 2).translate((-(s / 2 + kp - cut_w / 2), (rear_local - s / 2) / 2 - 0.5, -1)))
    note = f"keep-out {cut['design_keepout_xy']} + {cl} mm per side, open to the front edge; {cut['note']}"
    add("platform_tile_cutout_R", cR, group="platform", color="cutout", note="tile LEFT of a base seam, open on +X; " + note)
    add("platform_tile_cutout_L", cL, group="platform", color="cutout", note="tile RIGHT of a base seam, open on -X; " + note)
    a = foot["anchor_half"]
    zone = 2 * a + 20
    gx = L["camera_gantry"]["post_x_positions"]
    offs = {"L": gx[0] - (s / 2 + int(gx[0] // s) * s), "R": gx[1] - (s / 2 + int(gx[1] // s) * s)}
    pin_into_tile = 28 - (D["foot"]["plate"][2] - PIN_HEAD_H)
    for side, ox in offs.items():
        body = add_keys(tile_body(t["top_plate"], (ox, 0, zone, zone)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                body = body.cut(cyl_z(PIN_D + 2 * C, pin_into_tile + 1.5, x=ox + sx * a, y=sy * a, z0=h - pin_into_tile - 0.5))
        add(f"platform_tile_anchor_{side}", body, group="platform", color="cutout", anchor_offset_x=ox, blind_depth=pin_into_tile + 0.5, note="foot anchor tile: solid zone + 4 blind holes for pin_tile_28 through the foot plate")
    lugp = D["brace"]["anchor_lug"]
    gy = L["camera_gantry"]["gantry_y"]
    ly_abs = gy - D["brace"]["front_anchor_dy"]
    ly = ly_abs - (s / 2 + int(ly_abs // s) * s)
    po = D["post"]["outer"]
    info = {"anchor_offsets": offs, "lug_local_y": ly, "lug_hole_z": h + lugp["height"] - 10, "lug_x_offsets": {}}
    for side, ox, sign in (("L", offs["L"], -1), ("R", offs["R"], 1)):
        lug_x = ox + sign * (po / 2 + D["brace"]["thickness"] + lugp["width_x"] / 2)      # OUTSIDE the brace plane (brace between lug and post)
        body = add_keys(tile_body(t["top_plate"], (lug_x, ly, lugp["width_x"] + 20, lugp["thickness_y"] + 20)))
        body = body.union(box(lugp["width_x"], lugp["thickness_y"], lugp["height"]).translate((lug_x, ly, h)))
        body = body.cut(cyl_x(PIN_D + 2 * C, lugp["width_x"] + 2, y=ly, z=h + lugp["height"] - 10).translate((lug_x, 0, 0)))
        info["lug_x_offsets"][side] = lug_x
        add(f"platform_tile_brace_anchor_{side}", body, group="platform", color="cutout", lug_local=[lug_x, ly], note="front YZ-brace anchor tile: lug with X-axis pin hole on a solid zone")
    return info


def build_robot_references():
    rr = D["robot_reference"]
    info = {}
    try:
        plate = importers.importStep(str(ROOT / rr["baseplate_step"]))
        bb = plate.val().BoundingBox()
        plate = plate.translate((-(bb.xmin + bb.xlen / 2), -(bb.ymin + bb.ylen / 2), -bb.zmin))
        add("nexarm_baseplate_official", plate, group="reference", color="baseplate", printed=False, note="official STEP, centred, UNSCALED; hole pattern not verified against the delivered arms")
        info["baseplate_bbox"] = [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)]
    except Exception:  # noqa: BLE001
        info["baseplate_import_error"] = traceback.format_exc()
    env = rr["base_link_envelope"]
    add("nexarm_base_link_envelope", cyl_z(env["diameter"], env["height"]), group="reference", color="robot", printed=False, note=env["source"] + "; cylinder envelope only")
    return info


# ============================================================================= scenes
class Scene:
    def __init__(self, name):
        self.name = name
        self.instances: list[dict] = []
        self.solids: dict[str, cq.Workplane] = {}

    def add(self, inst_name, part, t=(0, 0, 0), rot=(0, 0, 0), status="designed", **extra):
        wp, meta = PARTS[part]
        solid = place(wp, rot, t)
        self.solids[inst_name] = solid
        self.instances.append({
            "instance": inst_name, "part": part, "stl": f"cad/out/stl/{part}.stl", "step": f"cad/out/step/{part}.step",
            "translation_mm": [float(v) for v in t], "rotation_deg_xyz": [float(v) for v in rot],      # full precision (FR3-03)
            "color_rgba": list(COLORS.get(meta.get("color", "tile"), (0.5, 0.5, 0.5, 1.0))),
            "material": meta.get("material", "PETG candidate" if meta.get("printed", True) else "reference (not printed)"),
            "printed": meta.get("printed", True), "status": status, **extra,
        })
        return solid

    def to_assembly(self):
        assy = cq.Assembly(name=self.name)
        for inst in self.instances:
            assy.add(self.solids[inst["instance"]], name=inst["instance"], color=cq.Color(*inst["color_rgba"]))
        return assy

    def export(self, step_path, svg_views=None):
        assy = self.to_assembly()
        try:
            assy.export(str(step_path))
        except Exception:  # noqa: BLE001
            assy.save(str(step_path))
        if svg_views:
            comp = assy.toCompound()
            for view, d in svg_views.items():
                exporters.export(comp, str(OUT / "drawings" / f"{self.name}_{view}.svg"), opt={"projectionDir": d, "width": 1200, "height": 800, "showAxes": True, "marginLeft": 20, "marginTop": 20})

    def pairwise_interference(self, skip_pairs=None, tol=0.01, solids=None):
        solids = self.solids if solids is None else solids
        hits, errors, checked = [], [], 0
        for a, b in itertools.combinations(list(solids), 2):
            if skip_pairs and frozenset((a, b)) in skip_pairs:
                continue
            v = intersect_volume(solids[a], solids[b], label=f"{a}|{b}")
            checked += 1
            if math.isnan(v):
                errors.append({"a": a, "b": b, "error": "boolean/volume failure (see check_errors)"})
            elif v > tol:
                hits.append({"a": a, "b": b, "intersection_volume_mm3": round(v, 3)})
        return {"pairs_checked": checked, "tolerance_mm3": tol, "interferences": hits, "errors": errors, "pass": not hits and not errors}

    def sweep_check(self, label, sweep, exclude, tol=0.01, only=None):
        hits, errors = [], []
        for n, s in self.solids.items():
            if n in exclude or (only is not None and n not in only):
                continue
            v = intersect_volume(sweep, s, label=f"sweep:{label}|{n}")
            if math.isnan(v):
                errors.append(n)
            elif v > tol:
                hits.append({"blocked_by": n, "volume_mm3": round(v, 3)})
        return {"check": label, "excluded": sorted(exclude), "blocked": hits, "errors": errors, "pass": not hits and not errors}


def pin_geometry(inst: dict) -> dict:
    meta = PARTS[inst["part"]][1]
    L_ = meta["shaft"]
    d = rot_vec((0, 0, 1), inst["rotation_deg_xyz"])
    t = inst["translation_mm"]
    return {"shaft": L_, "dir_tip_to_head": d, "tip": tuple(t), "head_outer_face": tuple(t[i] + d[i] * (L_ + PIN_HEAD_H) for i in range(3))}


def approach_corridor(inst: dict, travel: float | None = None) -> cq.Workplane:
    """Head-diameter cylinder from the head's outer face extending AWAY from the parts by `travel` (default: shaft length)."""
    g = pin_geometry(inst)
    travel = g["shaft"] if travel is None else travel
    return place(cyl_z(PIN_HEAD_D, travel), inst["rotation_deg_xyz"], g["head_outer_face"])


def retention_engagement(sc: Scene, inst: dict, others: list[str]) -> dict:
    """Distance of the snap shoulder beyond the exit face of the last part along the pin axis (FR3-01)."""
    g = pin_geometry(inst)
    d = g["dir_tip_to_head"]
    tip = g["tip"]
    # probe slightly WIDER than the clearance hole so it meets the material around the hole (the pin itself sits in air)
    shaft = place(cq.Workplane("XY").circle((PIN_D + 2 * C) / 2 + 0.5).extrude(g["shaft"]), inst["rotation_deg_xyz"], tip)
    exit_coord = None
    stack = []
    for n in others:
        s = sc.solids[n]
        if bboxes_disjoint(shaft, s):
            continue
        try:
            inter = shaft.intersect(s)
            if len(inter.solids().vals()) == 0:
                continue
            bb = inter.val().BoundingBox()
        except Exception as e:  # noqa: BLE001
            CHECK_ERRORS.append({"op": "retention", "pair": f"{inst['instance']}|{n}", "error": repr(e)})
            return {"instance": inst["instance"], "error": repr(e), "pass": False}
        # measure in the PIN's own frame (inverse of place): exact axial extent even for tilted pins
        rx, ry, rz = inst["rotation_deg_xyz"]
        local = inter.translate((-tip[0], -tip[1], -tip[2]))
        if rz:
            local = local.rotate((0, 0, 0), (0, 0, 1), -rz)
        if ry:
            local = local.rotate((0, 0, 0), (0, 1, 0), -ry)
        if rx:
            local = local.rotate((0, 0, 0), (1, 0, 0), -rx)
        lb = local.val().BoundingBox()
        lo, hi = lb.zmin, lb.zmax
        stack.append({"part": n, "from_tip": round(lo, 2), "to_tip": round(hi, 2)})
        exit_coord = lo if exit_coord is None else min(exit_coord, lo)
    shoulder = SNAP["barb_lead_in"] + SNAP["barb_length"]
    is_snap = "snap" in PARTS[inst["part"]][1].get("note", "") and "no snap" not in PARTS[inst["part"]][1].get("note", "")
    if exit_coord is None:
        return {"instance": inst["instance"], "pass": False, "reason": "pin touches no part"}
    engagement = exit_coord - shoulder
    res = {"instance": inst["instance"], "part": inst["part"], "shaft": g["shaft"], "exit_face_from_tip": round(exit_coord, 2), "shoulder_from_tip": shoulder,
           "engagement_beyond_exit_face": round(engagement, 2), "stack": stack, "snap": is_snap}
    res["pass"] = (engagement >= MIN_ENGAGE) if is_snap else True
    if not is_snap:
        res["retention"] = PARTS[inst["part"]][1].get("note", "")
    return res


def camera_mount_scene(pitch, cr, ab, origin=(0, 0, 0), name=None, crossbar_part="crossbar_segment_260", crossbar_hole_x=0.0, include_crossbar=True):
    cb_o = D["crossbar"]["outer"]
    ox, oy, oz = origin
    sc = Scene(name or f"assembly_camera_mount_{int(pitch)}deg")
    if include_crossbar:
        sc.add("crossbar", crossbar_part, t=(ox - crossbar_hole_x, oy, oz))
    sc.add(f"angle_block_{int(pitch)}deg", f"angle_block_{int(pitch)}deg", t=(ox, oy, oz - cb_o / 2))
    sy = D["angle_block"]["size_y"]
    y_face = oy + sy / 2
    sc.add("pin_block_crossbar", "pin_long_60", t=(ox, y_face - 60, oz), rot=(-90, 0, 0))
    face = (ox, oy + ab["y_c"], oz - cb_o / 2 + ab["z_c"])
    rot = (pitch, 0, 0)

    def on_face(local_t):
        gx, gy, gz = rot_vec(local_t, rot)
        return (face[0] + gx, face[1] + gy, face[2] + gz)

    z = D["zed_cradle"]
    Lc, Dc, Hc = z["camera_envelope_LxDxH"]
    pad, pk = cr["pad_installed"], cr["rear_pocket"]
    sc.add("cradle", "zed_cradle", t=face, rot=rot)
    sc.add("pin_dovetail_lock", "pin_lock_14", t=on_face((0, 0, -(D["dovetail"]["height"] + D["angle_block"]["lock_pin_blind_depth"]))), rot=rot)
    sc.add("soft_pad_floor", "soft_pad_floor", t=on_face((0, (cr["y_cam_front"] + cr["y_rear_in"]) / 2 - 0.1, z["floor"])), rot=rot)
    sc.add("soft_pad_rear", "soft_pad_rear", t=on_face((0, cr["y_rear_in"] + pk / 2 - pad / 2, cr["z_cam_bot"])), rot=rot)
    sc.add("camera_envelope_nominal", "camera_envelope_nominal", t=on_face((0, (cr["y_cam_front"] + cr["y_cam_back"]) / 2, cr["z_cam_bot"])), rot=rot, status="reference")
    sc.add("soft_pad_top", "soft_pad_top", t=on_face((0, cr["ear_y_c"], cr["z_cam_top"])), rot=rot)
    sc.add("retention_bar", "zed_retention_bar", t=on_face((0, cr["ear_y_c"], cr["bar_z0"])), rot=rot)
    bar_top = cr["bar_z0"] + z["retention_bar"]["thickness"]
    epl = cr["ear_pin_len"]
    for sx, nm in ((-1, "pin_ear_left"), (1, "pin_ear_right")):
        sc.add(nm, cr["ear_pin"], t=on_face((sx * cr["ear_x"], cr["ear_y_c"], bar_top - epl)), rot=rot)
    up = z["usb_keepout"]["plug_envelope"]
    plug_local = (cr["usb_side"] * (Lc / 2 + up["length_x"] / 2), cr["usb_y_c"], cr["z_cam_bot"] + (Hc - up["height_z"]) / 2 + z["usb_keepout"]["z_offset_from_camera_bottom"])
    sc.add("usb_plug_envelope", "usb_plug_envelope", t=on_face(plug_local), rot=rot, status="reference")

    report = {"pitch_deg": pitch}
    contact_pairs = {frozenset((p_, "camera_envelope_nominal")) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")} | {frozenset(("soft_pad_top", "retention_bar")), frozenset(("soft_pad_floor", "cradle")), frozenset(("soft_pad_rear", "cradle"))}
    report["pairwise"] = sc.pairwise_interference(skip_pairs=contact_pairs)

    def pair(a, b):
        return {"distance_mm": round(distance(sc.solids[a], sc.solids[b], f"{a}|{b}"), 4), "penetration_mm3": round(intersect_volume(sc.solids[a], sc.solids[b], f"{a}|{b}"), 4)}

    contacts = {"bar_to_top_pad": pair("retention_bar", "soft_pad_top"), "top_pad_to_camera": pair("soft_pad_top", "camera_envelope_nominal"),
                "camera_to_floor_pad": pair("camera_envelope_nominal", "soft_pad_floor"), "floor_pad_to_cradle": pair("soft_pad_floor", "cradle"),
                "camera_to_rear_pad": pair("camera_envelope_nominal", "soft_pad_rear"), "rear_pad_to_cradle": pair("soft_pad_rear", "cradle")}
    clearances = {"camera_to_cradle_min": pair("camera_envelope_nominal", "cradle")}
    contact_ok = all(v["distance_mm"] <= 0.001 and v["penetration_mm3"] == 0 for v in contacts.values())
    clear_ok = abs(clearances["camera_to_cradle_min"]["distance_mm"] - C) <= 0.02 and clearances["camera_to_cradle_min"]["penetration_mm3"] == 0
    report["pad_contact"] = {"policy": f"soft pads PRELOADED: free {cr['pad_free']} mm compressed to {cr['pad_installed']} mm ({cr['pad_preload']} mm) on floor, rear and top; located by pockets (floor/rear in the cradle, top in the bar underside)",
                             "allowed_camera_play_mm": {"x": 2 * C, "y_front_lip": C, "z": 0.0}, "contacts": contacts, "clearances": clearances,
                             "contact_pass": contact_ok, "clearance_pass": clear_ok, "note": "distance 0 = touching faces, penetration must be 0; TPU behaviour and vibration retention untested"}
    sweeps = {}
    by_name = {i["instance"]: i for i in sc.instances}
    for nm in ("pin_block_crossbar", "pin_ear_left", "pin_ear_right"):
        sweeps[nm] = sc.sweep_check(f"{nm} approach corridor (head outward, travel = shaft)", approach_corridor(by_name[nm]), {nm})
    lock_sw = place(cyl_z(PIN_HEAD_D, 60), rot, on_face((0, 0, z["floor"])))
    sweeps["pin_dovetail_lock_before_camera"] = sc.sweep_check("lock pin from the empty cavity (stage before pads/camera/bar)", lock_sw, {"pin_dovetail_lock", "camera_envelope_nominal", "soft_pad_floor", "soft_pad_rear", "soft_pad_top", "retention_bar", "pin_ear_left", "pin_ear_right"})
    bar_len = cr["bar_len"]
    # FR14-01: the moving group is bar + top pad (seated in the bar pocket, protruding `pad_installed` below the bar); both are X-prisms, so
    # the exact swept volume of the reverse slide (+X, before ear pins / USB) is the part box extended by the travel
    group_excl = {"retention_bar", "soft_pad_top", "pin_ear_left", "pin_ear_right", "usb_plug_envelope"}
    bar_sweep = place(box(2 * bar_len, z["retention_bar"]["width"], z["retention_bar"]["thickness"]).translate((bar_len / 2, 0, 0)), rot, on_face((0, cr["ear_y_c"], cr["bar_z0"])))
    pad_len, pad_w, pad_h = cr["cav_L"] - 2 * C - 0.4, z["retention_bar"]["width"] - 2, cr["pad_installed"] + cr["rear_pocket"]
    pad_sweep = place(box(pad_len + 2 * bar_len, pad_w, pad_h).translate((bar_len, 0, 0)), rot, on_face((0, cr["ear_y_c"], cr["z_cam_top"])))
    sweeps["retention_bar_slide_in_from_+X"] = sc.sweep_check("retention bar slides in along +X (moving group bar + top pad; before ear pins / USB)", bar_sweep, group_excl)
    sweeps["top_pad_slides_with_bar_from_+X"] = sc.sweep_check("top pad (installed thickness, seated in the bar pocket) slides with the bar through the ear notches and wall slots; sliding contact with the camera top is coplanar (0 volume)", pad_sweep, group_excl)
    old = place(PARTS["zed_cradle_NO_PAD_CHANNEL_negative_control"][0], rot, face)
    v_old = intersect_volume(pad_sweep, old, "neg_pad_channel")
    report["pad_channel_negative_control"] = {"pad_sweep_hits_round5_cradle_mm3": round(v_old, 3), "pass": v_old > 1.0,
                                              "note": "the round-5 slot (bar only) must block the pad: proves the group sweep sees the pad"}
    report["bar_pad_insertion_policy"] = {"sequence": "floor pad, rear pad, camera -> top pad seated in the bar underside pocket -> bar + pad slid in from +X through the ear notch and the wall slot -> ear snap pins -> USB plug",
                                          "flexible_step": f"the top pad is FREE {cr['pad_free'] + cr['rear_pocket']} mm and installed {cr['pad_installed'] + cr['rear_pocket']} mm: it is pre-compressed {cr['pad_preload']} mm ({round(100 * cr['pad_preload'] / (cr['pad_free'] + cr['rear_pocket']))} %) by the slide-in: compression STARTS as the pad enters the ear notch (nominally ~0.2 mm, free pad 2.5 vs notch + ledge geometry) and reaches the full value over the camera top (supervisor round 17 clarification); rigid channel clearance {C} mm; insertion force, TPU friction and wear are NOT measured",
                                          "release": "pull the ear snap pins, slide the bar + pad out toward +X (same channel)"}
    usb_len = up["length_x"] + up["cable_stub_x"] + 60
    usb_sw = place(box(usb_len, up["width_y"], up["height_z"]).translate((cr["usb_side"] * (usb_len / 2 - up["length_x"] / 2), 0, 0)), rot, on_face(plug_local))
    sweeps["usb_plug_out_along_side"] = sc.sweep_check("USB plug + cable withdrawn straight out of the side", usb_sw, {"usb_plug_envelope", "camera_envelope_nominal"})
    cradle_sw = place(box(cr["body_L"] * 2, cr["body_D"], cr["body_H"]).translate((cr["body_L"] / 2, 0, 0)), rot, face)
    sweeps["cradle_dovetail_slide_from_+X"] = sc.sweep_check("cradle slides onto the block along +X (before lock pin)", cradle_sw, {"cradle", "retention_bar", "pin_ear_left", "pin_ear_right", "pin_dovetail_lock", "soft_pad_floor", "soft_pad_rear", "soft_pad_top", "camera_envelope_nominal", "usb_plug_envelope"})
    report["sweeps"] = sweeps
    report["retention"] = [retention_engagement(sc, by_name[nm], [n for n in sc.solids if n != nm]) for nm in ("pin_block_crossbar", "pin_ear_left", "pin_ear_right", "pin_dovetail_lock")]
    cam_c = on_face((0, (cr["y_cam_front"] + cr["y_cam_back"]) / 2, cr["z_cam_bot"] + Hc / 2))
    report["camera_centre_mm"] = [round(v, 3) for v in cam_c]
    report["camera_optical_axis_direction"] = [0, round(-math.cos(math.radians(pitch)), 4), round(-math.sin(math.radians(pitch)), 4)]
    report["front_lip_mm"] = cr["lip_h"]
    report["all_sweeps_pass"] = all(v["pass"] for v in sweeps.values())
    report["retention_pass"] = all(r.get("pass") for r in report["retention"])
    report["scene_pass"] = report["pairwise"]["pass"] and report["all_sweeps_pass"] and report["retention_pass"] and contact_ok and clear_ok and report["pad_channel_negative_control"]["pass"]
    return sc, report


def view_check(cam_c, pitch):
    hfov, vfov = D["zed_cradle"]["fov_deg_hv_nominal"]
    ws = L["shared_workspace_mm"]
    z_top = ws["z_top"]
    p = math.radians(pitch)
    fwd = (0.0, -math.cos(p), -math.sin(p))
    up = (0.0, -math.sin(p), math.cos(p))
    right = (1.0, 0.0, 0.0)
    th, tv = math.tan(math.radians(hfov / 2)), math.tan(math.radians(vfov / 2))
    corners = {}
    for nm, (sh, sv) in {"top_left": (-1, 1), "top_right": (1, 1), "bottom_left": (-1, -1), "bottom_right": (1, -1)}.items():
        ray = tuple(fwd[i] + sh * th * right[i] + sv * tv * up[i] for i in range(3))
        if ray[2] >= -1e-9:
            corners[nm] = "above horizon"
            continue
        s = (z_top - cam_c[2]) / ray[2]
        corners[nm] = [round(cam_c[0] + s * ray[0], 1), round(cam_c[1] + s * ray[1], 1), z_top]
    axis_hit = None
    if fwd[2] < 0:
        s = (z_top - cam_c[2]) / fwd[2]
        axis_hit = [round(cam_c[0] + s * fwd[0], 1), round(cam_c[1] + s * fwd[1], 1), z_top]
    inside = {}
    for nm, (x, y) in {"ws_front_left": (ws["x"][0], ws["y"][0]), "ws_front_right": (ws["x"][1], ws["y"][0]), "ws_back_left": (ws["x"][0], ws["y"][1]), "ws_back_right": (ws["x"][1], ws["y"][1])}.items():
        d = (x - cam_c[0], y - cam_c[1], z_top - cam_c[2])
        f = sum(d[i] * fwd[i] for i in range(3))
        if f <= 0:
            inside[nm] = False
            continue
        inside[nm] = bool(abs(sum(d[i] * right[i] for i in range(3)) / f) <= th and abs(sum(d[i] * up[i] for i in range(3)) / f) <= tv)
    return {"fov_deg_hv_nominal": [hfov, vfov], "camera_centre_mm": [round(v, 2) for v in cam_c], "pitch_deg": pitch, "optical_axis_hits_platform_at": axis_hit,
            "footprint_corners_on_platform_top": corners, "shared_workspace_mm": ws, "workspace_corners_inside_frustum": inside, "all_workspace_corners_visible": all(inside.values()),
            "note": "nominal FOV and nominal pose only; not a calibration; occlusion by the arms is not evaluated"}


def bench_scene(cr, ab_default, pitch, tubes, conn, foot, tiles, clamp):
    b, r, g = L["bench"], L["robot_layout"], L["camera_gantry"]
    tile = b["nominal_tile"]
    th = D["tile"]["height"]
    po = D["post"]["outer"]
    sc = Scene("assembly_bench_full")
    unresolved = []
    bases = {"left": r["left_base_center_from_front_left"], "right": r["right_base_center_from_front_left"]}
    post_x, gy = g["post_x_positions"], g["gantry_y"]
    cutout_cells = {}
    for name, (cx, cy) in bases.items():
        i_, j_ = int(round(cx / tile)), int(cy // tile)
        cutout_cells[(i_ - 1, j_)] = ("platform_tile_cutout_R", name)
        cutout_cells[(i_, j_)] = ("platform_tile_cutout_L", name)
    special = dict(cutout_cells)
    for side, px in zip(("L", "R"), post_x):
        special[(int(px // tile), int(gy // tile))] = (f"platform_tile_anchor_{side}", f"foot_{side}")
        special[(int(px // tile), int((gy - D["brace"]["front_anchor_dy"]) // tile))] = (f"platform_tile_brace_anchor_{side}", f"brace_yz_front_{side}")
    for i_ in range(b["tiles_x"]):
        for j_ in range(b["tiles_y"]):
            t = (tile / 2 + i_ * tile, tile / 2 + j_ * tile, 0)
            if (i_, j_) in special:
                part, which = special[(i_, j_)]
                sc.add(f"tile_{i_}_{j_}_{part.replace('platform_tile_', '')}", part, t=t, status="placeholder_pending_measurement" if "cutout" in part else "designed", serves=which)
            else:
                sc.add(f"tile_{i_}_{j_}", "platform_tile", t=t)
    k = D["tile"]["key"]
    for i_ in range(b["tiles_x"]):
        for j_ in range(b["tiles_y"]):
            cx, cy = tile / 2 + i_ * tile, tile / 2 + j_ * tile
            for off in (-k["offset"], k["offset"]):
                if i_ + 1 < b["tiles_x"] and not ((i_, j_) in cutout_cells and (i_ + 1, j_) in cutout_cells):
                    sc.add(f"pin_tile_x_{i_}_{j_}_{'p' if off > 0 else 'm'}", "pin_tile_28", t=(cx + tile / 2 + k["protrusion"] / 2, cy + off, 0))
                if j_ + 1 < b["tiles_y"]:
                    sc.add(f"pin_tile_y_{i_}_{j_}_{'p' if off > 0 else 'm'}", "pin_tile_28", t=(cx + off, cy + tile / 2 + k["protrusion"] / 2, 0))
    for name, (cx, cy) in bases.items():
        if "nexarm_baseplate_official" in PARTS:
            sc.add(f"baseplate_{name}", "nexarm_baseplate_official", t=(cx, cy, 0), status="reference")
        sc.add(f"base_link_envelope_{name}", "nexarm_base_link_envelope", t=(cx, cy, D["robot_reference"]["baseplate_nominal_mm"][2]), status="reference")
    dc = D["desk_edge_clamp"]
    for xc in dc["positions_x"]:
        sc.add(f"desk_clamp_{int(xc)}", "desk_edge_clamp", t=(xc, 0, 0), status="placeholder_pending_measurement")
        sc.add(f"clamp_wedge_{int(xc)}", "clamp_wedge", t=(xc, 0, 0), status="placeholder_pending_measurement")
        sc.add(f"pin_clamp_{int(xc)}", "pin_clamp_52", t=(xc - dc["width_x"] / 2 + 52, clamp["pin_y"], clamp["pin_z"]), rot=(0, -90, 0))   # head on -X
    unresolved += [
        "robot bases: official clamp baseplate (168 x 120 x 5, unscaled STEP) as a reference; printed keep-out 180 x 120 + 3 mm per side from the user's approximate 170-180 x 120; hole pattern, clamp hardware, protrusions and the second base are unmeasured",
        f"platform top ({th}) vs baseplate top ({D['robot_reference']['baseplate_nominal_mm'][2]}): the arm base is recessed {th - D['robot_reference']['baseplate_nominal_mm'][2]} mm; decision pending (tile height is a parameter)",
        "desk edge clamps: nominal desk thickness 25 mm, 10 mm wedge travel; clamp force, edge profile and slip are not validated; wedge retained by a snap pin through the bottom arm (heel notch)",
    ]
    p_len = tubes["post"]["length"]
    post_meta = PARTS["post_segment"][1]
    for px, side in zip(post_x, ("L", "R")):
        sc.add(f"foot_{side}", f"foot_{side}", t=(px, gy, th))
        a = foot["anchor_half"]
        for sx in (-1, 1):
            for sy in (-1, 1):
                sc.add(f"pin_anchor_{side}_{'p' if sx > 0 else 'm'}{'p' if sy > 0 else 'm'}", "pin_tile_28", t=(px + sx * a, gy + sy * a, th + D["foot"]["plate"][2] - PIN_HEAD_H - 28))
        z_bot1 = th + foot["top"] - foot["socket_depth"]
        z_c1 = z_bot1 + p_len / 2
        sc.add(f"post_{side}_1", "post_segment", t=(px, gy, z_c1), rot=(0, -90, 0))
        z_bot2 = z_bot1 + p_len
        z_c2 = z_bot2 + p_len / 2
        sc.add(f"post_{side}_2", "post_segment", t=(px, gy, z_c2), rot=(0, -90, 0))
        z_conn = z_bot2 + p_len
        sc.add(f"connector_{side}", "corner_connector", t=(px, gy, z_conn))
        fb = D["foot"]["boss"]
        cs = D["corner_connector"]["size"][1]
        for nm, part, zp, ywidth in ((f"pin_foot_{side}", "pin_foot_62", th + foot["pin_z"], fb), (f"pin_post_joint_{side}", "pin_tube_52", z_bot2 + 10, po), (f"pin_post_connector_{side}", "pin_conn_68", z_conn + 10, cs)):
            length = PARTS[part][1]["shaft"]
            sc.add(nm, part, t=(px, gy + ywidth / 2 - length, zp), rot=(-90, 0, 0))
    z_cb = z_conn + conn["cb_z"]
    cn = D["corner_connector"]
    half = cn["size"][0] / 2
    x_left_face, x_right_face = post_x[0] + half, post_x[1] - half
    seg_list = g["crossbar_segments_mm"]
    if abs(sum(seg_list) - (x_right_face - x_left_face)) > 1e-6:
        raise ValueError(f"crossbar segments {seg_list} must fill the span {x_right_face - x_left_face}")
    dpl = cn["double_plug_length"]
    sc.add("double_plug_L", "double_plug", t=(x_left_face - cn["pocket_depth"] + dpl / 2, gy, z_cb))
    x = x_left_face
    seg_centres = []
    for kk, ln in enumerate(seg_list):
        part = f"crossbar_segment_{int(ln)}"
        sc.add(f"crossbar_{kk}", part, t=(x + ln / 2, gy, z_cb))
        seg_centres.append((part, x + ln / 2, ln))
        x += ln
    cb_o = D["crossbar"]["outer"]
    for kk, (part, cxs, ln) in enumerate(seg_centres):
        sc.add(f"pin_crossbar_joint_{kk}", "pin_tube_42", t=(cxs - ln / 2 + 10, gy + cb_o / 2 - 42, z_cb), rot=(-90, 0, 0))
    for nm, xj in (("crossbar_right_connector", x_right_face + 10), ("crossbar_left_connector", x_left_face - 10)):
        sc.add(f"pin_{nm}", "pin_conn_68", t=(xj, gy + cn["size"][1] / 2 - 68, z_cb), rot=(-90, 0, 0))
    cam_x_nom = g["nominal_camera_position_from_front_left"][0]
    candidates = []
    for part, cxs, ln in seg_centres:
        for hx in PARTS[part][1]["hole_x_local"]:
            if -ln / 2 + 25 < hx < ln / 2 - 25:
                candidates.append((abs(cxs + hx - cam_x_nom), cxs + hx, part))
    _, cam_x, cam_part = min(candidates)
    mount, mrep = camera_mount_scene(pitch, cr, ab_default, origin=(cam_x, gy, z_cb), name="camera_mount_in_bench", include_crossbar=False)
    for inst in mount.instances:
        sc.instances.append(dict(inst, instance="cam_" + inst["instance"]))
        sc.solids["cam_" + inst["instance"]] = mount.solids[inst["instance"]]
    clip_candidates = sorted(c for c in candidates if c[1] > cam_x + 45)
    if clip_candidates:
        clip_x = clip_candidates[0][1]
        oy_clip = PARTS["cable_clip"][1]["outer_y"]
        sc.add("cable_clip", "cable_clip", t=(clip_x, gy, z_cb - cb_o / 2))
        sc.add("pin_cable_clip", "pin_long_60", t=(clip_x, gy + oy_clip / 2 - 60, z_cb), rot=(-90, 0, 0))
    brace_info = []
    post_holes_y = sorted({zc + hx for zc in (z_c1, z_c2) for hx in post_meta["hole_x_local"] if abs(hx) < p_len / 2})
    post_holes_z = sorted({zc + hx for zc in (z_c1, z_c2) for hx in post_meta["hole_x_local_zrow"]})
    cb_holes = sorted(c[1] for c in candidates)
    bt = D["brace"]["thickness"]
    for px, side, sign in ((post_x[0], "L", 1), (post_x[1], "R", -1)):
        zp = min(post_holes_y, key=lambda v: abs(v - (z_cb - 150)))
        xc = min(cb_holes, key=lambda v: abs(v - (px + sign * 150)))
        pitch_len = math.hypot(xc - px, z_cb - zp)
        bname = f"brace_xz_{side}"
        build_brace(bname, pitch_len)
        ang = math.degrees(math.atan2(z_cb - zp, xc - px))
        by = gy - po / 2 - bt
        sc.add(bname, bname, t=((px + xc) / 2, by + bt, (zp + z_cb) / 2), rot=(90, -ang, 0))
        sc.add(f"brace_spacer_{side}", "brace_spacer", t=(xc, gy - cb_o / 2, z_cb), rot=(90, 0, 0))
        for nm, xpin, zpin, stack in ((f"pin_brace_post_{side}", px, zp, po / 2), (f"pin_brace_crossbar_{side}", xc, z_cb, cb_o / 2)):
            sc.add(nm, "pin_brace_70", t=(xpin, gy + stack - 70, zpin), rot=(-90, 0, 0))
        brace_info.append({"plane": "XZ", "side": side, "post_hole_z": round(zp, 2), "crossbar_hole_x": round(xc, 2), "pitch_mm": round(pitch_len, 2), "angle_deg": round(ang, 2)})
    for px, side, sign in ((post_x[0], "L", -1), (post_x[1], "R", 1)):
        x_face = px + sign * po / 2
        x_brace0 = x_face if sign > 0 else x_face - bt
        zp_front = min(post_holes_z, key=lambda v: abs(v - (th + D["brace"]["post_hole_target_height_above_tile"])))
        zp_rear = min((v for v in post_holes_z if v < zp_front - 1), key=lambda v: abs(v - (zp_front - 100)))
        ti, tj = int(px // tile), int((gy - D["brace"]["front_anchor_dy"]) // tile)
        lug_y = tile / 2 + tj * tile + tiles["lug_local_y"]
        lug_z = tiles["lug_hole_z"]
        for tag, (ly, lz, zp) in (("front", (lug_y, lug_z, zp_front)), ("rear", (gy + foot["lug_y"], th + foot["lug_hole_z"], zp_rear))):
            dy, dz = gy - ly, zp - lz
            pitch_len = math.hypot(dy, dz)
            theta = math.degrees(math.atan2(dz, dy))
            bname = f"brace_yz_{tag}_{side}"
            build_brace(bname, pitch_len)
            sc.add(bname, bname, t=(x_brace0, (ly + gy) / 2, (lz + zp) / 2), rot=(90, -theta, 90))
            lw = D["brace"]["anchor_lug"]["width_x"]
            if sign < 0:   # left: heads on the -X (outer) side
                sc.add(f"pin_{bname}_post", "pin_brace_70", t=(x_brace0 + 70, gy, zp), rot=(0, -90, 0))          # shaft [x_brace0, x_brace0+70]: brace + post + 20
                sc.add(f"pin_{bname}_lug", "pin_tube_42", t=(x_brace0 - lw + 42, ly, lz), rot=(0, -90, 0))      # shaft [lug outer face, +42]: lug + brace + 12
            else:          # right: heads on the +X (outer) side
                sc.add(f"pin_{bname}_post", "pin_brace_70", t=(x_brace0 + bt - 70, gy, zp), rot=(0, 90, 0))
                sc.add(f"pin_{bname}_lug", "pin_tube_42", t=(x_brace0 + bt + lw - 42, ly, lz), rot=(0, 90, 0))
            brace_info.append({"plane": "YZ", "side": side, "which": tag, "post_hole_z": round(zp, 2), "lug_y": round(ly, 2), "lug_z": round(lz, 2), "pitch_mm": round(pitch_len, 2), "angle_deg_from_+Y": round(theta, 2)})
    unresolved += [
        "YZ braces: front brace to a lug on the row-2 anchor tile, rear brace (steep) to the foot lug; both on the outer post face through the posts' second hole row",
        "XZ braces only on the -Y side; lateral stiffness is geometric only, not analysed",
        "wrist cameras and the arms are not in this CAD (simulation/ by the main conversation)",
        "platform edge keys protrude 6 mm beyond x=900 / y=600; outermost female slots are open",
        "snap-tip pins: positive capture by two barbed tines (release = squeeze tines, push back); barb height/tine stiffness are design values to be coupon-tested, not validated",
    ]
    report = {
        "crossbar_axis_z": round(z_cb, 2), "achieved_camera_centre_mm": mrep["camera_centre_mm"], "camera_height_above_platform_top_mm": round(mrep["camera_centre_mm"][2] - th, 2),
        "nominal_camera_position_mm": g["nominal_camera_position_from_front_left"], "look_at_point_mm": g.get("look_at_point_mm"), "camera_mount_hole_x": round(cam_x, 2), "braces": brace_info,
        "post_axes_x": post_x, "gantry_y": gy, "connector_inner_faces_x": [x_left_face, x_right_face], "crossbar_segments": seg_list,
        "post_stack_z": {"foot_top": th + foot["top"], "post1_bottom": z_bot1, "post2_bottom": z_bot2, "connector_bottom": z_conn},
        "robot_bases_mm": bases, "base_keepout_design_xy_mm": D["tile"]["cutout"]["design_keepout_xy"], "desk_clamp_x": dc["positions_x"],
    }
    skip = {frozenset(("cam_" + p_, "cam_camera_envelope_nominal")) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")}
    skip |= {frozenset(("cam_soft_pad_top", "cam_retention_bar")), frozenset(("cam_soft_pad_floor", "cam_cradle")), frozenset(("cam_soft_pad_rear", "cam_cradle"))}
    for name in bases:
        skip.add(frozenset((f"baseplate_{name}", f"base_link_envelope_{name}")))
    report["skip_pairs"] = sorted(sorted(p_) for p_ in skip)
    report["skip_pairs_reason"] = "intended face contacts checked separately by distance/penetration (pads) or references stacked on purpose (baseplate / base-link envelope)"
    report["pairwise"] = sc.pairwise_interference(skip_pairs=skip)
    report["camera_mount_checks"] = mrep
    report["view_check"] = view_check(mrep["camera_centre_mm"], pitch)
    report["unresolved_interfaces"] = unresolved
    return sc, report, skip


# ============================================================================= staged assembly, sweeps, retention, BOM
def assembly_steps(sc: Scene) -> list[dict]:
    names = [i["instance"] for i in sc.instances]

    def pick(*prefixes):
        return [n for n in names if any(n.startswith(p) for p in prefixes)]

    seq = [
        {"step": 0, "title": "pre-existing references (not assembled by this design)", "instances": pick("baseplate_", "base_link_envelope_"), "note": "the official clamp baseplates are fixed to the desk edge by the user with the original clamps BEFORE the platform is laid; base-link envelopes stand in for the arms"},
        {"step": 1, "title": "platform tiles", "instances": pick("tile_"), "note": "row by row from the desk front edge around the already-clamped baseplates; cut-out, anchor and brace-anchor tiles at their mapped cells"},
        {"step": 2, "title": "tile lock pins", "instances": pick("pin_tile_"), "note": "pin_tile_28 from above across every seam (incl. the four under each foot plate: must precede the feet)"},
        {"step": 3, "title": "desk edge clamps", "instances": pick("desk_clamp_", "clamp_wedge_", "pin_clamp_"), "note": "clamp over tile front + desk edge, drive the wedge, snap the retention pin through the bottom arm"},
        {"step": 4, "title": "feet + anchor pins", "instances": pick("foot_", "pin_anchor_"), "note": "foot plate on its anchor tile, 4 x pin_tile_28 from above into the blind holes"},
        {"step": 5, "title": "posts", "instances": pick("post_", "pin_foot_", "pin_post_joint_"), "note": "post 1 into the foot socket, post 2 onto post 1; snap pins from +Y"},
        {"step": 6, "title": "corner connectors", "instances": pick("connector_", "pin_post_connector_"), "note": "pocket over the post plug; snap pin from +Y"},
        {"step": 7, "title": "crossbar", "instances": ["double_plug_L"] + pick("crossbar_", "pin_crossbar_"), "note": "double plug into the left connector, segments toward the right connector; snap pins from +Y"},
        {"step": 8, "title": "XZ braces", "instances": pick("brace_xz_", "brace_spacer_", "pin_brace_post_", "pin_brace_crossbar_"), "note": "flat bars on the -Y faces with the 5 mm spacer; snap pins from +Y"},
        {"step": 9, "title": "YZ braces", "instances": pick("brace_yz_", "pin_brace_yz_"), "note": "front and rear braces on the outer post faces; snap pins from outside (-X left, +X right)"},
        {"step": 10, "title": "camera block", "instances": pick("cam_angle_block", "cam_pin_block_crossbar"), "note": "full-wrap saddle at the mapped crossbar hole; snap pin from +Y"},
        {"step": 11, "title": "cradle + lock pin", "instances": ["cam_cradle", "cam_pin_dovetail_lock"], "note": "slide the cradle onto the dovetail (+X); lock pin from the EMPTY cavity"},
        {"step": 12, "title": "pads + camera + bar", "instances": ["cam_soft_pad_floor", "cam_soft_pad_rear", "cam_camera_envelope_nominal", "cam_soft_pad_top", "cam_retention_bar", "cam_pin_ear_left", "cam_pin_ear_right", "cam_usb_plug_envelope"], "note": "floor/rear pads, camera, top pad in the bar pocket, slide the bar in (+X) compressing the pads 0.5 mm, snap the ear pins from above"},
        {"step": 13, "title": "cable clip", "instances": pick("cable_clip", "pin_cable_clip"), "note": "strain relief on the next crossbar hole; snap pin from +Y"},
    ]
    covered = {n for st in seq for n in st["instances"]}
    seq.append({"step": 14, "title": "unassigned (must be empty)", "instances": sorted(set(names) - covered), "note": ""})
    return seq


def staged_pin_sweeps(sc: Scene, seq: list[dict]) -> dict:
    stage_of = {n: st["step"] for st in seq for n in st["instances"]}
    results = {}
    for inst in sc.instances:
        base = inst["instance"][4:] if inst["instance"].startswith("cam_") else inst["instance"]
        if not base.startswith("pin_") or "shaft" not in PARTS[inst["part"]][1]:
            continue
        nm = inst["instance"]
        st = stage_of.get(nm, 99)
        present = {n for n, s_ in stage_of.items() if s_ <= st and n != nm}
        res = sc.sweep_check(f"{nm} stage {st}", approach_corridor(inst), exclude={nm}, only=present)
        res["stage"] = st
        res["axis_tip_to_head"] = [round(v, 4) for v in pin_geometry(inst)["dir_tip_to_head"]]
        results[nm] = res
    return results


def negative_controls(sc: Scene, seq: list[dict]) -> dict:
    out = {}
    a, b = box(10, 10, 10), box(10, 10, 10).translate((5, 0, 0))
    v = intersect_volume(a, b, "selftest_overlap")
    out["overlap_detected"] = {"volume_mm3": round(v, 3), "pass": 450 < v < 550}

    class Broken:
        def val(self):
            raise RuntimeError("injected invalid shape")

    n_err = len(CHECK_ERRORS)
    v2 = intersect_volume(Broken(), a, "selftest_broken")  # type: ignore[arg-type]
    ok2 = math.isnan(v2) and len(CHECK_ERRORS) == n_err + 1
    out["broken_shape_reported_as_error"] = {"nan": math.isnan(v2), "error_recorded": len(CHECK_ERRORS) == n_err + 1, "pass": ok2}
    if ok2:
        CHECK_ERRORS.pop()   # expected injected error
    stage_of = {n: st["step"] for st in seq for n in st["instances"]}
    by_name = {i["instance"]: i for i in sc.instances}
    probe = "pin_post_joint_L"
    inst = by_name[probe]
    g = pin_geometry(inst)
    d = g["dir_tip_to_head"]
    blocker = box(20, 20, 20, cz=True).translate(tuple(g["head_outer_face"][i] + d[i] * 20 for i in range(3)))
    tmp = Scene("negative")
    tmp.solids = dict(sc.solids, INJECTED_BLOCKER=blocker)
    present = {n for n, s_ in stage_of.items() if s_ <= stage_of[probe] and n != probe} | {"INJECTED_BLOCKER"}
    res = tmp.sweep_check("injected blocker", approach_corridor(inst), {probe}, only=present)
    out["blocker_blocks_sweep"] = {"blocked": res["blocked"], "pass": any(h["blocked_by"] == "INJECTED_BLOCKER" for h in res["blocked"])}
    short = dict(inst, translation_mm=[inst["translation_mm"][i] + d[i] * 10 for i in range(3)])
    r = retention_engagement(sc, short, [n for n in sc.solids if n != probe])
    out["retention_detects_insufficient_engagement"] = {"engagement": r.get("engagement_beyond_exit_face"), "pass": r.get("pass") is False}
    out["all_pass"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict) and "pass" in v)
    return out


def manifest_rebuild_check(manifest_path: Path, skip: set) -> dict:
    """Re-import the exported part STEPs, place them with the numbers READ BACK from the manifest file, re-run pairwise (FR3-03)."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache: dict[str, cq.Workplane] = {}
    solids = {}
    for inst in man["instances"]:
        part = inst["part"]
        if part not in cache:
            cache[part] = importers.importStep(str(ROOT / inst["step"]))
        solids[inst["instance"]] = place(cache[part], tuple(inst["rotation_deg_xyz"]), tuple(inst["translation_mm"]))
    tmp = Scene("rebuild")
    tmp.solids = solids
    rep = tmp.pairwise_interference(skip_pairs=skip)
    rep["instances_rebuilt"] = len(solids)
    rep["source"] = str(manifest_path.relative_to(ROOT)).replace("\\", "/")
    return rep


def write_bom(sc: Scene) -> None:
    from collections import Counter, defaultdict

    counts = Counter(i["part"] for i in sc.instances)
    by_part = defaultdict(list)
    for i in sc.instances:
        by_part[i["part"]].append(i["instance"])
    bom = []
    for part, n in sorted(counts.items()):
        meta = PARTS[part][1]
        bom.append({"part": part, "qty": n, "printed": meta.get("printed", True), "material": meta.get("material", "PETG candidate" if meta.get("printed", True) else "reference"),
                    "group": meta.get("group"), "stl": f"cad/out/stl/{part}.stl", "print_orientation": D["print"]["orientation_rule_by_group"].get(meta.get("group", ""), "see orientation_rule"),
                    "status_note": meta.get("note", ""), "instances": by_part[part]})
    (OUT / "bom.json").write_text(json.dumps({"status": "geometry-only BOM from assembly_manifest.json; no print or strength validation", "parts": bom, "total_instances": len(sc.instances), "printed_instances": sum(1 for i in sc.instances if i["printed"])}, indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================================= export + checks
def export_parts():
    manifest = {}
    for name, (wp, meta) in PARTS.items():
        rec = {k: v for k, v in meta.items() if k != "datums"}
        try:
            stl = OUT / "stl" / f"{name}.stl"
            step = OUT / "step" / f"{name}.step"
            exporters.export(wp, str(stl), tolerance=0.01, angularTolerance=0.1)
            exporters.export(wp, str(step))
            bb = wp.val().BoundingBox()
            rec.update({"stl": f"cad/out/stl/{name}.stl", "step": f"cad/out/step/{name}.step",
                        "bbox_mm": [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)], "bbox_min": [round(bb.xmin, 2), round(bb.ymin, 2), round(bb.zmin, 2)],
                        "cad_volume_mm3": round(volume(wp), 1), "exported": True})
        except Exception:  # noqa: BLE001
            rec.update({"exported": False, "error": traceback.format_exc()})
        manifest[name] = rec
    return manifest


def mesh_checks(manifest):
    import trimesh

    limit = D["print"]["part_limit_mm"]
    report = {}
    for name, rec in manifest.items():
        if not rec.get("exported"):
            report[name] = {"ok": False, "reason": "not exported"}
            continue
        m = trimesh.load(ROOT / rec["stl"], force="mesh")
        ext = [round(float(e), 2) for e in m.extents]
        vol = float(m.volume)
        within = all(e <= l for e, l in zip(sorted(ext), sorted(limit)))
        cad_vol = rec.get("cad_volume_mm3")
        vol_ok = cad_vol is not None and math.isfinite(cad_vol) and math.isfinite(vol) and abs(vol - cad_vol) <= 0.01 * max(cad_vol, 1)
        bodies = int(len(m.split(only_watertight=False)))
        printed = rec.get("printed", True)
        report[name] = {
            "watertight": bool(m.is_watertight), "winding_consistent": bool(m.is_winding_consistent), "volume_positive": math.isfinite(vol) and vol > 0, "volume_mm3": round(vol, 1) if math.isfinite(vol) else None,
            "volume_matches_cad_within_1pct": vol_ok, "extents_mm": ext, "within_part_limit": within or not printed, "faces": int(len(m.faces)), "bodies": bodies, "printed": printed,
            "ok": bool(m.is_watertight and m.is_winding_consistent and math.isfinite(vol) and vol > 0 and (within or not printed) and bodies == 1 and vol_ok),
        }
    return report


def bench_layout_svg(rep):
    b, r, g = L["bench"], L["robot_layout"], L["camera_gantry"]
    W, Dp, tile = b["width"], b["depth"], b["nominal_tile"]
    ws = L["shared_workspace_mm"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W+120}" height="{Dp+160}" viewBox="-60 -100 {W+120} {Dp+160}" font-family="sans-serif" font-size="14">']
    out.append('<text x="0" y="-75" font-size="18">Bench top view, origin = desk front edge / platform front-left corner (mm). GEOMETRY ONLY - no load rating, interfaces pending measurement.</text>')
    out.append(f'<text x="0" y="-52">platform {W} x {Dp} x {b["nominal_height"]}; follower bases clamp the FRONT edge at {r["left_base_center_from_front_left"]} / {r["right_base_center_from_front_left"]}; posts x={g["post_x_positions"]} at y={g["gantry_y"]}; camera centre {rep["achieved_camera_centre_mm"]}, pitch {D["angle_block"]["default_pitch_deg"]} deg</text>')

    def Y(y):
        return Dp - y

    for i in range(b["tiles_x"]):
        for j in range(b["tiles_y"]):
            out.append(f'<rect x="{i*tile}" y="{Y((j+1)*tile)}" width="{tile}" height="{tile}" fill="#f3f0e6" stroke="#888"/>')
    out.append(f'<rect x="{ws["x"][0]}" y="{Y(ws["y"][1])}" width="{ws["x"][1]-ws["x"][0]}" height="{ws["y"][1]-ws["y"][0]}" fill="#dff0d8" stroke="#3a7d3a" stroke-dasharray="8,4"/>')
    out.append(f'<text x="{ws["x"][0]+8}" y="{Y(ws["y"][1])+20}" font-size="12">provisional shared workspace</text>')
    fx, fy = D["tile"]["cutout"]["design_keepout_xy"]
    for name, (cx, cy) in (("left", r["left_base_center_from_front_left"]), ("right", r["right_base_center_from_front_left"])):
        out.append(f'<rect x="{cx-fx/2}" y="{Y(cy+fy/2)}" width="{fx}" height="{fy}" fill="#444" stroke="#000"/>')
        out.append(f'<circle cx="{cx}" cy="{Y(cy)}" r="56" fill="#9aa" stroke="#333" stroke-dasharray="4,3"/>')
        out.append(f'<text x="{cx-80}" y="{Y(cy+fy/2)-8}" font-size="12">{name} follower base: keep-out {fx}x{fy} (approx. user size; holes pending)</text>')
    gy = g["gantry_y"]
    out.append(f'<line x1="{g["post_x_positions"][0]}" y1="{Y(gy)}" x2="{g["post_x_positions"][1]}" y2="{Y(gy)}" stroke="#444" stroke-width="6"/>')
    for px in g["post_x_positions"]:
        out.append(f'<rect x="{px-60}" y="{Y(gy+75)}" width="120" height="150" fill="none" stroke="#444" stroke-dasharray="4,3"/>')
        out.append(f'<rect x="{px-20}" y="{Y(gy+20)}" width="40" height="40" fill="#444"/>')
    cx = rep["achieved_camera_centre_mm"][0]
    out.append(f'<rect x="{cx-62}" y="{Y(gy+15)}" width="124" height="30" fill="#e8a33d" stroke="#000"/>')
    vc = rep.get("view_check", {})
    if vc.get("optical_axis_hits_platform_at"):
        ax, ay, _ = vc["optical_axis_hits_platform_at"]
        out.append(f'<line x1="{cx}" y1="{Y(gy)}" x2="{ax}" y2="{Y(ay)}" stroke="#e8a33d" stroke-width="2" stroke-dasharray="6,4"/>')
        out.append(f'<circle cx="{ax}" cy="{Y(ay)}" r="5" fill="#e8a33d"/>')
    for xc in D["desk_edge_clamp"]["positions_x"]:
        out.append(f'<rect x="{xc-20}" y="{Y(60)}" width="40" height="60" fill="none" stroke="#2a6ebb" stroke-width="2"/>')
        out.append(f'<text x="{xc-30}" y="{Y(60)-6}" font-size="11">desk clamp (nominal)</text>')
    out.append(f'<text x="0" y="{Dp+30}">operator side / desk front edge (y = 0)</text>')
    out.append("</svg>")
    (OUT / "drawings" / "bench_layout_top.svg").write_text("\n".join(out), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    for sub in ("stl", "step", "drawings"):
        d = OUT / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    errors: dict[str, str] = {}
    pitch = D["angle_block"]["default_pitch_deg"]

    def step(name, fn):
        try:
            r = fn()
            print(f"built {name}")
            return r
        except Exception:  # noqa: BLE001
            errors[name] = traceback.format_exc()
            print(f"FAILED {name}\n{errors[name]}")
            return None

    step("coupons", build_coupons)
    cr = step("cradle", build_cradle)
    blocks = {p: step(f"angle_block_{p}", lambda p=p: build_angle_block(p)) for p in D["angle_block"]["pitch_deg_options"]}
    tubes = {}
    for ln in sorted(set(L["camera_gantry"]["crossbar_segments_mm"])):
        tubes[f"crossbar_{int(ln)}"] = step(f"crossbar_{int(ln)}", lambda ln=ln: build_tube(f"crossbar_segment_{int(ln)}", D["crossbar"], "gantry", "crossbar", ln=ln))
    tubes["post"] = step("post", lambda: build_tube("post_segment", D["post"], "gantry", "post"))
    conn = step("connector", build_connector)
    foot = step("foot", build_foot)
    step("spacer", build_spacer)
    step("pins", build_pins)
    tiles = step("tiles", lambda: build_tiles(foot)) if foot else None
    clamp = step("desk_clamp", build_desk_clamp)
    step("cable_clip", build_cable_clip)
    robot_info = step("robot_references", build_robot_references)

    interference: dict = {"tolerance_mm3": 0.01, "camera_mount_variants": {}, "bench": None, "robot_reference_import": robot_info}
    bench_rep, manifest_assembly, skip, sc = None, None, set(), None
    if cr and all(blocks.values()):
        hole_x = PARTS["crossbar_segment_260"][1]["hole_x_local"][2]
        for p, ab in blocks.items():
            try:
                msc, rep = camera_mount_scene(p, cr, ab, origin=(0, 0, 0), crossbar_hole_x=hole_x)
                views = {"iso": (1, -1, 0.6), "side": (1, 0, 0), "front": (0, -1, 0)} if p == pitch else None
                msc.export(OUT / "step" / f"{msc.name}.step", views)
                rep["view_check_at_nominal_height"] = view_check(tuple(L["camera_gantry"]["nominal_camera_position_from_front_left"]), p)
                interference["camera_mount_variants"][f"{int(p)}deg"] = rep
                print(f"camera mount {p} deg: scene_pass={rep['scene_pass']} (pairwise={rep['pairwise']['pass']} sweeps={rep['all_sweeps_pass']} retention={rep['retention_pass']} contacts={rep['pad_contact']['contact_pass']}/{rep['pad_contact']['clearance_pass']}) ws_visible={rep['view_check_at_nominal_height']['all_workspace_corners_visible']}")
            except Exception:  # noqa: BLE001
                errors[f"camera_mount_{p}"] = traceback.format_exc()
                print(errors[f"camera_mount_{p}"])
        try:
            if conn and foot and tiles and clamp:
                sc, bench_rep, skip = bench_scene(cr, blocks[pitch], pitch, tubes, conn, foot, tiles, clamp)
                seq = assembly_steps(sc)
                bench_rep["assembly_sequence_unassigned"] = seq[-1]["instances"]
                bench_rep["staged_pin_sweeps"] = staged_pin_sweeps(sc, seq)
                bench_rep["staged_sweeps_pass"] = all(v["pass"] for v in bench_rep["staged_pin_sweeps"].values())
                pin_names = [i["instance"] for i in sc.instances if (i["instance"][4:] if i["instance"].startswith("cam_") else i["instance"]).startswith("pin_") and "shaft" in PARTS[i["part"]][1]]
                by_name = {i["instance"]: i for i in sc.instances}
                bench_rep["retention"] = [retention_engagement(sc, by_name[nm], [n for n in sc.solids if n != nm]) for nm in pin_names]
                bench_rep["retention_pass"] = all(r.get("pass") for r in bench_rep["retention"])
                bench_rep["negative_controls"] = negative_controls(sc, seq)
                sc.export(OUT / "step" / "assembly_bench_full.step", {"iso": (1, -1, 0.7), "front": (0, -1, 0.05), "side": (1, 0, 0.05)})
                interference["bench"] = bench_rep
                manifest_assembly = {
                    "units": "mm",
                    "frame": "bench: origin = front-left-bottom corner of the platform at the desk front edge; X right, Y into the desk, Z up; camera looks toward -Y/down",
                    "pose_convention": "solid = rotate(part, global X, rx) -> rotate(global Y, ry) -> rotate(global Z, rz), rotations about the part origin in degrees (right-hand rule), then translate by translation_mm",
                    "precision": "translation_mm and rotation_deg_xyz are stored at full double precision (no rounding); the published file is re-imported and re-checked, see interference_report.json bench.manifest_rebuild",
                    "part_local_frames": "see cad/out/parts_manifest.json bbox_min; most parts: bottom face on z=0, centred in X/Y; tubes: axis-centred along X; pins: tip at z=0, shaft along +Z, head at z=shaft",
                    "status": "GEOMETRY ONLY; interference, sweep and retention checks are geometric consistency only; nothing is print-fit, strength, snap-force or hardware validated",
                    "layout_revision": L["robot_layout"]["layout_revision"],
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "instances": sc.instances,
                    "instance_count": len(sc.instances),
                    "achieved_dimensions": {k: bench_rep[k] for k in ("crossbar_axis_z", "achieved_camera_centre_mm", "camera_height_above_platform_top_mm", "nominal_camera_position_mm", "look_at_point_mm", "camera_mount_hole_x", "post_axes_x", "gantry_y", "crossbar_segments", "braces", "post_stack_z", "robot_bases_mm", "base_keepout_design_xy_mm", "desk_clamp_x")},
                    "view_check": bench_rep["view_check"],
                    "unresolved_interfaces": bench_rep["unresolved_interfaces"],
                    "reference_only_instances": [i["instance"] for i in sc.instances if not i["printed"]],
                }
                (OUT / "assembly_manifest.json").write_text(json.dumps(manifest_assembly, indent=2, ensure_ascii=False), encoding="utf-8")
                (OUT / "assembly_sequence.json").write_text(json.dumps({"status": "nominal assembly path over instance names; fit not validated", "steps": seq}, indent=2, ensure_ascii=False), encoding="utf-8")
                write_bom(sc)
                bench_layout_svg(bench_rep)
                print(f"bench: pairwise pass={bench_rep['pairwise']['pass']} ({bench_rep['pairwise']['pairs_checked']} pairs, {len(sc.instances)} instances) staged_sweeps={bench_rep['staged_sweeps_pass']} retention={bench_rep['retention_pass']} negative_controls={bench_rep['negative_controls']['all_pass']} ws_visible={bench_rep['view_check']['all_workspace_corners_visible']}")
        except Exception:  # noqa: BLE001
            errors["bench"] = traceback.format_exc()
            print(errors["bench"])

    manifest = export_parts()
    mesh = mesh_checks(manifest)
    rebuild = None
    if bench_rep is not None and not errors.get("bench"):
        try:
            rebuild = manifest_rebuild_check(OUT / "assembly_manifest.json", skip)
            interference["bench"]["manifest_rebuild"] = rebuild
            print(f"manifest rebuild: pass={rebuild['pass']} ({rebuild['pairs_checked']} pairs, {rebuild['instances_rebuilt']} instances)")
        except Exception:  # noqa: BLE001
            errors["manifest_rebuild"] = traceback.format_exc()
            print(errors["manifest_rebuild"])
    variants = list(interference["camera_mount_variants"].values())
    expected_variants = {f"{int(p)}deg" for p in D["angle_block"]["pitch_deg_options"]}
    variants_complete = expected_variants <= set(interference["camera_mount_variants"])
    variants_pass = variants_complete and all(v["scene_pass"] for v in variants)
    bench_pass = bool(bench_rep) and bench_rep["pairwise"]["pass"] and bench_rep["staged_sweeps_pass"] and bench_rep["retention_pass"] and bench_rep["negative_controls"]["all_pass"] and bench_rep["camera_mount_checks"]["scene_pass"] and not bench_rep["assembly_sequence_unassigned"]
    rebuild_pass = bool(rebuild) and rebuild["pass"]
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cadquery": cq.__version__,
        "seconds": round(time.perf_counter() - t0, 1),
        "status": "GEOMETRY ONLY - not print-fit validated, not load tested; interfaces marked pending_measurement are placeholders",
        "parts": len(manifest),
        "mesh_ok": sum(1 for v in mesh.values() if v.get("ok")),
        "mesh_failed": [k for k, v in mesh.items() if not v.get("ok")],
        "camera_mount_variants_complete_and_pass": variants_pass,
        "bench_pass": bench_pass,
        "manifest_rebuild_pass": rebuild_pass,
        "check_errors": CHECK_ERRORS,
        "bench_instances": manifest_assembly["instance_count"] if manifest_assembly else 0,
        "workspace_visible_at_default_pitch": bench_rep["view_check"]["all_workspace_corners_visible"] if bench_rep else None,
        "build_errors": errors,
        "pending_measurement": [
            "ZED Mini real envelope, optical window bottom edge (front lip height), USB connector position/orientation/plug envelope, actual FOV mode",
            "robot baseplate hole pattern, clamp hardware, protrusions, second base; measured reach -> shared workspace",
            "desk thickness / edge profile for the clamps; platform height vs baseplate recess decision",
            "filament / nozzle; all clearances and the snap-tip stiffness depend on coupon results",
        ],
    }
    interference["summary"] = {k: summary[k] for k in ("camera_mount_variants_complete_and_pass", "bench_pass", "manifest_rebuild_pass", "check_errors", "mesh_failed")}
    (OUT / "parts_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "mesh_report.json").write_text(json.dumps({"summary": summary, "parts": mesh}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "interference_report.json").write_text(json.dumps(interference, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "pending_measurement"}, indent=2, ensure_ascii=False, default=str))
    ok = not errors and not summary["mesh_failed"] and variants_pass and bench_pass and rebuild_pass and not CHECK_ERRORS
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
