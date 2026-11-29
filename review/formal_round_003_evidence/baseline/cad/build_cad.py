"""Parametric CAD generator v3 (CadQuery) for the NexArm / ZED Mini bench. Round 3 (FR1-05/06/07, full assembly, front-edge layout).

Reads  cad/design_parameters.json (layout-level) and cad/detail_parameters.json (part-level).
Writes cad/out/stl/*.stl, cad/out/step/*.step, cad/out/drawings/*.svg,
       cad/out/parts_manifest.json      per-part bbox / volume / status
       cad/out/mesh_report.json         trimesh checks per STL
       cad/out/assembly_manifest.json   every instance: part, translation, rotation, color (for simulation import)
       cad/out/interference_report.json pairwise boolean checks, insertion-path sweeps, USB plug path, view footprint, per pitch variant

Conventions
  * Units mm. Part local frames: bottom face on z=0, centred in X/Y unless stated in parts_manifest.
  * Bench frame: origin = front-left-bottom corner of the platform (= desk front edge); X to the right,
    Y away from the operator (into the desk), Z up. Camera looks toward -Y / down.
  * Instance pose = rotate about the GLOBAL X axis by rx, then GLOBAL Y by ry, then GLOBAL Z by rz
    (all through the part origin, degrees, right-hand rule), then translate by t. See place().
  * pitch = depression angle of the camera optical axis below horizontal.

Status of every output: GEOMETRY ONLY. Interfaces marked pending_measurement are placeholders. No part
is print-fit validated, load tested or hardware-fit. A zero-interference assembly proves geometric
consistency of the nominal design, not strength, printability or fit.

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
PEG_D = D["pin"]["peg_diameter"]
PEG_L = D["pin"]["peg_length"]

PARTS: dict[str, tuple[cq.Workplane, dict]] = {}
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
    """Box centred in X/Y, bottom at z=0 unless cz (centred in Z too)."""
    return cq.Workplane("XY").box(x, y, z, centered=(True, True, cz))


def cyl_z(d, h, x=0.0, y=0.0, z0=0.0):
    return cq.Workplane("XY").circle(d / 2).extrude(h).translate((x, y, z0))


def cyl_y(d, length, x=0.0, z=0.0, y0=None):
    """Cylinder along +Y from y0 (default centred on y=0)."""
    y0 = -length / 2 if y0 is None else y0
    return cq.Workplane("XZ").circle(d / 2).extrude(-length).translate((x, y0, z))


def cyl_x(d, length, y=0.0, z=0.0, x0=None):
    """Cylinder along +X from x0 (default centred on x=0)."""
    x0 = -length / 2 if x0 is None else x0
    return cq.Workplane("YZ").circle(d / 2).extrude(length).translate((x0, y, z))


def trapezoid_prism(root_w, tip_w, h, length, clearance=0.0):
    """Dovetail section in the YZ plane extruded along X (centred). Root face at z=0, tip at z=-h."""
    rw, tw, hh = root_w + 2 * clearance, tip_w + 2 * clearance, h + clearance
    pts = [(-rw / 2, 0), (rw / 2, 0), (tw / 2, -hh), (-tw / 2, -hh)]
    return cq.Workplane("YZ").polyline(pts).close().extrude(length / 2, both=True)


def notches(wp, n, x_len, y_pos, z_top, size):
    for i in range(n):
        x = -x_len / 2 + size * 2 + i * size * 2.5
        wp = wp.cut(box(size, size * 2, size * 2, cz=True).translate((x, y_pos, z_top)))
    return wp


def pin_solid(d, length, head_d, head_h, peg=False, peg_from_tip=3.0):
    """Pin along +Z: shaft z in [0,length], head on top; optional peg cross-hole ALONG LOCAL X near the tip (z=0 end)."""
    p = cyl_z(d, length).union(cyl_z(head_d, head_h, z0=length))
    if peg:
        p = p.cut(cyl_x(PEG_D + 2 * C, d + 4, z=peg_from_tip))
    return p


def place(wp: cq.Workplane, rot_xyz=(0, 0, 0), t=(0, 0, 0)) -> cq.Workplane:
    """Manifest pose convention: rotate about global X, then Y, then Z (through the origin), then translate."""
    rx, ry, rz = rot_xyz
    if rx:
        wp = wp.rotate((0, 0, 0), (1, 0, 0), rx)
    if ry:
        wp = wp.rotate((0, 0, 0), (0, 1, 0), ry)
    if rz:
        wp = wp.rotate((0, 0, 0), (0, 0, 1), rz)
    return wp.translate(tuple(t))


def rot_vec(v, rot_xyz):
    """Rotate a vector with the same convention as place()."""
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
    try:
        return float(wp.val().Volume())
    except Exception:  # noqa: BLE001
        return 0.0


def intersect_volume(a: cq.Workplane, b: cq.Workplane) -> float:
    try:
        ba, bb = a.val().BoundingBox(), b.val().BoundingBox()
        if ba.xmax < bb.xmin or bb.xmax < ba.xmin or ba.ymax < bb.ymin or bb.ymax < ba.ymin or ba.zmax < bb.zmin or bb.zmax < ba.zmin:
            return 0.0
        return volume(a.intersect(b))
    except Exception:  # noqa: BLE001
        return 0.0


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
    add("coupon_pin", pin_solid(pin["diameter"], pin["length"], pin["head_diameter"], pin["head_height"]), group="coupon", color="coupon", clearance=0.0)
    for c in cp["pin_hole_clearances"]:
        pl = notches(box(20, 20, 6).cut(cyl_z(pin["diameter"] + 2 * c, 10, z0=-1)), round(c * 10), 20, 10, 6, nz)
        add(f"coupon_pin_hole_c{c:.1f}", pl, group="coupon", color="coupon", clearance=c)
    inner = D["crossbar"]["outer"] - 2 * D["crossbar"]["wall"]
    add("coupon_square_socket", box(inner + 10, inner + 10, 22).cut(box(inner, inner, 22).translate((0, 0, 2))), group="coupon", color="coupon", clearance=0.0)
    for c in cp["square_key_clearances"]:
        k = inner - 2 * c
        plug = notches(box(k, k, 20).union(box(inner + 10, inner + 10, 3).translate((0, 0, 20))), round(c * 10), inner + 10, (inner + 10) / 2, 23, nz)
        add(f"coupon_square_plug_c{c:.1f}", plug, group="coupon", color="coupon", clearance=c)
    add("coupon_peg_hole", notches(box(16, 16, 6).cut(cyl_z(PEG_D + 2 * C, 10, z0=-1)), 3, 16, 8, 6, nz), group="coupon", color="coupon", clearance=C, note="retaining peg fit coupon at default clearance")


# ============================================================================= ZED cradle set (FR1-05 / FR1-07)
def build_cradle() -> dict:
    """All datums are computed once here and returned so the assembly uses identical numbers (FR1-05/07 root cause)."""
    z = D["zed_cradle"]
    Lc, Dc, Hc = z["camera_envelope_LxDxH"]
    w, f, rw, pad = z["wall"], z["floor"], z["rear_wall"], z["contact_pad_thickness"]
    bar, ear, usb, dv = z["retention_bar"], z["bar_ear"], z["usb_keepout"], D["dovetail"]
    lip_h, lip_t = z["front_lip_height"], z["front_lip_thickness"]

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
    bar_z0 = z_cam_top + pad
    body_H = bar_z0 + bar["thickness"] + 2 * C + w
    ear_y_c = y_cam_back - bar["width"] / 2 - 1.0   # bar fully over the camera top, 1 mm in front of the camera back face
    ear_h = bar_z0 + C
    ear_x = body_L / 2 + ear["width_x"] / 2

    body = box(body_L, body_D, body_H)
    body = body.cut(box(cav_L, y_rear_in - y_lip_in, body_H).translate((0, (y_lip_in + y_rear_in) / 2, z_cam_bot)))
    body = body.cut(box(cav_L, lip_t + 2, body_H).translate((0, y_lip_out + lip_t / 2 - 1, z_cam_bot + lip_h)))
    body = body.cut(box(cav_L, y_rear_in - y_cam_front, pad + 0.01).translate((0, (y_cam_front + y_rear_in) / 2, f)))
    body = body.cut(box(body_L + 2, bar["width"] + 2 * C, bar["thickness"] + 2 * C).translate((0, ear_y_c, bar_z0)))
    for sx in (-1, 1):
        body = body.union(box(ear["width_x"], ear["depth_y"], ear_h).translate((sx * ear_x, ear_y_c, 0)))
        body = body.cut(cyl_z(PIN_D + 2 * C, ear_h + 1, x=sx * ear_x, y=ear_y_c, z0=-0.5))
    kx = 1 if usb["side"] == "+X" else -1
    usb_y_c = y_cam_front + usb["y_offset_from_camera_front"] + usb["width_y"] / 2
    body = body.cut(box(w + 2, usb["width_y"], body_H).translate((kx * (body_L / 2 - w / 2), usb_y_c, z_cam_bot - 0.01)))
    body = body.union(trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], dv["rail_length"]))
    body = body.cut(cyl_z(PIN_D + 2 * C, dv["height"] + f + 1, z0=-dv["height"] - 0.5))
    body = body.cut(cyl_z(PIN_HEAD_D + 2 * C, PIN_HEAD_H + 0.5, z0=f - PIN_HEAD_H))
    dat = dict(body_L=body_L, body_D=body_D, body_H=body_H, cav_L=cav_L, y_rear_out=y_rear_out, y_rear_in=y_rear_in, y_cam_back=y_cam_back,
               y_cam_front=y_cam_front, y_lip_in=y_lip_in, y_lip_out=y_lip_out, z_cam_bot=z_cam_bot, z_cam_top=z_cam_top, bar_z0=bar_z0,
               ear_y_c=ear_y_c, ear_h=ear_h, ear_x=ear_x, usb_y_c=usb_y_c, usb_side=kx, lip_h=lip_h, bar_len=body_L + 2 * ear["width_x"])
    add("zed_cradle", body, group="zed", color="cradle", datums=dat, note="cavity from NOMINAL envelope + default clearance; pending_measurement")
    bar_wp = box(dat["bar_len"], bar["width"], bar["thickness"])
    for sx in (-1, 1):
        bar_wp = bar_wp.cut(cyl_z(PIN_D + 2 * C, bar["thickness"] + 2, x=sx * ear_x, z0=-1))
    add("zed_retention_bar", bar_wp, group="zed", color="bar", note="slides along X through the wall slots; pinned at both ears")
    add("pin_bar_18", pin_solid(PIN_D, 18, PIN_HEAD_D, PIN_HEAD_H), group="zed", color="pin", note="ear pin: 4 mm in the bar + 14 mm in the ear")
    add("pin_lock_14", pin_solid(PIN_D, 14, PIN_HEAD_D, PIN_HEAD_H), group="zed", color="pin", note="dovetail lock pin: 2 mm floor + 6 mm rail + 6 mm blind in the block; head recessed under the floor pad")
    add("soft_pad_floor", box(cav_L - 2 * C, y_rear_in - y_cam_front - 0.2, pad), group="zed", color="pad", material="TPU candidate")
    add("soft_pad_rear", box(cav_L - 2 * C, pad, Hc), group="zed", color="pad", material="TPU candidate")
    add("soft_pad_top", box(cav_L - 2 * C, bar["width"], pad), group="zed", color="pad", material="TPU candidate")
    add("camera_envelope_nominal", box(Lc, Dc, Hc), group="reference", color="camera", printed=False, note="Stereolabs nominal 124.5 x 30.5 x 26.5; pending_measurement")
    up = usb["plug_envelope"]
    plug = box(up["length_x"], up["width_y"], up["height_z"]).union(
        box(up["cable_stub_x"], up["cable_d"], up["cable_d"]).translate((up["length_x"] / 2 + up["cable_stub_x"] / 2, 0, (up["height_z"] - up["cable_d"]) / 2)))
    add("usb_plug_envelope", plug, group="reference", color="usb", printed=False, note="assumed USB-C plug + straight cable stub; position pending_measurement")
    return dat


# ============================================================================= angle block (FR1-06 + steep pitches)
def build_angle_block(pitch: float) -> dict:
    """Block on the crossbar (full-wrap saddle, pin at crossbar centre) with a dovetail face whose outward normal is
    n = (0, -sin p, cos p). The face centre F is placed just behind the front edge so steep pitches (65-75 deg) give a
    compact block with the dovetail on its front; shallow pitches recover the top-face wedge."""
    a, dv, cb = D["angle_block"], D["dovetail"], D["crossbar"]
    sx, sy = a["size_x"], a["size_y"]
    p = math.radians(pitch)
    sp, cpz = math.sin(p), math.cos(p)
    saddle_d = cb["outer"] + C
    half_face = (dv["tip_width"] + 2 * C) / 2 + a["face_margin"]          # half extent of face material along the face direction u
    depth = dv["height"] + C + a["min_material_under_slot"]                # material needed below the face along -n
    # face centre: 2 mm inside the front edge for the front-most material point, above the saddle for the lowest point
    y_c = -sy / 2 + 2 + half_face * cpz                                    # front-top point F + half_face*u has y = y_c + half_face*cos p... keep >= -sy/2+2
    y_c = max(y_c, -sy / 2 + 2 + depth * sp - half_face * cpz)             # front-low point F - depth*n - half_face*u
    z_c = saddle_d + 2 + depth * cpz + half_face * sp                      # lowest material point F - depth*n - half_face*u above the saddle (+2)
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


# ============================================================================= tubes, connector, foot, brace, clip, plug, pins
def tube_holes(ln: float, pl: float, pitch: float) -> list[float]:
    """Cross-hole x positions: 10 mm from the socket end, every `pitch`, 10 mm from the plug root end, and 10 mm INTO the plug
    (so it lines up with the next segment's socket-end hole)."""
    xs = {-ln / 2 + 10, ln / 2 - 10, ln / 2 + 10}
    x = -ln / 2 + 10
    while x <= ln / 2 - 10 + 1e-9:
        xs.add(round(x, 3))
        x += pitch
    return sorted(xs)


def build_tube(name: str, p: dict, group: str, color: str, ln: float | None = None) -> dict:
    """Square tube along X, CENTRED on its axis (y=z=0): x in [-ln/2, ln/2 + plug]. Socket end at -X, plug at +X."""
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
    add(name, tube, group=group, color=color, length=ln, outer=o, wall=w, inner=inner, plug=pl, hole_x_local=holes,
        note="axis-centred; x from -L/2 (socket end) to +L/2+plug; cross holes along Y")
    return {"holes": holes, "inner": inner, "outer": o, "plug": pl, "length": ln}


def build_connector() -> dict:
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
    add("corner_connector", blk, group="gantry", color="connector", size=[sx, sy, sz], crossbar_axis_z=cb_z,
        note="post plug pocket from below (pin 10 mm above the bottom); crossbar plug / double plug pockets on both X faces (pins 10 mm in from the faces)")
    k = cb_inner - 2 * C
    dp = box(cn["double_plug_length"], k, k, cz=True)
    for xh in (-cn["double_plug_length"] / 2 + 10, cn["double_plug_length"] / 2 - 10):
        dp = dp.cut(cyl_y(PIN_D + 2 * C, k + 2, x=xh))
    add("double_plug", dp, group="gantry", color="plug", note="joins the left connector pocket and the first crossbar socket end")
    return {"cb_z": cb_z, "size": [sx, sy, sz]}


def build_foot() -> dict:
    fp, po = D["foot"], D["post"]
    px, py, pz = fp["plate"]
    foot = box(px, py, pz).union(box(fp["boss"], fp["boss"], fp["boss_height"]).translate((0, 0, pz)))
    foot = foot.cut(box(po["outer"] + 2 * C, po["outer"] + 2 * C, fp["socket_depth"] + 0.01).translate((0, 0, pz + fp["boss_height"] - fp["socket_depth"])))
    top = pz + fp["boss_height"]
    pin_z = top - fp["socket_depth"] + 10          # 10 mm above the post's bottom end = the post's socket-end hole
    foot = foot.cut(cyl_y(PIN_D + 2 * C, fp["boss"] + 2, z=pin_z))
    for sx in (-1, 1):
        for sy in (-1, 1):
            foot = foot.cut(cyl_z(fp["clamp_hole_diameter"], pz + 2, x=sx * (px / 2 - 12), y=sy * (py / 2 - 12), z0=-1))
    add("foot", foot, group="gantry", color="foot", pin_z=pin_z, socket_depth=fp["socket_depth"], top=top, note=fp["note"])
    return {"pin_z": pin_z, "socket_depth": fp["socket_depth"], "top": top}


def build_brace(name: str, pitch: float) -> None:
    b = D["brace"]
    ln = pitch + 2 * b["end_margin"]
    bar = box(ln, b["width"], b["thickness"])
    for sx in (-1, 1):
        bar = bar.cut(cyl_z(PIN_D + 2 * C, b["thickness"] + 2, x=sx * pitch / 2, z0=-1))
    add(name, bar, group="gantry", color="brace", hole_pitch=pitch, length=ln, note="flat bar; local: along X, thickness along Z (z in [0,t]); in the bench it lies in the XZ plane on the -Y faces")


def build_spacer() -> None:
    b = D["brace"]
    s = box(b["width"], b["width"], b["spacer_thickness"]).cut(cyl_z(PIN_D + 2 * C, b["spacer_thickness"] + 2, z0=-1))
    add("brace_spacer", s, group="gantry", color="brace", note="takes up the 5 mm face offset between the 40 post and the 30 crossbar")


def build_pins() -> None:
    add("pin_long_60", pin_solid(PIN_D, 60, PIN_HEAD_D, PIN_HEAD_H, peg=True), group="gantry", color="pin", note="angle block / cable clip through the crossbar (50 wrap + 10 protrusion); peg-retained")
    add("pin_tube_52", pin_solid(PIN_D, 52, PIN_HEAD_D, PIN_HEAD_H, peg=True), group="gantry", color="pin", note="through 40 post joints (40 + 12 protrusion); peg-retained")
    add("pin_foot_62", pin_solid(PIN_D, 62, PIN_HEAD_D, PIN_HEAD_H, peg=True), group="gantry", color="pin", note="through the 54 foot boss + post; peg-retained")
    add("pin_conn_68", pin_solid(PIN_D, 68, PIN_HEAD_D, PIN_HEAD_H, peg=True), group="gantry", color="pin", note="through the 60 connector; peg-retained")
    add("pin_tube_42", pin_solid(PIN_D, 42, PIN_HEAD_D, PIN_HEAD_H, peg=True), group="gantry", color="pin", note="through 30 crossbar joints; peg-retained")
    add("pin_brace_70", pin_solid(PIN_D, 70, PIN_HEAD_D, PIN_HEAD_H, peg=True), group="gantry", color="pin", note="brace (10) [+ spacer 5] + tube; peg-retained")
    add("pin_tile_28", pin_solid(PIN_D, 28, PIN_HEAD_D, PIN_HEAD_H), group="platform", color="pin", note="vertical tile lock pin; head recessed flush across the seam counterbores")
    add("retaining_peg", cyl_z(PEG_D, PEG_L).union(cyl_z(PEG_D + 3, 1.5, z0=PEG_L)), group="gantry", color="pin", note="cross peg through the pin tip (along X in the bench); fit depends on coupon_peg_hole")


def build_cable_clip() -> None:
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


# ============================================================================= tiles / cut-out tiles around the clamp baseplates
def tile_body(top_plate: float) -> cq.Workplane:
    t = D["tile"]
    s, h, w, rib = t["size"], t["height"], t["wall"], t["rib"]
    body = box(s, s, h)
    pocket = (s - 2 * w - rib) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            off = (pocket + rib) / 2
            body = body.cut(box(pocket, pocket, h - top_plate).translate((sx * off, sy * off, -0.01)))
    return body


def add_keys(body: cq.Workplane) -> cq.Workplane:
    t = D["tile"]
    s, h, k = t["size"], t["height"], t["key"]
    pin_d = PIN_D + 2 * C
    zc = h / 2
    for off in (-k["offset"], k["offset"]):
        body = body.union(box(k["protrusion"], k["length"], k["height"], cz=True).translate((s / 2 + k["protrusion"] / 2, off, zc)))
        body = body.union(box(k["length"], k["protrusion"], k["height"], cz=True).translate((off, s / 2 + k["protrusion"] / 2, zc)))
        body = body.cut(box(k["protrusion"] + C, k["length"] + 2 * C, k["height"] + 2 * C, cz=True).translate((-s / 2 + (k["protrusion"] + C) / 2 - 0.01, off, zc)))
        body = body.cut(box(k["length"] + 2 * C, k["protrusion"] + C, k["height"] + 2 * C, cz=True).translate((off, -s / 2 + (k["protrusion"] + C) / 2 - 0.01, zc)))
        # pin holes + head counterbores on BOTH sides of each seam (the head spans the seam)
        for (hx, hy) in ((s / 2 + k["protrusion"] / 2, off), (off, s / 2 + k["protrusion"] / 2), (-s / 2 + k["protrusion"] / 2, off), (off, -s / 2 + k["protrusion"] / 2)):
            body = body.cut(cyl_z(pin_d, h + 2, x=hx, y=hy, z0=-1))
            body = body.cut(cyl_z(PIN_HEAD_D + 2 * C, PIN_HEAD_H + 0.5, x=hx, y=hy, z0=h - PIN_HEAD_H))
    return body


def build_tiles() -> dict:
    t = D["tile"]
    cut = t["cutout"]
    s = t["size"]
    add("platform_tile", add_keys(tile_body(t["top_plate"])), group="platform", color="tile", size=s, note="ribbed underside; rests on the desk")
    fx, fy = cut["baseplate_footprint_xy"]
    cl = cut["clearance"]
    # base centre sits on a tile seam at y = s/2 (row 0). Cut-out: x within +/-(fx/2+cl) of the seam, y from the front edge to fy/2+cl past the centre.
    half_w = fx / 2 + cl
    y_back = s / 2 + fy / 2 + cl                       # local y of the cut-out's rear face (tile local origin at tile centre -> rear = y_back - s/2)
    rear_local = y_back - s / 2
    base = add_keys(tile_body(t["top_plate"]))
    # right half of the pair (tile left of the seam): cut-out on its +X side
    kp = t["key"]["protrusion"] + 1
    cut_w = half_w + kp                                    # from (seam - half_w) past the keys on the cut face
    cR = base.cut(box(cut_w, (rear_local + s / 2) + 1, t["height"] + 2).translate((s / 2 + kp - cut_w / 2, (rear_local - s / 2) / 2 - 0.5, -1)))
    cL = base.cut(box(cut_w, (rear_local + s / 2) + 1, t["height"] + 2).translate((-(s / 2 + kp - cut_w / 2), (rear_local - s / 2) / 2 - 0.5, -1)))
    add("platform_tile_cutout_R", cR, group="platform", color="cutout", note="tile LEFT of a base seam: open on its +X side and front edge for the clamp baseplate; " + cut["note"])
    add("platform_tile_cutout_L", cL, group="platform", color="cutout", note="tile RIGHT of a base seam: open on its -X side and front edge for the clamp baseplate; " + cut["note"])
    return {"half_w": half_w, "rear_local": rear_local}


def build_robot_references() -> dict:
    rr = D["robot_reference"]
    info = {}
    try:
        plate = importers.importStep(str(ROOT / rr["baseplate_step"]))
        bb = plate.val().BoundingBox()
        plate = plate.translate((-(bb.xmin + bb.xlen / 2), -(bb.ymin + bb.ylen / 2), -bb.zmin))   # centre in XY, bottom on z=0
        add("nexarm_baseplate_official", plate, group="reference", color="baseplate", printed=False, note="imported from the official STEP; centred; hole pattern not verified against the delivered arms")
        info["baseplate_bbox"] = [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)]
    except Exception:  # noqa: BLE001
        info["baseplate_import_error"] = traceback.format_exc()
    env = rr["base_link_envelope"]
    add("nexarm_base_link_envelope", cyl_z(env["diameter"], env["height"]), group="reference", color="robot", printed=False, note=env["source"] + "; cylinder envelope only, not the arm")
    return info


# ============================================================================= scenes
class Scene:
    def __init__(self, name: str):
        self.name = name
        self.instances: list[dict] = []
        self.solids: dict[str, cq.Workplane] = {}

    def add(self, inst_name: str, part: str, t=(0, 0, 0), rot=(0, 0, 0), status="designed", **extra) -> cq.Workplane:
        wp, meta = PARTS[part]
        solid = place(wp, rot, t)
        self.solids[inst_name] = solid
        self.instances.append({
            "instance": inst_name, "part": part, "stl": f"cad/out/stl/{part}.stl", "step": f"cad/out/step/{part}.step",
            "translation_mm": [round(float(v), 3) for v in t], "rotation_deg_xyz": [round(float(v), 3) for v in rot],
            "color_rgba": list(COLORS.get(meta.get("color", "tile"), (0.5, 0.5, 0.5, 1.0))),
            "material": meta.get("material", "PETG candidate" if meta.get("printed", True) else "reference (not printed)"),
            "printed": meta.get("printed", True), "status": status, **extra,
        })
        return solid

    def to_assembly(self) -> cq.Assembly:
        assy = cq.Assembly(name=self.name)
        for inst in self.instances:
            assy.add(self.solids[inst["instance"]], name=inst["instance"], color=cq.Color(*inst["color_rgba"]))
        return assy

    def export(self, step_path: Path, svg_views: dict | None = None) -> None:
        assy = self.to_assembly()
        try:
            assy.export(str(step_path))
        except Exception:  # noqa: BLE001
            assy.save(str(step_path))
        if svg_views:
            comp = assy.toCompound()
            for view, d in svg_views.items():
                exporters.export(comp, str(OUT / "drawings" / f"{self.name}_{view}.svg"), opt={"projectionDir": d, "width": 1200, "height": 800, "showAxes": True, "marginLeft": 20, "marginTop": 20})

    def pairwise_interference(self, skip_pairs: set[frozenset] | None = None, tol: float = 0.01) -> dict:
        hits, checked = [], 0
        for a, b in itertools.combinations(list(self.solids), 2):
            if skip_pairs and frozenset((a, b)) in skip_pairs:
                continue
            v = intersect_volume(self.solids[a], self.solids[b])
            checked += 1
            if v > tol:
                hits.append({"a": a, "b": b, "intersection_volume_mm3": round(v, 3)})
        return {"pairs_checked": checked, "tolerance_mm3": tol, "interferences": hits, "pass": not hits}

    def sweep_check(self, label: str, sweep: cq.Workplane, exclude: set[str], tol: float = 0.01) -> dict:
        hits = [{"blocked_by": n, "volume_mm3": round(v, 3)} for n, s in self.solids.items() if n not in exclude for v in [intersect_volume(sweep, s)] if v > tol]
        return {"check": label, "excluded": sorted(exclude), "blocked": hits, "pass": not hits}


def camera_mount_scene(pitch: float, cr: dict, ab: dict, origin=(0, 0, 0), name: str | None = None, crossbar_part: str = "crossbar_segment_260", crossbar_hole_x: float = 0.0, include_crossbar: bool = True) -> tuple[Scene, dict]:
    """Angle block + cradle set on a crossbar. origin = crossbar axis point under the block."""
    cb_o = D["crossbar"]["outer"]
    ox, oy, oz = origin
    sc = Scene(name or f"assembly_camera_mount_{int(pitch)}deg")
    if include_crossbar:
        sc.add("crossbar", crossbar_part, t=(ox - crossbar_hole_x, oy, oz))
    sc.add(f"angle_block_{int(pitch)}deg", f"angle_block_{int(pitch)}deg", t=(ox, oy, oz - cb_o / 2))
    sy = D["angle_block"]["size_y"]
    y_face = oy + sy / 2
    y_tip = y_face - 60                                   # rot (-90,0,0): local +Z -> +Y, so tip at y_tip and head seated on the +Y face
    sc.add("pin_block_crossbar", "pin_long_60", t=(ox, y_tip, oz), rot=(-90, 0, 0))
    peg_y = y_tip + 3
    sc.add("peg_block_crossbar", "retaining_peg", t=(ox - PEG_L / 2, peg_y, oz), rot=(0, 90, 0))   # local +Z -> +X
    face = (ox, oy + ab["y_c"], oz - cb_o / 2 + ab["z_c"])
    rot = (pitch, 0, 0)

    def on_face(local_t):
        gx, gy, gz = rot_vec(local_t, rot)
        return (face[0] + gx, face[1] + gy, face[2] + gz)

    z = D["zed_cradle"]
    Lc, Dc, Hc = z["camera_envelope_LxDxH"]
    pad = z["contact_pad_thickness"]
    sc.add("cradle", "zed_cradle", t=face, rot=rot)
    sc.add("pin_dovetail_lock", "pin_lock_14", t=on_face((0, 0, -(D["dovetail"]["height"] + D["angle_block"]["lock_pin_blind_depth"]))), rot=rot)
    sc.add("soft_pad_floor", "soft_pad_floor", t=on_face((0, (cr["y_cam_front"] + cr["y_rear_in"]) / 2 - 0.1, z["floor"])), rot=rot)
    sc.add("soft_pad_rear", "soft_pad_rear", t=on_face((0, cr["y_rear_in"] - pad / 2, cr["z_cam_bot"])), rot=rot)
    sc.add("camera_envelope_nominal", "camera_envelope_nominal", t=on_face((0, (cr["y_cam_front"] + cr["y_cam_back"]) / 2, cr["z_cam_bot"])), rot=rot, status="reference")
    sc.add("soft_pad_top", "soft_pad_top", t=on_face((0, cr["ear_y_c"], cr["z_cam_top"])), rot=rot)
    sc.add("retention_bar", "zed_retention_bar", t=on_face((0, cr["ear_y_c"], cr["bar_z0"] + C)), rot=rot)
    bar_top = cr["bar_z0"] + C + z["retention_bar"]["thickness"]
    for sx, nm in ((-1, "pin_ear_left"), (1, "pin_ear_right")):
        sc.add(nm, "pin_bar_18", t=on_face((sx * cr["ear_x"], cr["ear_y_c"], bar_top - 18)), rot=rot)
    up = z["usb_keepout"]["plug_envelope"]
    plug_local = (cr["usb_side"] * (Lc / 2 + up["length_x"] / 2), cr["usb_y_c"], cr["z_cam_bot"] + (Hc - up["height_z"]) / 2 + z["usb_keepout"]["z_offset_from_camera_bottom"])
    sc.add("usb_plug_envelope", "usb_plug_envelope", t=on_face(plug_local), rot=rot, status="reference")

    report: dict = {"pitch_deg": pitch}
    skip = {frozenset((p_, "camera_envelope_nominal")) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")}
    report["pairwise"] = sc.pairwise_interference(skip_pairs=skip)
    report["pad_camera_contact_volumes_mm3"] = {p_: round(intersect_volume(sc.solids[p_], sc.solids["camera_envelope_nominal"]), 3) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")}
    report["pad_camera_contact_pass"] = all(v <= 0.01 for v in report["pad_camera_contact_volumes_mm3"].values())
    bar_len = cr["bar_len"]
    bar_sweep = place(box(2 * bar_len, z["retention_bar"]["width"], z["retention_bar"]["thickness"]).translate((bar_len / 2, 0, 0)), rot, on_face((0, cr["ear_y_c"], cr["bar_z0"] + C)))
    report["sweep_retention_bar_slide_in_from_+X"] = sc.sweep_check("retention bar slides in along +X", bar_sweep, {"retention_bar", "pin_ear_left", "pin_ear_right"})
    for sx, nm in ((-1, "pin_ear_left"), (1, "pin_ear_right")):
        sw = place(cyl_z(PIN_HEAD_D, 80), rot, on_face((sx * cr["ear_x"], cr["ear_y_c"], bar_top)))
        report[f"sweep_{nm}_from_above"] = sc.sweep_check(f"{nm} approaches from above the bar", sw, {nm})
    lock_sw = place(cyl_z(PIN_HEAD_D, 60), rot, on_face((0, 0, z["floor"])))
    report["sweep_pin_dovetail_lock_from_cavity"] = sc.sweep_check("dovetail lock pin inserted from the empty camera cavity (before camera + floor pad)", lock_sw, {"pin_dovetail_lock", "camera_envelope_nominal", "soft_pad_floor", "soft_pad_rear", "soft_pad_top", "retention_bar"})
    pin_sw = place(cyl_z(PIN_HEAD_D, 120), (-90, 0, 0), (ox, y_face, oz))
    report["sweep_pin_block_crossbar_from_+Y"] = sc.sweep_check("long pin approaches along -Y from the +Y side", pin_sw, {"pin_block_crossbar", "peg_block_crossbar"})
    peg_sw = place(cyl_z(PEG_D + 3, 60), (0, -90, 0), (ox + PEG_L / 2, peg_y, oz))
    report["sweep_peg_block_crossbar_from_+X"] = sc.sweep_check("retaining peg approaches along -X", peg_sw, {"peg_block_crossbar", "pin_block_crossbar"})
    usb_len = up["length_x"] + up["cable_stub_x"] + 60
    usb_sw = place(box(usb_len, up["width_y"], up["height_z"]).translate((cr["usb_side"] * (usb_len / 2 - up["length_x"] / 2), 0, 0)), rot, on_face(plug_local))
    report["sweep_usb_plug_out_along_side"] = sc.sweep_check("USB plug + cable withdrawn straight out of the side", usb_sw, {"usb_plug_envelope", "camera_envelope_nominal"})
    cradle_sw = place(box(cr["body_L"] * 2, cr["body_D"], cr["body_H"]).translate((cr["body_L"] / 2, 0, 0)), rot, face)
    report["sweep_cradle_dovetail_slide_from_+X"] = sc.sweep_check("cradle slides onto the block along +X", cradle_sw, {"cradle", "retention_bar", "pin_ear_left", "pin_ear_right", "pin_dovetail_lock", "soft_pad_floor", "soft_pad_rear", "soft_pad_top", "camera_envelope_nominal", "usb_plug_envelope"})
    report["pin_engagement_mm"] = {
        "pin_block_crossbar": {"shaft": 60, "block_wall_each": round((sy - (cb_o + 2 * C)) / 2, 2), "crossbar": cb_o, "protrusion_for_peg": round(60 - sy - 2, 2), "peg_hole_from_tip": 3},
        "pin_ear": {"shaft": 18, "in_bar": z["retention_bar"]["thickness"], "in_ear": round(18 - z["retention_bar"]["thickness"], 2)},
        "pin_dovetail_lock": {"shaft": 14, "cradle_floor_below_counterbore": z["floor"] - PIN_HEAD_H, "rail": D["dovetail"]["height"], "block_blind_depth": D["angle_block"]["lock_pin_blind_depth"], "head_recess": PIN_HEAD_H},
    }
    cam_c = on_face((0, (cr["y_cam_front"] + cr["y_cam_back"]) / 2, cr["z_cam_bot"] + Hc / 2))
    report["camera_centre_mm"] = [round(v, 2) for v in cam_c]
    report["camera_optical_axis_direction"] = [0, round(-math.cos(math.radians(pitch)), 4), round(-math.sin(math.radians(pitch)), 4)]
    report["front_lip_mm"] = cr["lip_h"]
    report["all_sweeps_pass"] = all(v["pass"] for k, v in report.items() if k.startswith("sweep_"))
    return sc, report


def view_check(cam_c, pitch: float) -> dict:
    """Nominal frustum footprint on the platform top and coverage of the provisional shared workspace."""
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
            corners[nm] = "above horizon (no ground intersection)"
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
        hx = sum(d[i] * right[i] for i in range(3)) / f
        vy = sum(d[i] * up[i] for i in range(3)) / f
        inside[nm] = bool(abs(hx) <= th and abs(vy) <= tv)
    return {"fov_deg_hv_nominal": [hfov, vfov], "camera_centre_mm": [round(v, 2) for v in cam_c], "pitch_deg": pitch, "optical_axis_hits_platform_at": axis_hit,
            "footprint_corners_on_platform_top": corners, "shared_workspace_mm": ws, "workspace_corners_inside_frustum": inside, "all_workspace_corners_visible": all(inside.values()),
            "note": "nominal FOV and nominal pose only; not a calibration; occlusion by the arms is not evaluated"}


def bench_scene(cr: dict, ab_default: dict, pitch: float, tubes: dict, conn: dict, foot: dict, tiles: dict) -> tuple[Scene, dict]:
    b, r, g = L["bench"], L["robot_layout"], L["camera_gantry"]
    tile = b["nominal_tile"]
    th = D["tile"]["height"]
    sc = Scene("assembly_bench_full")
    unresolved = []
    bases = {"left": r["left_base_center_from_front_left"], "right": r["right_base_center_from_front_left"]}
    cutout_cells = {}
    for name, (cx, cy) in bases.items():
        i, j = int(round(cx / tile)), int(cy // tile)
        cutout_cells[(i - 1, j)] = ("platform_tile_cutout_R", name)
        cutout_cells[(i, j)] = ("platform_tile_cutout_L", name)
    for i in range(b["tiles_x"]):
        for j in range(b["tiles_y"]):
            t = (tile / 2 + i * tile, tile / 2 + j * tile, 0)
            if (i, j) in cutout_cells:
                part, which = cutout_cells[(i, j)]
                sc.add(f"tile_{i}_{j}_cutout_{which}", part, t=t, status="placeholder_pending_measurement", robot=which)
            else:
                sc.add(f"tile_{i}_{j}", "platform_tile", t=t)
    k = D["tile"]["key"]
    for i in range(b["tiles_x"]):
        for j in range(b["tiles_y"]):
            cx, cy = tile / 2 + i * tile, tile / 2 + j * tile
            for off in (-k["offset"], k["offset"]):
                if i + 1 < b["tiles_x"] and not ((i, j) in cutout_cells and (i + 1, j) in cutout_cells):   # no pin across a cut-out seam
                    sc.add(f"pin_tile_x_{i}_{j}_{'p' if off > 0 else 'm'}", "pin_tile_28", t=(cx + tile / 2 + k["protrusion"] / 2, cy + off, 0))
                if j + 1 < b["tiles_y"]:
                    sc.add(f"pin_tile_y_{i}_{j}_{'p' if off > 0 else 'm'}", "pin_tile_28", t=(cx + off, cy + tile / 2 + k["protrusion"] / 2, 0))
    # robot references (not printed): official baseplate on the desk, base-link envelope on top
    for name, (cx, cy) in bases.items():
        if "nexarm_baseplate_official" in PARTS:
            sc.add(f"baseplate_{name}", "nexarm_baseplate_official", t=(cx, cy, 0), status="reference")
        sc.add(f"base_link_envelope_{name}", "nexarm_base_link_envelope", t=(cx, cy, D["robot_reference"]["baseplate_nominal_mm"][2]), status="reference")
    unresolved += [
        "robot bases: official clamp baseplate (168 x 120 x 5, from STEP) sits on the desk at the front edge; hole pattern, clamp hardware and plate orientation (long side along X assumed) are unverified",
        f"platform top is {th} mm above the desk while the baseplate top is {D['robot_reference']['baseplate_nominal_mm'][2]} mm: the arm base is recessed {th - D['robot_reference']['baseplate_nominal_mm'][2]} mm below the work surface; tile height is a parameter, decision pending",
        "the retired 150 x 150 printed base adapter conflicted with the 168 mm baseplate width and the front-edge clamp position; replaced by cut-out tiles that do not carry the arm",
    ]
    # ---- gantry
    post_x, gy = g["post_x_positions"], g["gantry_y"]
    po = D["post"]["outer"]
    p_len = tubes["post"]["length"]
    for px, side in zip(post_x, ("L", "R")):
        sc.add(f"foot_{side}", "foot", t=(px, gy, th))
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
            length = int(part.split("_")[-1])
            y_tip = gy + ywidth / 2 - length
            sc.add(nm, part, t=(px, y_tip, zp), rot=(-90, 0, 0))
            sc.add(nm.replace("pin_", "peg_"), "retaining_peg", t=(px - PEG_L / 2, y_tip + 3, zp), rot=(0, 90, 0))
    z_cb = z_conn + conn["cb_z"]
    cn = D["corner_connector"]
    half = cn["size"][0] / 2
    x_left_face, x_right_face = post_x[0] + half, post_x[1] - half
    seg_list = g["crossbar_segments_mm"]
    if abs(sum(seg_list) - (x_right_face - x_left_face)) > 1e-6:
        raise ValueError(f"crossbar segments {seg_list} must fill the span {x_right_face - x_left_face} between connector faces")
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
        xj = cxs - ln / 2 + 10
        y_tip = gy + cb_o / 2 - 42
        sc.add(f"pin_crossbar_joint_{kk}", "pin_tube_42", t=(xj, y_tip, z_cb), rot=(-90, 0, 0))
        sc.add(f"peg_crossbar_joint_{kk}", "retaining_peg", t=(xj - PEG_L / 2, y_tip + 3, z_cb), rot=(0, 90, 0))
    for nm, xj in (("crossbar_right_connector", x_right_face + 10), ("crossbar_left_connector", x_left_face - 10)):
        y_tip = gy + cn["size"][1] / 2 - 68
        sc.add(f"pin_{nm}", "pin_conn_68", t=(xj, y_tip, z_cb), rot=(-90, 0, 0))
        sc.add(f"peg_{nm}", "retaining_peg", t=(xj - PEG_L / 2, y_tip + 3, z_cb), rot=(0, 90, 0))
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
        y_tip = gy + oy_clip / 2 - 60
        sc.add("pin_cable_clip", "pin_long_60", t=(clip_x, y_tip, z_cb), rot=(-90, 0, 0))
        sc.add("peg_cable_clip", "retaining_peg", t=(clip_x - PEG_L / 2, y_tip + 3, z_cb), rot=(0, 90, 0))
    brace_info = []
    post_holes_global = sorted({zc + hx for zc in (z_c1, z_c2) for hx in PARTS["post_segment"][1]["hole_x_local"] if abs(hx) < p_len / 2})
    cb_holes = sorted(c[1] for c in candidates)
    for px, side, sign in ((post_x[0], "L", 1), (post_x[1], "R", -1)):
        zp = min(post_holes_global, key=lambda v: abs(v - (z_cb - 150)))
        xc = min(cb_holes, key=lambda v: abs(v - (px + sign * 150)))
        pitch_len = math.hypot(xc - px, z_cb - zp)
        bname = f"brace_{side}"
        build_brace(bname, pitch_len)
        ang = math.degrees(math.atan2(z_cb - zp, xc - px))
        bt = D["brace"]["thickness"]
        by = gy - po / 2 - bt
        mid = ((px + xc) / 2, by + bt / 2, (zp + z_cb) / 2)
        sc.add(bname, bname, t=(mid[0], by + bt, mid[2]), rot=(90, -ang, 0), status="designed")
        sc.add(f"brace_spacer_{side}", "brace_spacer", t=(xc, gy - cb_o / 2, z_cb), rot=(90, 0, 0), status="designed")
        for nm, xpin, zpin, stack in ((f"pin_brace_post_{side}", px, zp, po / 2), (f"pin_brace_crossbar_{side}", xc, z_cb, cb_o / 2)):
            y_tip = gy + stack - 70
            sc.add(nm, "pin_brace_70", t=(xpin, y_tip, zpin), rot=(-90, 0, 0))
            sc.add(nm.replace("pin_", "peg_"), "retaining_peg", t=(xpin - PEG_L / 2, y_tip + 3, zpin), rot=(0, 90, 0))
        brace_info.append({"side": side, "post_hole_z": round(zp, 2), "crossbar_hole_x": round(xc, 2), "pitch_mm": round(pitch_len, 2), "angle_deg": round(ang, 2)})
    unresolved += [
        "braces: flat bars on the -Y faces pinned through existing hole rows with a 5 mm spacer at the crossbar end; stack and peg retention modelled, not fit-tested; no +Y-side counterpart",
        "lateral (Y) stiffness of the gantry plane frame and desk fixing of the feet are not designed; feet have optional clamp holes only",
        "wrist cameras and the robot arms are not part of this CAD (simulation/ by the main conversation); only the official baseplate and a base-link envelope are placed as references",
        "platform edge keys protrude 6 mm beyond x=900 / y=600 (last column/row male keys); outermost female slots are open",
        "retaining pegs rely on a printed 3 mm peg: fit depends on coupon_peg_hole; an alternative clip is not designed",
    ]
    report = {
        "crossbar_axis_z": round(z_cb, 2), "achieved_camera_centre_mm": mrep["camera_centre_mm"], "camera_height_above_platform_top_mm": round(mrep["camera_centre_mm"][2] - th, 2),
        "nominal_camera_position_mm": g["nominal_camera_position_from_front_left"], "look_at_point_mm": g.get("look_at_point_mm"), "camera_mount_hole_x": round(cam_x, 2), "braces": brace_info,
        "post_axes_x": post_x, "gantry_y": gy, "connector_inner_faces_x": [x_left_face, x_right_face], "crossbar_segments": seg_list,
        "post_stack_z": {"foot_top": th + foot["top"], "post1_bottom": z_bot1, "post2_bottom": z_bot2, "connector_bottom": z_conn},
        "robot_bases_mm": bases,
    }
    skip = {frozenset(("cam_" + p_, "cam_camera_envelope_nominal")) for p_ in ("soft_pad_floor", "soft_pad_rear", "soft_pad_top")}
    # the baseplate references sit on the desk below the cut-out tiles: no contact expected; base-link envelope stands on the plate (face contact)
    for name in bases:
        skip.add(frozenset((f"baseplate_{name}", f"base_link_envelope_{name}")))
    report["pairwise"] = sc.pairwise_interference(skip_pairs=skip)
    report["camera_mount_checks"] = mrep
    report["view_check"] = view_check(mrep["camera_centre_mm"], pitch)
    report["unresolved_interfaces"] = unresolved
    return sc, report


# ============================================================================= export + checks
def export_parts() -> dict:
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


def mesh_checks(manifest: dict) -> dict:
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
        cad_vol = rec.get("cad_volume_mm3") or 0
        bodies = int(len(m.split(only_watertight=False)))
        printed = rec.get("printed", True)
        report[name] = {
            "watertight": bool(m.is_watertight), "winding_consistent": bool(m.is_winding_consistent), "volume_positive": vol > 0, "volume_mm3": round(vol, 1),
            "volume_matches_cad_within_1pct": abs(vol - cad_vol) <= 0.01 * max(cad_vol, 1), "extents_mm": ext, "within_part_limit": within or not printed,
            "faces": int(len(m.faces)), "bodies": bodies, "printed": printed,
            "ok": bool(m.is_watertight and m.is_winding_consistent and vol > 0 and (within or not printed) and bodies == 1),
        }
    return report


def bench_layout_svg(rep: dict) -> None:
    b, r, g = L["bench"], L["robot_layout"], L["camera_gantry"]
    W, Dp, tile = b["width"], b["depth"], b["nominal_tile"]
    ws = L["shared_workspace_mm"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W+120}" height="{Dp+160}" viewBox="-60 -100 {W+120} {Dp+160}" font-family="sans-serif" font-size="14">']
    out.append('<text x="0" y="-75" font-size="18">Bench top view, origin = desk front edge / platform front-left corner (mm). GEOMETRY ONLY - no load rating, interfaces pending measurement.</text>')
    out.append(f'<text x="0" y="-52">platform {W} x {Dp} x {b["nominal_height"]}; follower bases clamp the FRONT edge at {r["left_base_center_from_front_left"]} / {r["right_base_center_from_front_left"]}; gantry posts x={g["post_x_positions"]} at y={g["gantry_y"]}; camera centre {rep["achieved_camera_centre_mm"]}, pitch {D["angle_block"]["default_pitch_deg"]} deg</text>')

    def Y(y):
        return Dp - y

    for i in range(b["tiles_x"]):
        for j in range(b["tiles_y"]):
            out.append(f'<rect x="{i*tile}" y="{Y((j+1)*tile)}" width="{tile}" height="{tile}" fill="#f3f0e6" stroke="#888"/>')
    out.append(f'<rect x="{ws["x"][0]}" y="{Y(ws["y"][1])}" width="{ws["x"][1]-ws["x"][0]}" height="{ws["y"][1]-ws["y"][0]}" fill="#dff0d8" stroke="#3a7d3a" stroke-dasharray="8,4"/>')
    out.append(f'<text x="{ws["x"][0]+8}" y="{Y(ws["y"][1])+20}" font-size="12">provisional shared workspace</text>')
    fx, fy = D["tile"]["cutout"]["baseplate_footprint_xy"]
    for name, (cx, cy) in (("left", r["left_base_center_from_front_left"]), ("right", r["right_base_center_from_front_left"])):
        out.append(f'<rect x="{cx-fx/2}" y="{Y(cy+fy/2)}" width="{fx}" height="{fy}" fill="#444" stroke="#000"/>')
        out.append(f'<circle cx="{cx}" cy="{Y(cy)}" r="56" fill="#9aa" stroke="#333" stroke-dasharray="4,3"/>')
        out.append(f'<text x="{cx-80}" y="{Y(cy+fy/2)-8}" font-size="12">{name} follower base: clamp plate 168x120 (hole pattern pending)</text>')
    gy = g["gantry_y"]
    out.append(f'<line x1="{g["post_x_positions"][0]}" y1="{Y(gy)}" x2="{g["post_x_positions"][1]}" y2="{Y(gy)}" stroke="#444" stroke-width="6"/>')
    for px in g["post_x_positions"]:
        out.append(f'<rect x="{px-60}" y="{Y(gy+60)}" width="120" height="120" fill="none" stroke="#444" stroke-dasharray="4,3"/>')
        out.append(f'<rect x="{px-20}" y="{Y(gy+20)}" width="40" height="40" fill="#444"/>')
    cx = rep["achieved_camera_centre_mm"][0]
    out.append(f'<rect x="{cx-62}" y="{Y(gy+15)}" width="124" height="30" fill="#e8a33d" stroke="#000"/>')
    vc = rep.get("view_check", {})
    if vc.get("optical_axis_hits_platform_at"):
        ax, ay, _ = vc["optical_axis_hits_platform_at"]
        out.append(f'<line x1="{cx}" y1="{Y(gy)}" x2="{ax}" y2="{Y(ay)}" stroke="#e8a33d" stroke-width="2" stroke-dasharray="6,4"/>')
        out.append(f'<circle cx="{ax}" cy="{Y(ay)}" r="5" fill="#e8a33d"/>')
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
    tiles = step("tiles", build_tiles)
    step("cable_clip", build_cable_clip)
    robot_info = step("robot_references", build_robot_references)

    interference: dict = {"tolerance_mm3": 0.01, "camera_mount_variants": {}, "bench": None, "robot_reference_import": robot_info}
    bench_rep = None
    manifest_assembly = None
    if cr and all(blocks.values()):
        hole_x = PARTS["crossbar_segment_260"][1]["hole_x_local"][2]
        for p, ab in blocks.items():
            try:
                sc, rep = camera_mount_scene(p, cr, ab, origin=(0, 0, 0), crossbar_hole_x=hole_x)
                views = {"iso": (1, -1, 0.6), "side": (1, 0, 0), "front": (0, -1, 0)} if p == pitch else None
                sc.export(OUT / "step" / f"{sc.name}.step", views)
                rep["view_check_at_nominal_height"] = view_check((L["camera_gantry"]["nominal_camera_position_from_front_left"][0], L["camera_gantry"]["nominal_camera_position_from_front_left"][1], L["camera_gantry"]["nominal_camera_position_from_front_left"][2]), p)
                interference["camera_mount_variants"][f"{int(p)}deg"] = rep
                print(f"camera mount {p} deg: pairwise pass={rep['pairwise']['pass']} sweeps pass={rep['all_sweeps_pass']} pads={rep['pad_camera_contact_pass']} ws_visible={rep['view_check_at_nominal_height']['all_workspace_corners_visible']}")
            except Exception:  # noqa: BLE001
                errors[f"camera_mount_{p}"] = traceback.format_exc()
                print(errors[f"camera_mount_{p}"])
        try:
            if conn and foot and tiles:
                sc, bench_rep = bench_scene(cr, blocks[pitch], pitch, tubes, conn, foot, tiles)
                sc.export(OUT / "step" / "assembly_bench_full.step", {"iso": (1, -1, 0.7), "front": (0, -1, 0.05), "side": (1, 0, 0.05)})
                interference["bench"] = bench_rep
                print(f"bench: pairwise pass={bench_rep['pairwise']['pass']} ({bench_rep['pairwise']['pairs_checked']} pairs, {len(sc.instances)} instances) ws_visible={bench_rep['view_check']['all_workspace_corners_visible']}")
                manifest_assembly = {
                    "units": "mm",
                    "frame": "bench: origin = front-left-bottom corner of the platform at the desk front edge; X right, Y into the desk (away from operator), Z up; camera looks toward -Y/down",
                    "pose_convention": "solid = rotate(part, global X, rx) -> rotate(global Y, ry) -> rotate(global Z, rz), rotations about the part origin in degrees (right-hand rule), then translate by translation_mm",
                    "part_local_frames": "see cad/out/parts_manifest.json bbox_min; most parts: bottom face on z=0, centred in X/Y; tubes: axis-centred along X (y=z=0), x from -L/2 to +L/2+plug; pins: shaft along +Z from z=0, head on top; pegs: along +Z; nexarm_baseplate_official: centred in XY, bottom on z=0",
                    "status": "GEOMETRY ONLY; interference checks are geometric consistency only; nothing is print-fit, strength or hardware validated",
                    "layout_revision": L["robot_layout"]["layout_revision"],
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "instances": sc.instances,
                    "instance_count": len(sc.instances),
                    "achieved_dimensions": {k: bench_rep[k] for k in ("crossbar_axis_z", "achieved_camera_centre_mm", "camera_height_above_platform_top_mm", "nominal_camera_position_mm", "look_at_point_mm", "camera_mount_hole_x", "post_axes_x", "gantry_y", "crossbar_segments", "braces", "post_stack_z", "robot_bases_mm")},
                    "view_check": bench_rep["view_check"],
                    "unresolved_interfaces": bench_rep["unresolved_interfaces"],
                    "reference_only_instances": [i["instance"] for i in sc.instances if not i["printed"]],
                }
                (OUT / "assembly_manifest.json").write_text(json.dumps(manifest_assembly, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
                bench_layout_svg(bench_rep)
        except Exception:  # noqa: BLE001
            errors["bench"] = traceback.format_exc()
            print(errors["bench"])

    manifest = export_parts()
    mesh = mesh_checks(manifest)
    variants = list(interference["camera_mount_variants"].values())
    pairwise_pass = bool(bench_rep and bench_rep["pairwise"]["pass"]) and bool(variants) and all(v["pairwise"]["pass"] for v in variants)
    sweeps_pass = bool(variants) and all(v["all_sweeps_pass"] and v["pad_camera_contact_pass"] for v in variants) and bool(bench_rep and bench_rep["camera_mount_checks"]["all_sweeps_pass"])
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cadquery": cq.__version__,
        "seconds": round(time.perf_counter() - t0, 1),
        "status": "GEOMETRY ONLY - not print-fit validated, not load tested; interfaces marked pending_measurement are placeholders",
        "parts": len(manifest),
        "mesh_ok": sum(1 for v in mesh.values() if v.get("ok")),
        "mesh_failed": [k for k, v in mesh.items() if not v.get("ok")],
        "pairwise_interference_pass_all_scenes": pairwise_pass,
        "insertion_sweeps_and_pad_contact_pass_all_variants": sweeps_pass,
        "bench_instances": manifest_assembly["instance_count"] if manifest_assembly else 0,
        "workspace_visible_at_default_pitch": bench_rep["view_check"]["all_workspace_corners_visible"] if bench_rep else None,
        "build_errors": errors,
        "pending_measurement": [
            "ZED Mini real envelope, optical window bottom edge (front lip height), USB connector position/orientation/plug envelope, actual FOV mode",
            "robot baseplate hole pattern, clamp hardware, plate orientation; measured reach -> shared workspace",
            "desk fixing method for feet; lateral bracing of the gantry; platform height vs baseplate recess decision",
            "filament / nozzle actually available on the 12 H2D printers; all clearances depend on the coupon results",
        ],
    }
    interference["summary"] = {"pairwise_pass_all_scenes": pairwise_pass, "insertion_sweeps_and_pad_contact_pass_all_variants": sweeps_pass}
    (OUT / "parts_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "mesh_report.json").write_text(json.dumps({"summary": summary, "parts": mesh}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "interference_report.json").write_text(json.dumps(interference, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 1 if errors or summary["mesh_failed"] or not pairwise_pass or not sweeps_pass else 0


if __name__ == "__main__":
    sys.exit(main())
