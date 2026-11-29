"""Parametric CAD generator (CadQuery) for the NexArm / ZED Mini bench.

Reads  cad/design_parameters.json (layout-level) and cad/detail_parameters.json (part-level).
Writes cad/out/stl/*.stl, cad/out/step/*.step, cad/out/drawings/*.svg, cad/out/mesh_report.json,
       cad/out/parts_manifest.json

Status of every output: GEOMETRY ONLY. Parts whose interface is marked pending_measurement are
placeholders. No part is print-fit validated, load tested or hardware-fit until the release
checklist in design_parameters.json["release_requires"] is satisfied on real hardware.

Run:  .venv-cad\\Scripts\\python.exe cad\\build_cad.py
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import cadquery as cq
from cadquery import exporters

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad"
OUT = CAD / "out"
for sub in ("stl", "step", "drawings"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

L = json.loads((CAD / "design_parameters.json").read_text(encoding="utf-8"))
D = json.loads((CAD / "detail_parameters.json").read_text(encoding="utf-8"))
C = D["default_clearance"]

PARTS: dict[str, tuple[cq.Workplane, dict]] = {}


def add(name: str, wp: cq.Workplane, **meta) -> None:
    PARTS[name] = (wp, meta)


def box(x, y, z, cz=False):
    """Box centred in X/Y, bottom at z=0 unless cz (centred in Z too)."""
    return cq.Workplane("XY").box(x, y, z, centered=(True, True, cz))


# ----------------------------------------------------------------------------- primitives
def trapezoid_prism(root_w: float, tip_w: float, h: float, length: float, clearance: float = 0.0) -> cq.Workplane:
    """Dovetail cross-section in the YZ plane extruded along X (centred). Root face at z=0, tip at z=-h.

    With clearance>0 the section is enlarged on every side (female cavity)."""
    rw, tw, hh = root_w + 2 * clearance, tip_w + 2 * clearance, h + clearance
    # local coords of the YZ workplane: (x_local, y_local) = (Y, Z)
    pts = [(-rw / 2, 0), (rw / 2, 0), (tw / 2, -hh), (-tw / 2, -hh)]
    return cq.Workplane("YZ").polyline(pts).close().extrude(length / 2, both=True)


def cyl_z(d: float, h: float, x=0.0, y=0.0, z0=0.0) -> cq.Workplane:
    return cq.Workplane("XY").circle(d / 2).extrude(h).translate((x, y, z0))


def cyl_y(d: float, length: float, x=0.0, z=0.0, y0=None) -> cq.Workplane:
    y0 = -length / 2 if y0 is None else y0
    return cq.Workplane("XZ").circle(d / 2).extrude(-length).translate((x, y0, z))


def notches(wp: cq.Workplane, n: int, x_len: float, y_pos: float, z_top: float, size: float) -> cq.Workplane:
    """Cut n small cubes along the +Y top edge as a clearance code (n = clearance*10)."""
    for i in range(n):
        x = -x_len / 2 + size * 2 + i * size * 2.5
        wp = wp.cut(box(size, size * 2, size * 2, cz=True).translate((x, y_pos, z_top)))
    return wp


# ----------------------------------------------------------------------------- coupons
def build_coupons() -> None:
    cp = D["coupons"]
    dv = D["dovetail"]
    pin = D["pin"]
    ln = cp["coupon_length"]
    nz = cp["notch_mm"]
    # dovetail male: plate 40 x 30 x 4 with rail hanging below (rail root at z=0, plate above)
    plate = box(ln, 30, 4)
    rail = trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], ln)
    add("coupon_dovetail_male", plate.union(rail), group="coupon", clearance=0.0, note="one male, mate with each female coupon")
    for c in cp["dovetail_clearances"]:
        blk = box(ln, 36, dv["height"] + 8)
        cav = trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], ln + 2, clearance=c).translate((0, 0, dv["height"] + 8))
        blk = blk.cut(cav)
        blk = notches(blk, round(c * 10), ln, 18, dv["height"] + 8, nz)
        add(f"coupon_dovetail_female_c{c:.1f}", blk, group="coupon", clearance=c)
    # pin + hole coupons
    pin_wp = cyl_z(pin["diameter"], pin["length"]).union(cyl_z(pin["head_diameter"], pin["head_height"], z0=pin["length"]))
    add("coupon_pin", pin_wp, group="coupon", clearance=0.0, note="print several; also used as the real retaining pin")
    for c in cp["pin_hole_clearances"]:
        pl = box(20, 20, 6).cut(cyl_z(pin["diameter"] + 2 * c, 10, z0=-1))
        pl = notches(pl, round(c * 10), 20, 10, 6, nz)
        add(f"coupon_pin_hole_c{c:.1f}", pl, group="coupon", clearance=c)
    # square key (tube plug) coupons: socket is the crossbar inner size, plugs vary
    inner = D["crossbar"]["outer"] - 2 * D["crossbar"]["wall"]
    sock = box(inner + 10, inner + 10, 22).cut(box(inner, inner, 22).translate((0, 0, 2)))
    add("coupon_square_socket", sock, group="coupon", clearance=0.0, note="inner = crossbar cavity")
    for c in cp["square_key_clearances"]:
        k = inner - 2 * c
        plug = box(k, k, 20).union(box(inner + 10, inner + 10, 3).translate((0, 0, 20)))
        plug = notches(plug, round(c * 10), inner + 10, (inner + 10) / 2, 23, nz)
        add(f"coupon_square_plug_c{c:.1f}", plug, group="coupon", clearance=c)


# ----------------------------------------------------------------------------- ZED cradle set
def build_cradle() -> dict:
    z = D["zed_cradle"]
    Lc, Dc, Hc = z["camera_envelope_LxDxH"]
    w, f, rw = z["wall"], z["floor"], z["rear_wall"]
    pad = z["contact_pad_thickness"]
    bar = z["retention_bar"]
    ear = z["bar_ear"]
    pin = D["pin"]
    dv = D["dovetail"]
    cav_L, cav_D, cav_H = Lc + 2 * C, Dc + 2 * C, Hc + 2 * C
    body_L = cav_L + 2 * w
    body_D = cav_D + rw           # rear wall only; front open
    bar_z0 = f + pad + cav_H + pad  # bottom of bar slot
    body_H = bar_z0 + bar["thickness"] + C + w
    body = box(body_L, body_D, body_H)
    # camera cavity, open at the front (-Y) and top
    cavity = box(cav_L, cav_D + 20, cav_H + 40).translate((0, -10, f + pad))
    body = body.cut(cavity.translate((0, -(body_D / 2) + cav_D / 2, 0)))
    # front lip (below optical windows, pending measurement)
    if z["front_lip_height"] > 0:
        lip = box(cav_L, 4, f + pad + z["front_lip_height"]).translate((0, -body_D / 2 + 2, 0))
        body = body.union(lip)
    # retention bar slot through both side walls at the top (slides along X)
    slot = box(body_L + 2, bar["width"] + 2 * C, bar["thickness"] + 2 * C).translate((0, 0, bar_z0 + bar["thickness"] / 2 + C))
    body = body.cut(slot)
    # ears outside the side walls to support the bar overhang + vertical pin hole
    for sx in (-1, 1):
        e = box(ear["width_x"], ear["depth_y"], bar_z0).translate((sx * (body_L / 2 + ear["width_x"] / 2), 0, 0))
        body = body.union(e)
        body = body.cut(cyl_z(pin["diameter"] + 2 * C, bar_z0 + 1, x=sx * (body_L / 2 + ear["width_x"] / 2), z0=-0.5))
    # USB keep-out window in the +X side wall (pending measurement)
    kx = 1 if z["usb_keepout"]["side"] == "+X" else -1
    win = box(w + ear["width_x"] + 2, z["usb_keepout"]["width_y"], z["usb_keepout"]["height_z"] + 50).translate(
        (kx * (body_L / 2 + ear["width_x"] / 2 - 1), 0, f + pad + (Hc - z["usb_keepout"]["height_z"]) / 2 + 25)
    )
    body = body.cut(win)
    # dovetail rail under the floor (root at z=0, hangs to -h) + vertical lock-pin hole
    rail = trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], dv["rail_length"])
    body = body.union(rail)
    body = body.cut(cyl_z(pin["diameter"] + 2 * C, dv["height"] + f * 0.5, z0=-dv["height"] - 0.1))
    add("zed_cradle", body, group="zed", note="cavity from NOMINAL envelope + default clearance; pending_measurement", envelope=[Lc, Dc, Hc])

    bar_len = body_L + 2 * ear["width_x"]
    bar_wp = box(bar_len, bar["width"], bar["thickness"])
    for sx in (-1, 1):
        bar_wp = bar_wp.cut(cyl_z(pin["diameter"] + 2 * C, bar["thickness"] + 2, x=sx * (body_L / 2 + ear["width_x"] / 2), z0=-1))
    add("zed_retention_bar", bar_wp, group="zed", note="slides through side-wall slots; pinned at both ears")
    add("retaining_pin", cyl_z(pin["diameter"], pin["length"]).union(cyl_z(pin["head_diameter"], pin["head_height"], z0=pin["length"])), group="zed")
    return {"body_L": body_L, "body_D": body_D, "body_H": body_H, "bar_z0": bar_z0, "bar_len": bar_len}


# ----------------------------------------------------------------------------- angle block
def build_angle_block(pitch: float) -> dict:
    a = D["angle_block"]
    dv = D["dovetail"]
    pin = D["pin"]
    cb = D["crossbar"]
    sx, sy = a["size_x"], a["size_y"]
    t = math.tan(math.radians(pitch))
    # height of the tilted plane at the block centre
    zc = a["saddle_depth"] + a["min_material_under_slot"] + dv["height"] + C + (sy / 2) * t + 2
    sz = zc + (sy / 2) * t + 1
    blk = box(sx, sy, sz)
    cutter = box(3 * sx, 3 * sy, 2 * sz).rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, 0, zc))
    blk = blk.cut(cutter)
    cav = trapezoid_prism(dv["root_width"], dv["tip_width"], dv["height"], sx + 4, clearance=C)
    cav = cav.rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, 0, zc))
    blk = blk.cut(cav)
    # lock-pin hole normal to the tilted face through the slot floor
    hole = cyl_z(pin["diameter"] + 2 * C, dv["height"] + 12, z0=-dv["height"] - 10).rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, 0, zc))
    blk = blk.cut(hole)
    # saddle for the crossbar along X + cross pin hole along Y
    ch = cb["outer"] + 2 * C
    blk = blk.cut(box(sx + 2, ch, a["saddle_depth"]).translate((0, 0, 0)))
    blk = blk.cut(cyl_y(pin["diameter"] + 2 * C, sy + 2, z=a["saddle_depth"] / 2))
    add(f"angle_block_{int(pitch)}deg", blk, group="gantry", pitch_deg=pitch, zc=zc, size=[sx, sy, sz])
    return {"zc": zc, "sz": sz}


# ----------------------------------------------------------------------------- tubes, foot, brace
def build_tube(name: str, p: dict, group: str) -> None:
    o, w, ln, pl = p["outer"], p["wall"], p["segment_length"], p["plug_length"]
    inner = o - 2 * w
    # hollow tube, open at the -X (socket) end, closed by a 5 mm cap at the +X end so the plug fuses to solid material
    cap = 5
    tube = box(ln, o, o, cz=True).cut(box(ln - cap + 1, inner, inner, cz=True).translate((-(cap + 1) / 2, 0, 0)))
    # the tube axis is X; plug at +X end
    k = inner - 2 * C
    plug = box(pl, k, k, cz=True).translate((ln / 2 + pl / 2, 0, 0))
    tube = tube.union(plug)
    pin_d = D["pin"]["diameter"] + 2 * C
    # pin holes along Y: 10 mm from each end of the tube, 10 mm from plug end, and a pattern every hole_pitch
    xs = {-ln / 2 + 10, ln / 2 - 10, ln / 2 + pl - 10}
    x = -ln / 2 + p["hole_pitch"]
    while x < ln / 2 - 15:
        xs.add(round(x, 3))
        x += p["hole_pitch"]
    for xh in sorted(xs):
        tube = tube.cut(cyl_y(pin_d, o + 2, x=xh, z=0))
    add(name, tube.translate((0, 0, o / 2)), group=group, length=ln, outer=o, wall=w, plug=pl)


def build_foot() -> None:
    fp = D["foot"]
    po = D["post"]["outer"]
    px, py, pz = fp["plate"]
    plate = box(px, py, pz)
    boss = box(fp["boss"], fp["boss"], fp["boss_height"]).translate((0, 0, pz))
    foot = plate.union(boss)
    foot = foot.cut(box(po + 2 * C, po + 2 * C, fp["socket_depth"]).translate((0, 0, pz + fp["boss_height"] - fp["socket_depth"])))
    foot = foot.cut(cyl_y(D["pin"]["diameter"] + 2 * C, fp["boss"] + 2, z=pz + fp["boss_height"] - 10))
    for sx in (-1, 1):
        for sy in (-1, 1):
            foot = foot.cut(cyl_z(fp["clamp_hole_diameter"], pz + 2, x=sx * (px / 2 - 12), y=sy * (py / 2 - 12), z0=-1))
    add("foot", foot, group="gantry", note=fp["note"])


def build_brace() -> None:
    b = D["brace"]
    bar = box(b["length"], b["width"], b["thickness"])
    for sx in (-1, 1):
        bar = bar.cut(cyl_z(b["hole_diameter"], b["thickness"] + 2, x=sx * (b["length"] / 2 - 12), z0=-1))
    add("brace", bar, group="gantry", note="diagonal; pinned to post and foot/crossbar ears (ears pending)")


# ----------------------------------------------------------------------------- tiles
def tile_body(top_plate: float, solid: bool = False) -> cq.Workplane:
    t = D["tile"]
    s, h, w, rib = t["size"], t["height"], t["wall"], t["rib"]
    body = box(s, s, h)
    if not solid:
        pocket = (s - 2 * w - rib) / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                off = (pocket + rib) / 2
                body = body.cut(box(pocket, pocket, h - top_plate).translate((sx * off, sy * off, -0.01)))
    return body


def add_keys(body: cq.Workplane) -> cq.Workplane:
    t = D["tile"]
    s, h = t["size"], t["height"]
    k = t["key"]
    pin_d = D["pin"]["diameter"] + 2 * C
    zc = h / 2
    for off in (-k["offset"], k["offset"]):
        # male keys on +X and +Y faces
        body = body.union(box(k["protrusion"], k["length"], k["height"], cz=True).translate((s / 2 + k["protrusion"] / 2, off, zc)))
        body = body.union(box(k["length"], k["protrusion"], k["height"], cz=True).translate((off, s / 2 + k["protrusion"] / 2, zc)))
        # female slots on -X and -Y faces
        body = body.cut(box(k["protrusion"] + C, k["length"] + 2 * C, k["height"] + 2 * C, cz=True).translate((-s / 2 + (k["protrusion"] + C) / 2 - 0.01, off, zc)))
        body = body.cut(box(k["length"] + 2 * C, k["protrusion"] + C, k["height"] + 2 * C, cz=True).translate((off, -s / 2 + (k["protrusion"] + C) / 2 - 0.01, zc)))
        # vertical lock-pin holes: through each key and through each slot region
        body = body.cut(cyl_z(pin_d, h + 2, x=s / 2 + k["protrusion"] / 2, y=off, z0=-1))
        body = body.cut(cyl_z(pin_d, h + 2, x=off, y=s / 2 + k["protrusion"] / 2, z0=-1))
        body = body.cut(cyl_z(pin_d, h + 2, x=-s / 2 + k["protrusion"] / 2, y=off, z0=-1))
        body = body.cut(cyl_z(pin_d, h + 2, x=off, y=-s / 2 + k["protrusion"] / 2, z0=-1))
    return body


def build_tiles() -> None:
    t = D["tile"]
    add("platform_tile", add_keys(tile_body(t["top_plate"])), group="platform", size=t["size"], note="ribbed underside; every tile rests on the desk")
    add("base_adapter_placeholder", add_keys(tile_body(D["base_adapter"]["top_plate"])), group="platform", note=D["base_adapter"]["note"])


def build_cable_clip() -> None:
    cc = D["cable_clip"]
    cb = D["crossbar"]
    pin_d = D["pin"]["diameter"] + 2 * C
    ch = cb["outer"] + 2 * C
    w = cc["wall"]
    saddle_h = cb["outer"] / 2
    body = box(cc["length_x"], ch + 2 * w, saddle_h + w)
    body = body.cut(box(cc["length_x"] + 2, ch, saddle_h).translate((0, 0, -0.01)))
    loop_h = cc["cable_diameter"] + 2 * w
    loop = box(cc["length_x"], loop_h, loop_h).translate((0, 0, saddle_h + w - 0.01))  # box() bottom is at z=0
    loop = loop.cut(box(cc["length_x"] + 2, cc["cable_diameter"] + 2 * C, cc["cable_diameter"] + 2 * C, cz=True).translate((0, 0, saddle_h + w + loop_h / 2)))
    # slit from the cable channel up through the top wall only, so the cable can be pushed in (loop stays one body)
    loop = loop.cut(box(cc["length_x"] + 2, 2.5, loop_h / 2).translate((0, 0, saddle_h + w + loop_h * 0.75)))
    body = body.union(loop)
    body = body.cut(cyl_y(pin_d, ch + 2 * w + 2, z=saddle_h / 2))
    add("cable_clip", body, group="gantry", note="strain relief on crossbar; pinned to crossbar hole pattern")


# ----------------------------------------------------------------------------- export + checks
def export_all() -> dict:
    manifest = {}
    for name, (wp, meta) in PARTS.items():
        rec = dict(meta)
        try:
            stl = OUT / "stl" / f"{name}.stl"
            step = OUT / "step" / f"{name}.step"
            exporters.export(wp, str(stl), tolerance=0.01, angularTolerance=0.1)
            exporters.export(wp, str(step))
            bb = wp.val().BoundingBox()
            rec.update({"stl": str(stl.relative_to(ROOT)), "step": str(step.relative_to(ROOT)), "bbox_mm": [round(bb.xlen, 2), round(bb.ylen, 2), round(bb.zlen, 2)], "cad_volume_mm3": round(wp.val().Volume(), 1), "exported": True})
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
        report[name] = {
            "watertight": bool(m.is_watertight),
            "winding_consistent": bool(m.is_winding_consistent),
            "volume_positive": vol > 0,
            "volume_mm3": round(vol, 1),
            "volume_matches_cad_within_1pct": abs(vol - cad_vol) <= 0.01 * max(cad_vol, 1),
            "extents_mm": ext,
            "within_part_limit": within,
            "faces": int(len(m.faces)),
            "bodies": int(len(m.split(only_watertight=False))),
            "ok": bool(m.is_watertight and m.is_winding_consistent and vol > 0 and within),
        }
    return report


def assemblies(cr: dict, ab: dict, pitch: float) -> None:
    """Gantry-camera sub-assembly and 2x2 tile assembly as STEP + SVG projections."""
    # the angle block saddle (depth saddle_depth) straddles the top of the crossbar, so the block origin sits at
    # z = crossbar_outer - saddle_depth and the tilted face is at z0 + zc
    cb = D["crossbar"]["outer"] - D["angle_block"]["saddle_depth"]
    assy = cq.Assembly(name="camera_mount")
    assy.add(PARTS["crossbar_segment"][0], name="crossbar", color=cq.Color(0.6, 0.6, 0.65))
    blk = PARTS[f"angle_block_{int(pitch)}deg"][0].translate((0, 0, cb))
    assy.add(blk, name="angle_block", color=cq.Color(0.2, 0.5, 0.8))
    cradle = PARTS["zed_cradle"][0].rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, 0, cb + ab["zc"]))
    assy.add(cradle, name="cradle", color=cq.Color(0.9, 0.5, 0.2))
    bar = PARTS["zed_retention_bar"][0].translate((0, 0, cr["bar_z0"] + C)).rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, 0, cb + ab["zc"]))
    assy.add(bar, name="retention_bar", color=cq.Color(0.3, 0.7, 0.3))
    cam = box(*D["zed_cradle"]["camera_envelope_LxDxH"]).translate((0, -(cr["body_D"] / 2) + (D["zed_cradle"]["camera_envelope_LxDxH"][1] + 2 * C) / 2, D["zed_cradle"]["floor"] + D["zed_cradle"]["contact_pad_thickness"] + C))
    cam = cam.rotate((0, 0, 0), (1, 0, 0), pitch).translate((0, 0, cb + ab["zc"]))
    assy.add(cam, name="camera_envelope_nominal", color=cq.Color(0.1, 0.1, 0.1, 0.5))
    assy.save(str(OUT / "step" / "assembly_camera_mount.step"))
    comp = assy.toCompound()
    for view, d in {"iso": (1, -1, 0.6), "side": (1, 0, 0), "front": (0, -1, 0)}.items():
        exporters.export(comp, str(OUT / "drawings" / f"assembly_camera_mount_{view}.svg"), opt={"projectionDir": d, "width": 900, "height": 600, "showAxes": True, "marginLeft": 20, "marginTop": 20})

    s = D["tile"]["size"]
    ta = cq.Assembly(name="tiles_2x2")
    for i in range(2):
        for j in range(2):
            ta.add(PARTS["platform_tile"][0].translate((i * s, j * s, 0)), name=f"tile_{i}{j}", color=cq.Color(0.7, 0.7, 0.4))
    ta.save(str(OUT / "step" / "assembly_tiles_2x2.step"))
    exporters.export(ta.toCompound(), str(OUT / "drawings" / "assembly_tiles_2x2_iso.svg"), opt={"projectionDir": (1, -1, 0.8), "width": 900, "height": 600, "showAxes": True})


def bench_layout_svg() -> None:
    """2D top view of the bench from design_parameters.json (pure SVG, mm = 1 user unit)."""
    b = L["bench"]
    r = L["robot_layout"]
    g = L["camera_gantry"]
    W, Dp, tile = b["width"], b["depth"], b["nominal_tile"]
    sc = 1.0
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*sc+120}" height="{Dp*sc+140}" viewBox="-60 -80 {W*sc+120} {Dp*sc+140}" font-family="sans-serif" font-size="14">']
    out.append(f'<text x="0" y="-55" font-size="18">Bench top view, origin = operator-side front-left corner (mm). DESIGN LAYOUT ONLY - no load rating.</text>')
    out.append(f'<text x="0" y="-32">platform {W} x {Dp} x {b["nominal_height"]}; tiles {tile}; gantry width {g["nominal_width"]}, camera height {g["nominal_height_above_platform"]} (starting values)</text>')
    # y axis: operator at bottom (y=0 at bottom of drawing)
    def Y(y):
        return (Dp - y) * sc
    for i in range(b["tiles_x"]):
        for j in range(b["tiles_y"]):
            out.append(f'<rect x="{i*tile*sc}" y="{Y((j+1)*tile)}" width="{tile*sc}" height="{tile*sc}" fill="#f3f0e6" stroke="#888"/>')
    for name, (cx, cy) in (("left", r["left_base_center_from_front_left"]), ("right", r["right_base_center_from_front_left"])):
        a = r["base_adapter_outer_size"][0]
        out.append(f'<rect x="{(cx-a/2)*sc}" y="{Y(cy+a/2)}" width="{a*sc}" height="{a*sc}" fill="#cfe3f7" stroke="#2a6ebb" stroke-width="2"/>')
        out.append(f'<circle cx="{cx*sc}" cy="{Y(cy)}" r="6" fill="#2a6ebb"/>')
        out.append(f'<text x="{(cx-40)*sc}" y="{Y(cy)-14}">{name} base ({cx},{cy})</text>')
        out.append(f'<text x="{(cx-62)*sc}" y="{Y(cy)+24}" font-size="11">hole pattern: pending measurement</text>')
    cx, cy, cz = g["nominal_camera_position_from_front_left"]
    gw = g["nominal_width"]
    out.append(f'<line x1="{(cx-gw/2)*sc}" y1="{Y(cy)}" x2="{(cx+gw/2)*sc}" y2="{Y(cy)}" stroke="#444" stroke-width="6"/>')
    for px in (cx - gw / 2, cx + gw / 2):
        out.append(f'<rect x="{(px-20)*sc}" y="{Y(cy+20)}" width="40" height="40" fill="#444"/>')
    out.append(f'<rect x="{(cx-62)*sc}" y="{Y(cy+15)}" width="124" height="30" fill="#e8a33d" stroke="#000"/>')
    out.append(f'<text x="{(cx-60)*sc}" y="{Y(cy)-28}">ZED Mini cradle @ z={cz} (looks toward operator, pitch {D["angle_block"]["default_pitch_deg"]} deg)</text>')
    out.append(f'<text x="0" y="{Dp*sc+30}">operator side (y = 0)</text>')
    out.append("</svg>")
    (OUT / "drawings" / "bench_layout_top.svg").write_text("\n".join(out), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    errors = {}
    pitch = D["angle_block"]["default_pitch_deg"]
    steps = [
        ("coupons", build_coupons),
        ("cradle", build_cradle),
        ("angle_blocks", lambda: [build_angle_block(p) for p in D["angle_block"]["pitch_deg_options"]]),
        ("crossbar", lambda: build_tube("crossbar_segment", D["crossbar"], "gantry")),
        ("post", lambda: build_tube("post_segment", D["post"], "gantry")),
        ("foot", build_foot),
        ("brace", build_brace),
        ("tiles", build_tiles),
        ("cable_clip", build_cable_clip),
    ]
    results = {}
    for name, fn in steps:
        try:
            results[name] = fn()
            print(f"built {name}")
        except Exception:  # noqa: BLE001
            errors[name] = traceback.format_exc()
            print(f"FAILED {name}\n{errors[name]}")
    manifest = export_all()
    try:
        cr = results.get("cradle") or {}
        ab = [r for r in (results.get("angle_blocks") or []) if r][D["angle_block"]["pitch_deg_options"].index(pitch)]
        assemblies(cr, ab, pitch)
        print("assemblies exported")
    except Exception:  # noqa: BLE001
        errors["assemblies"] = traceback.format_exc()
        print(f"FAILED assemblies\n{errors['assemblies']}")
    try:
        bench_layout_svg()
    except Exception:  # noqa: BLE001
        errors["bench_layout_svg"] = traceback.format_exc()
    mesh = mesh_checks(manifest)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cadquery": cq.__version__,
        "seconds": round(time.perf_counter() - t0, 1),
        "status": "GEOMETRY ONLY - not print-fit validated, not load tested, interfaces marked pending_measurement are placeholders",
        "parts": len(manifest),
        "mesh_ok": sum(1 for v in mesh.values() if v.get("ok")),
        "mesh_failed": [k for k, v in mesh.items() if not v.get("ok")],
        "build_errors": errors,
        "pending_measurement": [
            "ZED Mini real envelope, optical window bottom edge, USB connector position/orientation",
            "robot base bolt pattern (base_adapter_placeholder has no holes)",
            "desk fixing method for feet",
            "filament / nozzle actually available on the 12 H2D printers",
        ],
    }
    (OUT / "parts_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "mesh_report.json").write_text(json.dumps({"summary": summary, "parts": mesh}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 1 if errors or summary["mesh_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
