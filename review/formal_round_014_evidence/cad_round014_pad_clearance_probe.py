"""Geometric-only additional top-pad compression requirement, no material simulation."""
import json,pathlib
import cadquery as cq
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round014_snapshot';O=S/'cad/camera_stand/out'
man=json.loads((O/'assembly_manifest.json').read_text(encoding='utf-8'));ii={i['instance']:i for i in man['instances']}
pad_i=ii['cam_soft_pad_top'];cr_i=ii['cam_cradle']
pad=cq.importers.importStep(str(S/pad_i['step'])).val();cr=cq.importers.importStep(str(S/cr_i['step'])).val();cr=q.rigid(cr,cr_i['rotation_deg_xyz'],cr_i['translation_mm'])[0];b=pad.BoundingBox()
def overlap(delta):
    # Raise only the lower face; the upper face remains registered in the bar pocket.
    # This is a clearance envelope, NOT a volume-preserving TPU model.
    sweep=cq.Solid.makeBox(b.xlen+160,b.ylen,b.zlen-delta,cq.Vector(b.xmin,b.ymin,b.zmin+delta))
    return q.overlap(q.rigid(sweep,pad_i['rotation_deg_xyz'],pad_i['translation_mm'])[0],cr)
rows={str(v):overlap(v) for v in [0.,.25,.5,.75,.89,.9,.91,1.,1.2]}
lo,hi=0.,b.zlen-1e-6
for _ in range(36):
    mid=(lo+hi)/2
    if overlap(mid)>1e-6:lo=mid
    else:hi=mid
r={'scope':__doc__,'installed_pad_thickness_mm':b.zlen,'free_pad_thickness_mm':2.5,'documented_free_to_installed_compression_mm':.5,'additional_lower_face_raise_clearance_threshold_mm':hi,'remaining_thickness_at_threshold_mm':b.zlen-hi,'total_free_to_clearance_reduction_mm':2.5-(b.zlen-hi),'overlap_by_extra_lower_face_raise_mm':rows,'caveat':'Solid clipping keeps the pad top registered but discards volume; real TPU bulging/force/friction/release are unverified. This estimates the missing geometric clearance, not a safe compression design.'}
(W/'cad_round014_pad_clearance_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(r,indent=2))
