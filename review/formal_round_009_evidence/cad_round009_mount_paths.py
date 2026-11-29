"""Conservative mount envelopes against NEW stand components; no main scene edits."""
import json,pathlib
import cadquery as cq
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round009_snapshot';O=S/'cad/camera_stand/out'
man=json.loads((O/'assembly_manifest.json').read_text(encoding='utf-8'))
ii={x['instance']:x for x in man['instances']};parts={};solids={}
for n,i in ii.items():
    if i['part'] not in parts:parts[i['part']]=cq.importers.importStep(str(S/i['step'])).val()
    solids[n]=q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0]
new={n:s for n,s in solids.items() if not n.startswith('cam_')}
R={'scope':'Conservative swept boxes of camera subassemblies vs new stand/clamp/post/T-head/clip. Zero intersection proves those parts do not obstruct this nominal straight path. Not a flexible pad/hand/tool-access simulation.'}
for n,travel in [('cam_cradle',160),('cam_retention_bar',160),('cam_usb_plug_envelope',100)]:
    i=ii[n];b=parts[i['part']].BoundingBox()
    envelope=cq.Solid.makeBox(b.xlen+travel,b.ylen,b.zlen,cq.Vector(b.xmin,b.ymin,b.zmin))
    world=q.rigid(envelope,i['rotation_deg_xyz'],i['translation_mm'])[0]
    hits={k:q.overlap(world,s) for k,s in new.items() if not (n!='cam_usb_plug_envelope' and k in ['cable_clip','pin_cable_clip'])}
    R[n]={'axis':'part +X == global +X','travel_mm':travel,'positive':{k:v for k,v in hits.items() if v>.01},'max_intersection_mm3':max(hits.values()),'checked':len(hits)}
# Nominal top-head and saddle approach from above, checked in actual exported
# solids at 0.5 mm increments (finite sampling, not a continuous proof).
seq=json.loads((O/'assembly_sequence.json').read_text(encoding='utf-8'))['steps'];stage={n:r['step'] for r in seq for n in r['instances']}
for n in ['t_head','cam_angle_block_75deg']:
    blockers={k:v for k,v in solids.items() if stage[k]<stage[n]}
    hits=[]
    for step in range(101):
        dz=step*.5;shape=solids[n].translate((0,0,dz))
        for k,b in blockers.items():
            v=q.overlap(shape,b)
            if v>.01:hits.append({'dz':dz,'part':k,'volume_mm3':v})
    R[n]={'sampled_upward_approach_mm':[0,50],'step_mm':.5,'checked_per_step':len(blockers),'positive':hits}
(W/'cad_round009_mount_paths.json').write_text(json.dumps(R,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps(R,indent=2))
