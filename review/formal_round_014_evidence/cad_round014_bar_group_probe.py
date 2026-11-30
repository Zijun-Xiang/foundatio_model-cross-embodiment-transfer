"""Follow the documented bar + top pad co-motion; check the pad which the author excludes from its bar sweep."""
import json,pathlib,time
import cadquery as cq
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round014_snapshot';O=S/'cad/camera_stand/out'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
ii={i['instance']:i for i in read(O/'assembly_manifest.json')['instances']};parts={};solids={}
for n,i in ii.items():
    if i['part'] not in parts:parts[i['part']]=cq.importers.importStep(str(S/i['step'])).val()
    solids[n]=q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0]
moving=['cam_retention_bar','cam_soft_pad_top'];skip=set(moving+['cam_pin_ear_left','cam_pin_ear_right','cam_usb_plug_envelope'])
blockers={k:v for k,v in solids.items() if k not in skip}
r={'scope':__doc__,'moving_parts':moving,'excluded_later_parts':sorted(skip-set(moving)),'sample_step_mm':.5,'travel_mm':160,'positive':[]}
for j in range(321):
    dx=j*.5
    for n in moving:
        moved=solids[n].translate((dx,0,0))
        for k,b in blockers.items():
            v=q.overlap(moved,b)
            if v>.01:r['positive'].append({'moving':n,'travel_mm':dx,'blocker':k,'overlap_mm3':v})
r['max_overlap_mm3']=max([x['overlap_mm3'] for x in r['positive']]+[0.])
r['blocker_pairs']=sorted({(x['moving'],x['blocker']) for x in r['positive']})
# An independent swept bounding box gives a continuous clear-path proof if empty.
r['conservative_pad_sweep']={}
n='cam_soft_pad_top';i=ii[n];b=parts[i['part']].BoundingBox()
sweep=cq.Solid.makeBox(b.xlen+160,b.ylen,b.zlen,cq.Vector(b.xmin,b.ymin,b.zmin));sweep=q.rigid(sweep,i['rotation_deg_xyz'],i['translation_mm'])[0]
r['conservative_pad_sweep']={k:v for k,s in blockers.items() if (v:=q.overlap(sweep,s))>.01}
(W/'cad_round014_bar_group_results.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'hits':len(r['positive']),'max_overlap_mm3':r['max_overlap_mm3'],'blocker_pairs':r['blocker_pairs'],'first_hits':r['positive'][:3],'conservative_pad_sweep':r['conservative_pad_sweep']},indent=2))
