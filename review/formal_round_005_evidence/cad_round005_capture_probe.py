"""Independent rigid geometry evidence, using only frozen Round 5 STEP files."""
import datetime,json,pathlib
import cadquery as cq
import numpy as np
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round005_snapshot'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
pm=read(S/'cad/out/parts_manifest.json');man=read(S/'cad/out/assembly_manifest.json');author=read(S/'cad/out/interference_report.json')
parts={n:cq.importers.importStep(str(S/m['step'])).val() for n,m in pm.items()}
insts={i['instance']:i for i in man['instances']}
solids={n:q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0] for n,i in insts.items()}
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'nominal rigid geometry only, no forces or elasticity inferred'}
raw=cq.Workplane('YZ').polyline([(0,-25),(60,-25),(60,-35)]).close().extrude(19,both=True).val()
groove=cq.Solid.makeCylinder(3.1,40,cq.Vector(-20,45,-36),cq.Vector(1,0,0))
w=parts['clamp_wedge']
rep['wedge']={'raw_volume_mm3':raw.Volume(),'exported_volume_mm3':w.Volume(),'symmetric_difference_mm3':raw.Volume()+w.Volume()-2*q.overlap(raw,w),'notch_tool_distance_mm':raw.distance(groove),'notch_tool_intersection_mm3':q.overlap(raw,groove),'actual_pin_distance_mm':solids['clamp_wedge_375'].distance(solids['pin_clamp_375'])}
# The union of every translated wedge for +X in [0,60] is exactly this extrusion.
sweep=cq.Workplane('YZ').polyline([(0,-25),(60,-25),(60,-35)]).close().extrude(98).val().translate((356,0,0))
vols={n:q.overlap(sweep,s) for n,s in solids.items() if n!='clamp_wedge_375'}
desk=cq.Solid.makeBox(900,600,25,cq.Vector(0,0,-25))
rep['wedge']['continuous_60mm_positive_x_exit']={'sweep_bbox':q.bbox(sweep),'all_other_instances':len(vols),'positive_intersections_mm3':{n:v for n,v in vols.items() if v>1e-5},'nominal_desk_intersection_mm3':q.overlap(sweep,desk),'end_bbox':q.bbox(solids['clamp_wedge_375'].translate((60,0,0))),'clamp_bbox':q.bbox(solids['desk_clamp_375'])}
rep['wedge']['declared_front_approach_samples']=[{'y_shift_mm':dy,'clamp_intersection_mm3':q.overlap(solids['clamp_wedge_375'].translate((0,dy,0)),solids['desk_clamp_375']),'desk_intersection_mm3':q.overlap(solids['clamp_wedge_375'].translate((0,dy,0)),desk)} for dy in [-60,-40,-20,-10,-1,0]]
rep['anchor_interface']={}
for side in ['L','R']:
    foot='foot_'+side;tile=next(n for n,i in insts.items() if i.get('serves')==foot)
    names=[foot]+[n for n in insts if n.startswith('pin_anchor_'+side+'_')]
    rows=[]
    for dz in [0,.1,1,5,10,18,20,30]:
        vs={n:q.overlap(solids[n].translate((0,0,dz)),solids[tile]) for n in names}
        rows.append({'z_shift_mm':dz,'intersection_mm3':vs})
    rep['anchor_interface'][side]={'tile':tile,'members':names,'samples':rows,'scope':'isolated foot-and-four-pin interface against its tile; does not assert freedom of the complete braced gantry'}
rep['snap_withdrawal_collision']={}
for r in author['bench']['retention']:
    if not r['snap']:continue
    n=r['instance'];i=insts[n];_,rot=q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm']);axis=rot@np.array([0.,0.,1.]);travel=r['engagement_beyond_exit_face']+.75
    moved=solids[n].translate(tuple(float(x) for x in axis*travel))
    collisions={st['part']:q.overlap(moved,solids[st['part']]) for st in r['stack']}
    rep['snap_withdrawal_collision'][n]={'withdrawal_mm':travel,'axis_tip_to_head':axis.tolist(),'collision_mm3':collisions,'rigid_barb_catches':any(v>1e-5 for v in collisions.values())}
(W/'cad_round005_capture_results.json').write_text(json.dumps(rep,indent=2),encoding='utf-8')
print(json.dumps({'wedge':rep['wedge'],'snap_count':len(rep['snap_withdrawal_collision']),'snap_catches':sum(x['rigid_barb_catches'] for x in rep['snap_withdrawal_collision'].values())},indent=2),flush=True)
