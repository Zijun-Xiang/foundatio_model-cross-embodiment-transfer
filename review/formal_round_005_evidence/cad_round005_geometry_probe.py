"""Independent checks of published Round 5 solids/poses, without author skip pairs."""
import datetime,json,math,pathlib,time
import cadquery as cq
import numpy as np
import trimesh
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round005_snapshot';OUT=W/'cad_round005_geometry_results.json'
report={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'exceptions_are_failures':True}
def save():OUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
t0=time.perf_counter();man=read(S/'cad/out/assembly_manifest.json');pm=read(S/'cad/out/parts_manifest.json');D=read(S/'cad/detail_parameters.json')
parts={};checks={}
for n,meta in pm.items():
    s=cq.importers.importStep(str(S/meta['step'])).val();parts[n]=s
    m=trimesh.load(S/meta['stl'],force='mesh');v=float(s.Volume());err=abs(float(m.volume)-v)/max(1,v)
    row={'valid_step':s.isValid(),'step_solids':len(s.Solids()),'step_volume_mm3':v,'mesh_volume_mm3':float(m.volume),'volume_relative_error':err,'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'mesh_bodies':len(m.split(only_watertight=False)),'extents_mm':m.extents.tolist(),'printed':meta.get('printed',True)}
    row['pass']=bool(row['valid_step'] and row['step_solids']==1 and row['watertight'] and row['winding_consistent'] and row['mesh_bodies']==1 and m.volume>0 and err<=.01 and (not row['printed'] or max(m.extents)<=280.00001))
    checks[n]=row
report['parts']=checks;save();print('parts',sum(x['pass'] for x in checks.values()),len(checks),flush=True)
solids={i['instance']:q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0] for i in man['instances']}
report['manifest_pairwise']=q.pairwise(solids);save();print('manifest',report['manifest_pairwise']['pass'],report['manifest_pairwise']['pairs'],flush=True)
exported=cq.importers.importStep(str(S/'cad/out/step/assembly_bench_full.step')).val().Solids();unmatched=set(range(len(exported)));mapping={};full={}
for name,s in solids.items():
    dist,j=min((float((s.Center()-exported[j].Center()).Length),j) for j in unmatched);unmatched.remove(j);dest=exported[j]
    mapping[name]={'step_solid_index':j,'centre_delta_mm':dist,'bbox_max_delta_mm':max(abs(a-b) for a,b in zip(q.bbox(s),q.bbox(dest))),'volume_delta_mm3':float(s.Volume()-dest.Volume())};full[name]=dest
report['step_correspondence']={'solids':len(exported),'unmatched':list(unmatched),'instances':mapping}
report['bench_step_pairwise']=q.pairwise(full);save();print('STEP',report['bench_step_pairwise']['pass'],report['bench_step_pairwise']['pairs'],flush=True)
report['variant_pairwise']={}
for a in [20,30,40,50,65,70,75]:
    sh=cq.importers.importStep(str(S/f'cad/out/step/assembly_camera_mount_{a}deg.step')).val()
    report['variant_pairwise'][str(a)]=q.pairwise({str(j):s for j,s in enumerate(sh.Solids())})
save();print('variants',all(x['pass'] for x in report['variant_pairwise'].values()),flush=True)
official=cq.importers.importStep(str(S/'references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp')).val();bb=official.BoundingBox()
aligned=official.translate((-(bb.xmin+bb.xmax)/2,-(bb.ymin+bb.ymax)/2,-bb.zmin));pb=parts['nexarm_baseplate_official']
report['official_baseplate']={'bbox_mm':[bb.xlen,bb.ylen,bb.zlen],'symmetric_difference_mm3':aligned.Volume()+pb.Volume()-2*q.overlap(aligned,pb)}
cutouts=[i['instance'] for i in man['instances'] if 'cutout' in i['part']]
report['keepout_boxes']={}
for side,cx in [('L',150),('R',750)]:
    env=cq.Solid.makeBox(180,120,30,cq.Vector(cx-90,15,0))
    report['keepout_boxes'][side]={n:{'distance_mm':env.distance(solids[n]),'overlap_mm3':q.overlap(env,solids[n])} for n in cutouts}
desk=cq.Solid.makeBox(900,600,25,cq.Vector(0,0,-25))
report['nominal_25mm_desk_interference']={n:q.overlap(desk,s) for n,s in solids.items() if 'clamp' in n}
report['pad_print_dimensions']={}
for n,axis in [('soft_pad_floor',2),('soft_pad_rear',1),('soft_pad_top',2)]:
    report['pad_print_dimensions'][n]={'thickness_axis':axis,'exported_stl_mm':checks[n]['extents_mm'][axis],'declared_free_thickness_mm':pm[n].get('free_thickness'),'declared_installed_thickness_mm':pm[n].get('installed_thickness'),'printed':pm[n].get('printed',True)}
report['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();report['seconds']=time.perf_counter()-t0;save();print('done',report['seconds'],flush=True)
