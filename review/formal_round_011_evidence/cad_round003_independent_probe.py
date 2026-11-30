"""Read only frozen CAD. All computed evidence goes to this reviewer work folder."""
import datetime, itertools, json, math, pathlib, time
import cadquery as cq
import numpy as np
import trimesh
from OCP.gp import gp_Trsf
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform

WORK = pathlib.Path(__file__).resolve().parent
SNAP = WORK / 'cad_round003_snapshot'
OUT = WORK / 'cad_round003_independent_results.json'
report = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'cadquery': cq.__version__, 'trimesh': trimesh.__version__, 'exceptions_are_failures': True}

def save():
    OUT.write_text(json.dumps(report, indent=2), encoding='utf-8')

def bbox(s):
    b = s.BoundingBox()
    return [b.xmin,b.ymin,b.zmin,b.xmax,b.ymax,b.zmax]

def overlap(a, b):
    ba, bb = bbox(a), bbox(b)
    if any(ba[k+3] < bb[k]-1e-8 or bb[k+3] < ba[k]-1e-8 for k in range(3)): return 0.0
    result = a.intersect(b)
    if not result.isValid(): raise RuntimeError('Invalid boolean result')
    v = float(result.Volume())
    if not math.isfinite(v): raise RuntimeError('Nonfinite boolean volume')
    return v

def pairwise(solids):
    hits, errors, pairs = [], [], 0
    for (a, sa), (b, sb) in itertools.combinations(solids.items(), 2):
        pairs += 1
        try:
            v = overlap(sa,sb)
            if v > 0.00001: hits.append({'a':a,'b':b,'volume_mm3':v})
        except Exception as exc:
            errors.append({'a':a,'b':b,'error':repr(exc)})
    return {'pairs':pairs,'excluded_pairs':0,'above_0_01_mm3':[h for h in hits if h['volume_mm3']>0.01], 'positive_volumes_above_0_00001_mm3':hits, 'errors':errors, 'pass':not errors and not any(h['volume_mm3']>0.01 for h in hits)}

def rigid(s, rot, trans):
    x,y,z = np.deg2rad(rot)
    rx=np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
    ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]])
    rz=np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
    r=rz@ry@rx
    a=np.column_stack((r,np.asarray(trans)))
    tr=gp_Trsf()
    tr.SetValues(*[float(v) for v in a.reshape(-1)])
    return cq.Shape.cast(BRepBuilderAPI_Transform(s.wrapped,tr,True).Shape()),r

def cylinder(radius,length,start,axis):
    return cq.Solid.makeCylinder(radius,length,cq.Vector(*start),cq.Vector(*axis))

def swept_pin(inst, travel=80):
    s=parts[inst['part']]
    _,r=rigid(s,inst['rotation_deg_xyz'],inst['translation_mm'])
    axis=r@np.array([0.,0.,1.])
    origin=np.array(inst['translation_mm'])
    is_peg=inst['part']=='retaining_peg'
    length=12. if is_peg else float(inst['part'].rsplit('_',1)[-1])
    radius=1.5 if is_peg else 2.5
    head_radius=3. if is_peg else 4.
    head_h=1.5 if is_peg else 2.
    return cylinder(radius,length+travel,origin,axis).fuse(cylinder(head_radius,head_h+travel,origin+axis*length,axis)), axis.tolist()

if __name__=='__main__':
    t0=time.perf_counter()
    manifest=json.loads((SNAP/'cad/out/assembly_manifest.json').read_text(encoding='utf-8'))
    pm=json.loads((SNAP/'cad/out/parts_manifest.json').read_text(encoding='utf-8'))
    parts={}
    mesh_checks={}
    for name,meta in pm.items():
        s=cq.importers.importStep(str(SNAP/meta['step'])).val()
        parts[name]=s
        m=trimesh.load(SNAP/meta['stl'],force='mesh')
        v=float(s.Volume())
        delta=abs(float(m.volume)-v)/max(v,1)
        printed=meta.get('printed',True)
        row={'valid_step':s.isValid(),'step_solids':len(s.Solids()),'step_volume_mm3':v,'mesh_volume_mm3':float(m.volume),'volume_relative_error':delta,'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'mesh_bodies':len(m.split(only_watertight=False)),'extents_mm':m.extents.tolist(),'printed':printed}
        row['pass']=bool(row['valid_step'] and row['step_solids']==1 and row['watertight'] and row['winding_consistent'] and row['mesh_bodies']==1 and float(m.volume)>0 and delta<=0.01 and (not printed or max(m.extents)<=280.00001))
        mesh_checks[name]=row
    report['parts']=mesh_checks
    print('mesh',sum(x['pass'] for x in mesh_checks.values()),'/',len(mesh_checks),flush=True)
    save()
    solids={i['instance']:rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0] for i in manifest['instances']}
    report['manifest_pairwise']=pairwise(solids)
    report['instance_count']=len(solids)
    print('manifest pairwise',report['manifest_pairwise']['pass'],'hits',len(report['manifest_pairwise']['above_0_01_mm3']),'errors',len(report['manifest_pairwise']['errors']),flush=True)
    save()
    whole=cq.importers.importStep(str(SNAP/'cad/out/step/assembly_bench_full.step')).val()
    bench_export=whole.Solids()
    unmatched=set(range(len(bench_export)))
    correspondence={}
    export_named={}
    for name,s in solids.items():
        candidates=[(float((s.Center()-bench_export[j].Center()).Length),j) for j in unmatched]
        dist,j=min(candidates)
        unmatched.remove(j)
        dest=bench_export[j]
        correspondence[name]={'step_solid_index':j,'centre_delta_mm':dist,'bbox_max_delta_mm':max(abs(a-b) for a,b in zip(bbox(s),bbox(dest))),'volume_delta_mm3':float(s.Volume()-dest.Volume())}
        export_named[name]=dest
    report['bench_step_correspondence']={'solids':len(bench_export),'unmatched':list(unmatched),'instances':correspondence}
    report['bench_step_pairwise']=pairwise(export_named)
    print('exported bench',report['bench_step_pairwise']['pass'],'hits',len(report['bench_step_pairwise']['above_0_01_mm3']),'errors',len(report['bench_step_pairwise']['errors']),flush=True)
    save()
    report['camera_variant_export_pairwise']={}
    for angle in [20,30,40,50,65,70,75]:
        s=cq.importers.importStep(str(SNAP/f'cad/out/step/assembly_camera_mount_{angle}deg.step')).val()
        result=pairwise({f'solid_{j}':v for j,v in enumerate(s.Solids())})
        report['camera_variant_export_pairwise'][str(angle)]=result
        print('angle',angle,result['pass'],flush=True)
    save()
    # Independent insertion envelopes follow the actual head/tip axes. For lock
    # pin the camera and pads/bar are intentionally not yet installed.
    sweeps={}
    for inst in manifest['instances']:
        name=inst['instance']
        if not (inst['part'].startswith('pin_') or inst['part']=='retaining_peg'): continue
        exclude={name}
        if inst['part'].startswith('pin_'):
            exclude.add(name.replace('pin_','peg_',1))
        if name=='cam_pin_dovetail_lock':
            exclude.update({'cam_camera_envelope_nominal','cam_soft_pad_floor','cam_soft_pad_rear','cam_soft_pad_top','cam_retention_bar'})
        swept,axis=swept_pin(inst)
        hits=[]
        for other,obj in solids.items():
            if other in exclude: continue
            v=overlap(swept,obj)
            if v>0.01: hits.append({'blocked_by':other,'volume_mm3':v})
        sweeps[name]={'withdrawal_axis':axis,'travel_mm':80,'excluded':sorted(exclude),'collisions':hits,'pass':not hits}
    report['actual_pin_peg_sweeps']=sweeps
    print('pin/peg sweeps',sum(v['pass'] for v in sweeps.values()),'/',len(sweeps),flush=True)
    # Distance between each pad and camera/support is independent of zero overlap.
    targets={'cam_soft_pad_floor':['cam_camera_envelope_nominal','cam_cradle','cam_pin_dovetail_lock'], 'cam_soft_pad_rear':['cam_camera_envelope_nominal','cam_cradle'], 'cam_soft_pad_top':['cam_camera_envelope_nominal','cam_retention_bar']}
    report['pad_distances_and_volumes']={a:{b:{'distance_mm':float(solids[a].distance(solids[b])),'overlap_mm3':overlap(solids[a],solids[b])} for b in bs} for a,bs in targets.items()}
    # Compare official STEP to exported baseplate after only expected translation.
    official=cq.importers.importStep(str(SNAP/'references/robot_model_research/official_imitation_learning/cad_reference/NexArm Baseplate.stp')).val()
    bb=official.BoundingBox()
    aligned=official.translate((-(bb.xmin+bb.xmax)/2,-(bb.ymin+bb.ymax)/2,-bb.zmin))
    pb=parts['nexarm_baseplate_official']
    common=overlap(aligned,pb)
    report['official_baseplate']={'size_mm':[bb.xlen,bb.ylen,bb.zlen],'valid':official.isValid(),'source_volume_mm3':float(official.Volume()),'aligned_export_volume_mm3':float(pb.Volume()),'symmetric_difference_volume_mm3':float(aligned.Volume()+pb.Volume()-2*common)}
    report['baseplate_to_tiles']={a:{b:{'distance_mm':float(solids[a].distance(obj)),'overlap_mm3':overlap(solids[a],obj)} for b,obj in solids.items() if b.startswith('tile_') and 'cutout' in b} for a in ['baseplate_left','baseplate_right']}
    report['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    report['seconds']=time.perf_counter()-t0
    save()
    print('completed',round(report['seconds'],2),str(OUT),flush=True)
