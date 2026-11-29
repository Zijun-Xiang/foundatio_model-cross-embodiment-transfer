import importlib.util, json, pathlib, math
import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
import cad_round003_independent_probe as q

W=pathlib.Path(__file__).resolve().parent
S=W/'cad_round003_snapshot'
r=json.loads((W/'cad_round003_independent_results.json').read_text(encoding='utf-8'))
ps=json.loads((S/'cad/out/parts_manifest.json').read_text(encoding='utf-8'))
all_step=cq.importers.importStep(str(S/'cad/out/step/assembly_bench_full.step')).val().Solids()
solids={n:all_step[row['step_solid_index']] for n,row in r['bench_step_correspondence']['instances'].items()}
report={}
for name in ['pin_long_60','retaining_peg']:
    shape=cq.importers.importStep(str(S/ps[name]['step'])).val()
    faces=[]
    for f in shape.Faces():
        if f.geomType()=='CYLINDER':
            c=BRepAdaptor_Surface(f.wrapped).Cylinder()
            ax=c.Axis()
            d=ax.Direction();p=ax.Location()
            faces.append({'radius_mm':c.Radius(),'axis_direction':[d.X(),d.Y(),d.Z()],'axis_location_mm':[p.X(),p.Y(),p.Z()]})
    report[name+'_cylindrical_faces']=faces
pad=solids['cam_soft_pad_top'].translate((1000,0,0))
report['pad_contact_negative_control']={'test':'Move only the top pad 1000 mm along X; apply the existing <=0.01 overlap criterion','camera_distance_mm':pad.distance(solids['cam_camera_envelope_nominal']),'overlap_mm3':q.overlap(pad,solids['cam_camera_envelope_nominal'])}
report['pad_contact_negative_control']['author_criterion_pass']=report['pad_contact_negative_control']['overlap_mm3']<=0.01
report['free_camera_and_top_pad_motion']=[]
direction=np.array([0.,-math.sin(math.radians(70)),math.cos(math.radians(70))])
for distance in [0.1,0.29,0.3,0.31]:
    moved={name:solids[name].translate(tuple(direction*distance)) for name in ['cam_camera_envelope_nominal','cam_soft_pad_top']}
    collisions=[]
    for a,sa in moved.items():
        for b,sb in solids.items():
            if b in moved or b=='cam_usb_plug_envelope':continue
            v=q.overlap(sa,sb)
            if v>0.01:collisions.append({'a':a,'b':b,'volume_mm3':v})
    report['free_camera_and_top_pad_motion'].append({'along_cradle_normal_mm':distance,'collisions':collisions,'note':'USB is an assumed non-structural envelope; excluded. No pad deformation assumed.'})
cam=np.array(solids['cam_camera_envelope_nominal'].Center().toTuple())
p=math.radians(70)
f=np.array([0,-math.cos(p),-math.sin(p)]);up=np.array([0,-math.sin(p),math.cos(p)])
corners=[]
for x in [250,650]:
    for y in [150,450]:
        v=np.array([x,y,30])-cam
        depth=float(v@f)
        h=math.degrees(math.atan2(v[0],depth));vert=math.degrees(math.atan2(float(v@up),depth))
        corners.append({'point_mm':[x,y,30],'horizontal_angle_deg':h,'vertical_angle_deg':vert,'within_assumed_90x60':depth>0 and abs(h)<=45 and abs(vert)<=30})
hit=cam+f*((30-cam[2])/f[2])
report['independent_nominal_view_70']={'camera_centre_mm':cam.tolist(),'axis_hit_mm':hit.tolist(),'corners':corners,'assumptions':'Nominal 90 x 60 degree rectilinear FOV; housing centre used as optical centre; no occlusion/calibration claim.'}
(W/'cad_round003_contact_lock_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
