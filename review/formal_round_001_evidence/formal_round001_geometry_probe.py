from __future__ import annotations
import itertools
import json
import math
from pathlib import Path
import cadquery as cq
import trimesh

ROOT = Path(r'C:\Users\xiang\Documents\GitHub\foundatio_model-cross-embodiment-transfer')
WORK = Path(__file__).resolve().parent
D = json.loads((ROOT/'cad/detail_parameters.json').read_text(encoding='utf-8'))
C = D['default_clearance']
def load(name): return cq.importers.importStep(str(ROOT/'cad/out/step'/f'{name}.step')).val()
def bbox(shape):
    b=shape.BoundingBox()
    return dict(x=[b.xmin,b.xmax],y=[b.ymin,b.ymax],z=[b.zmin,b.zmax])
def ivol(a,b): return float(a.intersect(b).Volume())

z = D['zed_cradle']; a = D['angle_block']; dv = D['dovetail']
pitch = a['default_pitch_deg']; cb = D['crossbar']['outer'] - a['saddle_depth']
zc = a['saddle_depth'] + a['min_material_under_slot'] + dv['height'] + C + a['size_y']/2*math.tan(math.radians(pitch)) + 2
bar_z0 = z['floor'] + z['contact_pad_thickness'] + z['camera_envelope_LxDxH'][2] + 2*C + z['contact_pad_thickness']
body_d = z['camera_envelope_LxDxH'][1] + 2*C + z['rear_wall']
def pose(shape): return shape.rotate((0,0,0),(1,0,0),pitch).translate((0,0,cb+zc))
cradle = load('zed_cradle')
bar_local = load('zed_retention_bar').translate((0,0,bar_z0+C))
camera_local = cq.Workplane('XY').box(*z['camera_envelope_LxDxH'],centered=(True,True,False)).val().translate((0,-body_d/2+(z['camera_envelope_LxDxH'][1]+2*C)/2,z['floor']+z['contact_pad_thickness']+C))
parts = {'crossbar':load('crossbar_segment'), 'angle_block':load(f'angle_block_{int(pitch)}deg').translate((0,0,cb)), 'cradle':pose(cradle), 'retention_bar':pose(bar_local), 'camera_envelope_nominal':pose(camera_local)}
collisions=[]
for (an,av),(bn,bv) in itertools.combinations(parts.items(),2):
    volume = ivol(av,bv)
    if volume>1e-5: collisions.append({'a':an,'b':bn,'intersection_volume_mm3':volume})

assembly = cq.importers.importStep(str(ROOT/'cad/out/step/assembly_camera_mount.step'))
exported=assembly.solids().vals()
exported_collisions=[]
for i,j in itertools.combinations(range(len(exported)),2):
    volume=ivol(exported[i],exported[j])
    if volume>1e-5: exported_collisions.append({'solid_indices':[i,j], 'intersection_volume_mm3':volume})

# A 5 mm pin along the angle-block transverse locking-hole axis, without altering any part.
axis_z = cb+a['saddle_depth']/2
pin_axis = cq.Workplane('XZ').circle(D['pin']['diameter']/2).extrude(-60).translate((0,-30,axis_z)).val()
crossbar=D['crossbar']; ln=crossbar['segment_length']; pl=crossbar['plug_length']
xs={-ln/2+10,ln/2-10,ln/2+pl-10}; x=-ln/2+crossbar['hole_pitch']
while x<ln/2-15: xs.add(x);x+=crossbar['hole_pitch']

# Socket geometry is checked in nominal local coordinates, independent of real camera dimensions.
slot_start=bar_z0+z['retention_bar']['thickness']/2+C
slot_end=slot_start+z['retention_bar']['thickness']+2*C
usb_cut_start=z['floor']+z['contact_pad_thickness']+(z['camera_envelope_LxDxH'][2]-z['usb_keepout']['height_z'])/2+25

tile=load('platform_tile')
tiles=[tile.translate((i*D['tile']['size'],j*D['tile']['size'],0)) for i in range(2) for j in range(2)]
tile_intersections=[ivol(tiles[i],tiles[j]) for i,j in itertools.combinations(range(4),2)]
meshes=[]
for path in sorted((ROOT/'cad/out/stl').glob('*.stl')):
    mesh=trimesh.load(path,force='mesh')
    meshes.append({'part':path.stem,'watertight':bool(mesh.is_watertight),'winding_consistent':bool(mesh.is_winding_consistent),'positive_volume':bool(mesh.volume>0),'bodies':len(mesh.split(only_watertight=False)),'max_extent_mm':float(max(mesh.extents))})
result={'scope':'read exported STEP/STL only; Boolean intersections in memory; no exports or print jobs',
        'camera_assembly_collisions_reconstructed':collisions,
        'exported_camera_assembly_solid_count':len(exported),
        'camera_assembly_collisions_direct_export':exported_collisions,
        'local_bar_z_mm':bbox(bar_local)['z'],'local_bar_slot_z_mm':[slot_start,slot_end],
        'nominal_camera_z_mm':bbox(camera_local)['z'],'usb_cut_start_z_mm':usb_cut_start,
        'crossbar_lock':{'angle_hole_axis_x_z_mm':[0,axis_z],'crossbar_hole_axis_z_mm':D['crossbar']['outer']/2,'crossbar_hole_x_mm':sorted(xs),'pin_crossbar_intersection_mm3':ivol(pin_axis,parts['crossbar']),'pin_angle_block_intersection_mm3':ivol(pin_axis,parts['angle_block'])},
        'tile_2x2_pairwise_intersection_mm3':tile_intersections,'mesh_results':meshes}
(WORK/'formal_round001_geometry_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
summary=dict(result);summary['mesh_results']={'count':len(meshes),'all_watertight':all(m['watertight'] for m in meshes),'all_winding_consistent':all(m['winding_consistent'] for m in meshes),'all_positive_volume':all(m['positive_volume'] for m in meshes),'all_one_body':all(m['bodies']==1 for m in meshes),'largest_extent_mm':max(m['max_extent_mm'] for m in meshes)}
print(json.dumps(summary,indent=2))
