"""Independent exported-solid audit, without author pair exclusions. Offline only."""
import datetime,importlib.util,json,math,pathlib,time
import cadquery as cq
import numpy as np
import trimesh
import cad_round003_independent_probe as q
W=pathlib.Path(__file__).resolve().parent;S=W/'cad_round009_snapshot';O=S/'cad/camera_stand/out';DEST=W/'cad_round009_geometry_results.json'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
rep={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'errors_fail':True};t0=time.perf_counter()
pm=read(O/'parts_manifest.json');man=read(O/'assembly_manifest.json');bom=read(O/'bom.json');params=read(S/'cad/camera_stand/stand_parameters.json')
parts={};checks={};meshes={}
for n,r in pm.items():
    s=cq.importers.importStep(str(S/r['step'])).val();m=trimesh.load(S/r['stl'],force='mesh');parts[n]=s;meshes[n]=m;v=s.Volume();delta=abs(m.volume-v)/max(v,1)
    c={'valid_STEP':s.isValid(),'solids':len(s.Solids()),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'bodies':len(m.split(only_watertight=False)),'extents':m.extents.tolist(),'STEP_volume_mm3':v,'STL_volume_mm3':float(m.volume),'relative_volume_error':delta,'printed':r.get('printed',True)}
    c['pass']=bool(c['valid_STEP'] and c['solids']==1 and c['watertight'] and c['winding_consistent'] and c['bodies']==1 and math.isfinite(m.volume) and m.volume>0 and delta<=.01 and (not c['printed'] or max(m.extents)<=200.0001));checks[n]=c
rep['parts']=checks;inst={i['instance']:i for i in man['instances']};solids={n:q.rigid(parts[i['part']],i['rotation_deg_xyz'],i['translation_mm'])[0] for n,i in inst.items()}
rep['manifest_pairwise']=q.pairwise(solids)
whole=cq.importers.importStep(str(O/'step/assembly_camera_stand.step')).val().Solids();unmatched=set(range(len(whole)));mapping={};full={}
for n,s in solids.items():
    dist,j=min((float((s.Center()-whole[j].Center()).Length),j) for j in unmatched);unmatched.remove(j);full[n]=whole[j];mapping[n]={'centre_delta_mm':dist,'bbox_max_delta_mm':max(abs(a-b) for a,b in zip(q.bbox(s),q.bbox(whole[j])))}
rep['step_pairwise']=q.pairwise(full);rep['STEP_correspondence']=mapping
rep['pad_manufacturing']={}
for r in bom['parts']:
    if not r.get('pad_mapping'):continue
    p=r['pad_mapping'];axis={'x':0,'y':1,'z':2}[p['thickness_axis']];installed=next(k for k,v in bom['pad_free_vs_installed'].items() if v['manufactured_as']==r['part'])
    rep['pad_manufacturing'][r['part']]={'BOM_STL':r['stl'],'free_mm':float(meshes[r['part']].extents[axis]),'installed_reference_mm':float(meshes[installed].extents[axis]),'manufactured_part_printed':pm[r['part']]['printed'],'installed_reference_printed':pm[installed]['printed'],'delta_mm':float(meshes[r['part']].extents[axis]-meshes[installed].extents[axis])}
contact_pairs=[('cam_retention_bar','cam_soft_pad_top'),('cam_soft_pad_top','cam_camera_envelope_nominal'),('cam_camera_envelope_nominal','cam_soft_pad_floor'),('cam_soft_pad_floor','cam_cradle'),('cam_camera_envelope_nominal','cam_soft_pad_rear'),('cam_soft_pad_rear','cam_cradle')]
rep['contact_chain']={a+'|'+b:{'distance_mm':solids[a].distance(solids[b]),'overlap_mm3':q.overlap(solids[a],solids[b])} for a,b in contact_pairs}

# Main-body mirror geometry includes the actual suffixed angle-block instance.
symnames=['clamp_base','clamp_wedge','post_1','post_2','post_3','t_head','cam_angle_block_75deg','cam_cradle','cam_retention_bar']
rep['independent_symmetry']={n:{'intersection_fraction':q.overlap(solids[n],solids[n].mirror('YZ',(450,0,0)))/solids[n].Volume(),
    'bbox_mid_x':(solids[n].BoundingBox().xmin+solids[n].BoundingBox().xmax)/2} for n in symnames}

# Independent convex YZ extrusion sums give exact continuous translations of the
# three flanged-wedge components. The output solids, not author reports, are checked.
c=params['clamp'];dk=params['desk'];width=c['width_x'];slope=c['wedge_slope'];thin=c['wedge_min_thickness'];ln=c['wedge_length']
xi=width/2+c['wedge_flange_clearance'];xo=xi+c['wedge_flange_thickness'];fd=c['wedge_flange_depth']
body=[(0,0),(ln,0),(ln,-thin-slope*ln),(0,-thin)]
flange=[(0,-thin),(ln,-thin-slope*ln),(ln,-thin-slope*ln-fd),(0,-thin-fd)]
components=[(body,-xo,xo),(flange,xi,xo),(flange,-xo,-xi)]
def hull(points):
    ps=sorted(set(points))
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    low=[];up=[]
    for p in ps:
        while len(low)>1 and cross(low[-2],low[-1],p)<=0:low.pop()
        low.append(p)
    for p in reversed(ps):
        while len(up)>1 and cross(up[-2],up[-1],p)<=0:up.pop()
        up.append(p)
    return low[:-1]+up[:-1]
def wedge_sweep(dx=0,dy=0):
    chunks=[]
    for pts,a,b in components:
        p=hull(pts+[(y+dy,z) for y,z in pts])
        chunks.append(cq.Workplane('YZ').polyline(p).close().extrude(b-a+abs(dx)).val().translate((a+min(dx,0),0,0)))
    return chunks[0].fuse(*chunks[1:])
rep['independent_wedge_matches_exported']={'volume':q.overlap(wedge_sweep(),parts['clamp_wedge']),'exported_volume':parts['clamp_wedge'].Volume()}
def wplace(shape,td):
    ys=(td-dk['thickness_range_design'][0])/slope
    return q.rigid(shape,(0,0,180),(450,600-ys,-td))[0]
nom=dk['thickness_nominal'];wc=solids['clamp_base'];wp=solids['clamp_wedge'];stopnames=[n for n in solids if n.startswith('pin_stop_')]
rep['nominal_wedge_capture']={}
for dx in [-80.,-2.,2.,80.]:rep['nominal_wedge_capture'][f'X{dx}']=q.overlap(wplace(wedge_sweep(dx=dx),nom),wc)
rep['nominal_wedge_backout_hits']={n:q.overlap(wplace(wedge_sweep(dy=100),nom),solids[n]) for n in stopnames}
exitshape=wplace(wedge_sweep(dy=100),nom)
rep['nominal_wedge_insert_without_stops']={n:q.overlap(exitshape,s) for n,s in solids.items() if n not in ['clamp_wedge',*stopnames]}
rep['nominal_stop_pin_capture']={}
for n in stopnames:
    pin=solids[n]
    rep['nominal_stop_pin_capture'][n]={label:q.overlap(pin.translate(d),wc) for label,d in {
        'X+2':(2,0,0),'X-2':(-2,0,0),'Y+2':(0,2,0),'Y-2':(0,-2,0),'up_head_2':(0,0,2),'down_barb_12_3':(0,0,-12.3)}.items()}

# Derive the hole-selection thresholds independently, then densely sample both
# regular points and +/- 1e-7 around each switch. This is a range diagnostic plus
# an analytic piecewise bound, not proof of every deformable extraction path.
holes=sorted([(y,[0.]) for y in c['stop_pin_centre_row_y']]+[(y,[-c['stop_pin_pair_row_x'],c['stop_pin_pair_row_x']]) for y in c['stop_pin_pair_row_y']])
rad=2.8; margin=c['stop_pin_selection_margin'];lo,hi=dk['thickness_range_design'];zbottom=-hi-slope*c['bottom_arm_depth']-c['bottom_arm_thickness'];ztip=zbottom+c['stop_pin_shaft']
thresholds=[lo+slope*(y-rad-margin-ln) for y,_ in holes if lo<lo+slope*(y-rad-margin-ln)<hi]
def selection(td):
    heel=(td-lo)/slope+ln
    y,xs=next((y,xs) for y,xs in holes if y-rad>=heel+margin)
    return {'td':td,'heel':heel,'hole_y':y,'xs':xs,'play':y-rad-heel,'stop_height':ztip+hi+slope*heel}
samples=sorted(set([lo+i*(hi-lo)/8000 for i in range(8001)]+[v+d for v in thresholds for d in [-1e-7,0,1e-7]]))
rows=[selection(td) for td in samples];bad=[r for r in rows if r['play']>c['max_backout_play_mm']+1e-8 or r['stop_height']<c['min_stop_height_mm']-1e-8]
rep['thickness_range_independent']={'n_samples':len(rows),'failures':bad,'thresholds':thresholds,'min_stop':min(r['stop_height'] for r in rows),'max_play_sampled':max(r['play'] for r in rows),'min_play_sampled':min(r['play'] for r in rows),'representative19_5':selection(19.5),
    'analytic_bounds':{'stop_min':ztip+hi+slope*ln,'stop_max':ztip+hi+slope*((hi-lo)/slope+ln),'play_infimum':margin,'play_supremum':margin+5,'explanation':'Effective hole pitch 5 mm. Selection takes the first eligible hole. Bound is margin <= play < margin+5, apart from equality/tolerance at transitions; endpoints have eligible holes.'}}
rep['boundary_case_geometries']={}
for td in [19,19.5,19.7999999,19.8,19.8000001,20.8,25,26.8,27]:
    se=selection(td);w=wplace(parts['clamp_wedge'],td);pins=[q.rigid(parts['pin_stop_24'],(180,0,0),(450-x,600-se['hole_y'],ztip))[0] for x in se['xs']]
    vals={'selection':se,'wedge_clamp':q.overlap(w,wc),'pins_clamp':sum(q.overlap(p,wc) for p in pins),'wedge_pins':sum(q.overlap(w,p) for p in pins),'backout_block':sum(q.overlap(wplace(wedge_sweep(dy=100),td),p) for p in pins)}
    vals['pass']=vals['wedge_clamp']<.01 and vals['pins_clamp']<.01 and vals['wedge_pins']<.01 and vals['backout_block']>1
    rep['boundary_case_geometries'][str(td)]=vals

# Check the actual stage approach corridors independently (head diameter 8 mm),
# plus rigid barb withdrawal against the mating parts. Elastic snap force is not inferred.
seq=read(O/'assembly_sequence.json');steps=seq if isinstance(seq,list) else seq['steps']
stages={n:r['step'] for r in steps for n in r['instances']}
rep['pin_approaches']={};rep['pin_rigid_withdrawal']={}
for n,i in inst.items():
    if not n.removeprefix('cam_').startswith('pin_') or 'shaft' not in pm[i['part']]:continue
    length=pm[i['part']]['shaft'];rot=i['rotation_deg_xyz'];t=i['translation_mm']
    corridor=cq.Solid.makeCylinder(4,length,cq.Vector(0,0,length+2),cq.Vector(0,0,1))
    corridor=q.rigid(corridor,rot,t)[0]
    hits={a:q.overlap(corridor,s) for a,s in solids.items() if a!=n and stages.get(a,99)<=stages[n]}
    rep['pin_approaches'][n]={'stage':stages[n],'positive':{a:v for a,v in hits.items() if v>.01},'pairs':len(hits)}
    # Pull the pin's barb shoulder 0.5 mm inside its mating exit face: use recorded
    # engagement only as a distance proposal, then independently intersect solids.
    rr=next(r for r in read(O/'interference_report.json')['stand']['retention'] if r['instance']==n)
    travel=rr['engagement_beyond_exit_face']+3.5
    shifted=q.rigid(parts[i['part']].translate((0,0,travel)),rot,t)[0]
    hits={a:q.overlap(shifted,s) for a,s in solids.items() if a!=n}
    rep['pin_rigid_withdrawal'][n]={'snap':rr['snap'],'distance_proposal_mm':travel,'positive':{a:v for a,v in hits.items() if v>.01}}

rep['horizontal_pin_manufacturing_note']={'head_radius':4,'shaft_radius':2.5,'shaft_bed_gap_horizontal_head_tangent_mm':1.5,'scope':'Support=no remains a declared orientation, not a slicer validation. No actual print outcome inferred.'}
rep['seconds']=time.perf_counter()-t0
DEST.write_text(json.dumps(rep,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'parts_pass':sum(v['pass'] for v in checks.values()),'parts':len(checks),'instances':len(inst),'manifest_pairwise':rep['manifest_pairwise'],'STEP_pairwise':rep['step_pairwise'],
    'symmetry':rep['independent_symmetry'],'wedge_capture':rep['nominal_wedge_capture'],'pin_capture':rep['nominal_stop_pin_capture'],
    'thickness':rep['thickness_range_independent'],'boundary_geometries_pass':all(v['pass'] for v in rep['boundary_case_geometries'].values()),
    'approach_blocked':{n:v for n,v in rep['pin_approaches'].items() if v['positive']},'snap_without_rigid_catch':[n for n,v in rep['pin_rigid_withdrawal'].items() if v['snap'] and not v['positive']],
    'seconds':rep['seconds']},indent=2),flush=True)
