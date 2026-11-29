"""Geometry/kinematics conversion of the official imitation-learning URDF.

This is deliberately not a claimed actuator-accurate digital twin. The source
has zero gripper jaw ranges, zero velocity/effort entries and no jaw mimic law.
Jaw geometry and the gripper drive are therefore fixed for layout inspection.
Only the five arm hinges are actuated, with explicitly synthetic servo gains.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import hashlib
import shutil

def vals(e,k,default): return [float(v) for v in e.get(k,default).split()]

def quat(rpy):
    r,p,y=[v/2 for v in rpy]
    cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    return [cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy]

def add_robot(el,world,asset,actuator,pose,root,assets,prefix,x,y,z,yaw,leader=False,initial_joint1_deg=0):
    pkg=root/'references/robot_model_research/official_imitation_learning/nexarm_description'
    source=pkg/'urdf/nexarm.urdf'
    urdf=ET.parse(source).getroot()
    links={a.get('name'):a for a in urdf.findall('link')}
    children={}
    for j in urdf.findall('joint'):
        children.setdefault(j.find('parent').get('link'),[]).append(j)
    color=[.52,.58,.62,1] if leader else [.31,.37,.43,1]
    metadata={'prefix':prefix,'source':str(source.relative_to(root)),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_geometry_units':'m; no rescaling',
        'fixed_for_layout':['gripper_base_joint','right_jaw_joint','left_jaw_joint'],
        'actuator_parameters':'synthetic position servos, gravity compensated; NOT manufacturer drive model',
        'contact':'mesh visual only; precise collision decomposition pending',
        'attachment':{'fixed_base_yaw_deg':yaw,'initial_joint1_deg':initial_joint1_deg,
            'joint1_axis_source':[0,0,-1],
            'control_panel_local_outward_axis':[-1,0,0],
            'pose_status':'nominal layout pose, not measured encoder calibration'},
        'leader':'same follower geometry reused for placement only; leader differences unverified' if leader else None}
    b=el(world,'body',name=prefix+'_base_link',pos=[x,y,z],euler=[0,0,yaw],gravcomp=1)
    def add_link(body,name):
        lk=links[name]
        inertial=lk.find('inertial')
        if inertial is not None:
            org=inertial.find('origin'); it=inertial.find('inertia')
            # Source origins have zero rpy. Reject a change rather than silently
            # mis-rotating a non-diagonal inertia tensor.
            assert vals(org,'rpy','0 0 0')==[0,0,0]
            el(body,'inertial',pos=vals(org,'xyz','0 0 0'),mass=inertial.find('mass').get('value'),
               fullinertia=[float(it.get(k)) for k in ['ixx','iyy','izz','ixy','ixz','iyz']])
        vis=lk.find('visual'); org=vis.find('origin')
        filename=Path(vis.find('geometry/mesh').get('filename').replace('package://','')).name
        src=pkg/'meshes'/filename; dest=assets/('nexarm_'+filename.lower())
        if not dest.exists(): shutil.copyfile(src,dest)
        meshname='nexarm_'+name
        if not any(g.get('name')==meshname for g in asset.findall('mesh')):
            el(asset,'mesh',name=meshname,file=dest.name)
        rgba=[.10,.12,.14,1] if name=='camera_link' and not leader else color
        el(body,'geom',name=prefix+'_'+name+'_visual',type='mesh',mesh=meshname,
            pos=vals(org,'xyz','0 0 0'),quat=quat(vals(org,'rpy','0 0 0')),
            rgba=rgba,contype=0,conaffinity=0,group=1)
        if name=='camera_link' and not leader:
            # The optical transform/FOV are explicit assumptions, not URDF data.
            el(body,'camera',name=prefix+'_wrist',pos=[.015,0,0],xyaxes=[0,-1,0,0,0,1],fovy=70)
        for j in children.get(name,[]):
            jname=j.get('name'); ch=j.find('child').get('link'); org=j.find('origin')
            child=el(body,'body',name=prefix+'_'+ch,pos=vals(org,'xyz','0 0 0'),quat=quat(vals(org,'rpy','0 0 0')),gravcomp=1)
            if jname in ['joint1','joint2','joint3','joint4','joint5']:
                limits=j.find('limit'); low,high=float(limits.get('lower')),float(limits.get('upper'))
                if jname=='joint1':
                    assert vals(org,'rpy','0 0 0')==[0,0,0]
                    assert vals(j.find('axis'),'xyz','0 0 1')==[0,0,-1]
                initial={'joint1':math.radians(initial_joint1_deg),'joint2':.35,'joint3':-.8,'joint4':1.1,'joint5':0}[jname]
                if not low <= initial <= high:
                    raise ValueError(f'{prefix}_{jname}: nominal pose exceeds source URDF limits')
                el(child,'joint',name=prefix+'_'+jname,type='hinge',axis=vals(j.find('axis'),'xyz','0 0 1'),range=[math.degrees(low),math.degrees(high)])
                el(actuator,'position',name=prefix+'_'+jname,joint=prefix+'_'+jname,kp=80,kv=8,ctrlrange=[low,high],forcerange=[-8,8])
                pose.append(initial)
            add_link(child,ch)
    add_link(b,'base_link')
    return metadata
