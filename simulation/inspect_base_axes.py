"""Read-only geometry views to identify the fixed base's front panel axis."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from build_scene import el, camera, ROOT

root=ET.Element('mujoco')
el(root,'visual')
asset=el(root,'asset'); el(asset,'mesh',name='base',file='base.stl')
world=el(root,'worldbody')
el(world,'light',pos=[.3,-.3,.7],dir=[-.3,.3,-.7],diffuse=[.7,.7,.7])
el(world,'geom',type='mesh',mesh='base',rgba=[.55,.6,.65,1])
names=[]
for name,xy in [('plus_X',[1,0]),('minus_X',[-1,0]),('plus_Y',[0,1]),('minus_Y',[0,-1])]:
    camera(world,name,[xy[0]*.28,xy[1]*.28,.13],[0,0,.03],35)
    names.append(name)
mesh=ROOT/'references/robot_model_research/official_imitation_learning/nexarm_description/meshes/base_link.STL'
model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'),assets={'base.stl':mesh.read_bytes()})
data=mujoco.MjData(model); mujoco.mj_forward(model,data)
renderer=mujoco.Renderer(model,height=360,width=480)
sheet=Image.new('RGB',(960,720),'white')
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
for i,name in enumerate(names):
    renderer.update_scene(data,camera=name)
    im=Image.fromarray(renderer.render())
    ImageDraw.Draw(im).text((12,10),'Camera looking from '+name,font=font,fill='white')
    sheet.paste(im,((i%2)*480,(i//2)*360))
renderer.close()
out=ROOT/'simulation/renders/base_axes_inspection.png'
sheet.save(out)
print(out)
