"""Original LightStack evidence folio; no data, models, external fonts or textures.

blender -b -t 2 -P scripts/design/render-evidence-folio.py -- /tmp/lightstack-folio.png
The four modes are possible evidence paths. Source numbers in the illustration
are fictional, and are not assigned to modes by the actual system.
"""
from math import cos, sin, pi
import sys
import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def linear(h):
    return tuple(((v/255+.055)/1.055)**2.4 if v>10 else v/3294.6 for v in bytes.fromhex(h))

def material(name, color, metallic=0., roughness=.35, emission=.0):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    shader=m.node_tree.nodes.get("Principled BSDF")
    rgb=(*linear(color),1)
    shader.inputs["Base Color"].default_value=rgb
    shader.inputs["Metallic"].default_value=metallic
    shader.inputs["Roughness"].default_value=roughness
    shader.inputs["Emission Color"].default_value=rgb
    shader.inputs["Emission Strength"].default_value=emission
    return m

graphite=material("Graphite hardback", "171D2B", .38,.4,.045)
spine=material("Anodised violet book hinge", "3D3F63", .65,.29,.05)
edge=material("Warm paper edges", "C9C6B5",.08,.5,.13)
paper=material("Mineral paper", "EFEDE0",0.,.64,.18)
ink=material("Carbon ink", "303747",.02,.63,.08)
pale=material("Faint ruled marks", "A6A8A4",.04,.52,.12)
snow=material("Soft white glyphs", "F8FAFD",.1,.38,.3)
silver=material("Brushed aluminum", "C0CBDC",.56,.26,.1)
gold=material("Warm brass", "EDBA5D",.6,.26,.18)

def finish(obj, name, mat):
    obj.name=name
    obj.data.materials.append(mat)
    return obj

def box(name,x,y,z,w,d,h,mat,r=.07):
    bpy.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
    obj=bpy.context.object
    obj.dimensions=(w,d,h)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    if r:
        bevel=obj.modifiers.new("Rounded machined edge","BEVEL")
        bevel.width=r;bevel.segments=5
        obj.modifiers.new("Weighted normals","WEIGHTED_NORMAL")
    return finish(obj,name,mat)

def line(name,pts,r,mat):
    data=bpy.data.curves.new(name,"CURVE");data.dimensions="3D"
    data.bevel_depth=r;data.bevel_resolution=4
    sp=data.splines.new("POLY");sp.points.add(len(pts)-1)
    for p,co in zip(sp.points,pts):p.co=(*co,1)
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj)
    return finish(obj,name,mat)

def loop(x,y,z,r,steps=40):
    return [(x+r*cos(i*2*pi/steps),y+r*sin(i*2*pi/steps),z) for i in range(steps+1)]

def type_on(name,txt,x,y,z,size,mat,left=False):
    data=bpy.data.curves.new(name,"FONT");data.body=txt
    data.align_x="LEFT" if left else "CENTER";data.align_y="CENTER";data.size=size
    data.extrude=.0008
    obj=bpy.data.objects.new(name,data);scene.collection.objects.link(obj);obj.location=(x,y,z)
    return finish(obj,name,mat)

# Open evidence folio, dimensional paper and edge binding rather than electronics.
for i,x in enumerate((-1.89,1.89)):
    box("Cover",x,0,.19,3.89,4.96,.29,graphite,.13)
    box("Page edge",x,0,.40,3.66,4.66,.25,edge,.075)
    for y in (-2.325,2.325):
        for z in (.33,.38,.43):
            line("Paper leaf edge",[(x-1.67,y,z),(x+1.67,y,z)],.007,pale)
    box("Page face",x,0,.57,3.57,4.58,.13,paper,.055)
box("Exposed folded spine",0,0,.35,.21,4.86,.32,spine,.09)
for y in (-1.88,-.93,.03,.98,1.94):
    line("Thread binding",[(-.15,y,.64),(0,y,.7),(.15,y,.64)],.014,gold)

# Left: four separate colored evidence tabs and distinct physical glyphs.
type_on("Evidence title","RETRIEVED EVIDENCE",-3.45,1.92,.650,.208,ink,True)
type_on("Evidence subtitle","POSSIBLE SEARCH MODES",-3.45,1.62,.650,.113,ink,True)
colors=[("LEXICAL","365CFF","2C43AC","S1"),("VECTOR","0FAEBD","176A79","S2"),
        ("GRAPH","9864F7","6333A7","S3"),("SQL","E99429","B76210","S4")]
for i,(label,h,dark,ref) in enumerate(colors):
    y=1.1-i*.91
    m=material(label+" enamel",h,.2,.28,.25)
    side=material(label+" inset",dark,.26,.27,.08)
    x=-1.9
    box(label+" card",x,y,.715,3.09,.73,.14,side,.07)
    box(label+" surface",x,y,.82,3.02,.64,.10,m,.045)
    # A distinct small tile carries a geometric affordance.
    box(label+" glyph inset",-3.04,y,.89,.54,.54,.066,side,.04)
    z=.935
    # lexical — lines in a small search result; semantic — a field of points;
    # graph — relationships; SQL — a tabular grid.
    if i==0:
        for dy,w in ((.115,.31),(0,.26),(-.115,.33)):
            line("Keyword glyph",[(-3.19,y+dy,z),(-3.19+w,y+dy,z)],.021,snow)
    elif i==1:
        for dx,dy,r in [(-.13,.095,.054),(.075,.13,.043),(-.09,-.11,.043),(.145,-.09,.062),(.015,.015,.07)]:
            line("Embedding dot",loop(-3.04+dx,y+dy,z,r,20),.013,snow)
    elif i==2:
        points=[(-.14,.10),(.14,.13),(.05,-.14)]
        for (a,b) in ((0,1),(0,2),(1,2)):
            line("Relationship glyph",[(-3.04+points[a][0],y+points[a][1],z),(-3.04+points[b][0],y+points[b][1],z)],.013,snow)
        for dx,dy in points:line("Graph node",loop(-3.04+dx,y+dy,z,.065,20),.019,snow)
    else:
        for dx in (-.16,0,.16):
            line("Table column",[(-3.04+dx,y-.145,z),(-3.04+dx,y+.145,z)],.014,snow)
        for dy in (-.145,0,.145):
            line("Table row",[(-3.20,y+dy,z),(-2.88,y+dy,z)],.014,snow)
    type_on(label+" lettering",label,-2.60,y+.034,.879,.209,snow,True)
    box(label+" source marker",-.68,y,.89,.43,.33,.057,side,.032)
    type_on("Example source",ref,-.68,y,.928,.151,snow)
    # A small silk bookmark arches across the center fold to the answer margin.
    pts=[]
    for j in range(31):
        t=j/30
        xx=-.38+t*.79
        yy=y+.07*sin(t*pi)
        zz=.68+.25*sin(t*pi)
        pts.append((xx,yy,zz))
    line("Evidence bookmark",pts,.033,m)
    # Right: matching tab ends and citation markers printed on a fictional answer.
    box(label+" margin",.57,y,.69,.17,.47,.07,m,.027)
    for k,(width,offset) in enumerate(((2.05,.15),(1.43,-.10))):
        box("Fictional answer line",.80+width/2,y+offset,.647,width,.043,.017,pale,.008)
    box("Citation tag",3.08,y-.10,.693,.65,.29,.065,m,.05)
    type_on("Fictional citation","["+ref+"]",3.08,y-.10,.734,.164,snow)

type_on("Cited answer heading","CITED ANSWER",.43,1.90,.65,.295,ink,True)
type_on("Checked sources label","EVIDENCE  /  TRACEABLE SOURCES",.43,1.59,.65,.105,ink,True)

# A little bookmark in the upper corner frames the single question.
query=material("Question slip", "202A43", .2,.38,.10)
box("Question ticket",-1.88,2.44,.745,3.12,.63,.13,query,.08)
type_on("Question prompt","QUERY / What supports this?",-1.88,2.44,.82,.185,snow)
# Raised verification seal: indicates the inspection process, never claims success.
box("Inspection label",1.9,-2.02,.69,1.96,.31,.062,spine,.05)
type_on("Inspection legend","REVIEW THE SOURCES",1.9,-2.02,.728,.119,snow)

def aim(obj,target):
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()

bpy.ops.object.camera_add(location=(2.1,-7.2,13.7))
camera=bpy.context.object;aim(camera,(0,.1,.29));camera.data.type="ORTHO";camera.data.ortho_scale=11.35
scene.camera=camera
def area(name,position,power,color,size):
    bpy.ops.object.light_add(type="AREA",location=position)
    obj=bpy.context.object;obj.name=name;obj.data.energy=power;obj.data.color=linear(color);obj.data.shape="DISK";obj.data.size=size;aim(obj,(0,0,.4))
area("Large silk",(-3,-4,9),1320,"FFFFFF",7.0)
area("Cool rim",(5,5,7),1040,"DAE8FF",5.0)
area("Warm fill",(2,-5,8),750,"FFF0D8",7.0)
scene.world=bpy.data.worlds.new("Neutral studio")
scene.world.use_nodes=True
scene.world.node_tree.nodes.get("Background").inputs[0].default_value=(.11,.11,.11,1)
scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.4
scene.render.engine="CYCLES"
scene.cycles.samples=64
scene.cycles.use_denoising=False
scene.cycles.adaptive_threshold=.035
scene.cycles.max_bounces=4
scene.render.film_transparent=True
scene.render.resolution_x=1200;scene.render.resolution_y=760;scene.render.resolution_percentage=100
scene.view_settings.view_transform="AgX"
scene.view_settings.look="AgX - Medium High Contrast"
scene.render.image_settings.file_format="PNG";scene.render.image_settings.color_mode="RGBA"
scene.render.filepath=sys.argv[sys.argv.index("--")+1] if "--" in sys.argv else "/tmp/lightstack-folio.png"
bpy.ops.render.render(write_still=True)
