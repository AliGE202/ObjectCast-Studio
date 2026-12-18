"""Non-destructive image painting. Rasterize the stroke into the target UV
chart with barycentric interpolation. Existing shader graphs remain upstream.
"""
import math
import bpy
import numpy as np
from .mesh import axes
from .sculpt import patch
from .texture import sample,thumbnail

NODE="ObjectCast • Paint"
UV="ObjectCast UV"
SIZE=1024


def source_layer(surface):
    bm=surface.bm
    layer=bm.loops.layers.uv.get(UV) or bm.loops.layers.uv.active
    if layer:
        return layer
    # Provide a private atlas when no UVs exist, without changing the base.
    layer=bm.loops.layers.uv.new(UV)
    n=math.ceil(math.sqrt(len(bm.faces)))
    for i,f in enumerate(bm.faces):
        u,v=axes(f.normal)
        xy=np.array([(l.vert.co.dot(u),l.vert.co.dot(v)) for l in f.loops])
        uv=(xy-xy.min(axis=0))/max(1.e-8,np.ptp(xy,axis=0).max())
        uv=(uv*.94+.03+(i%n,i//n))/n
        for loop,p in zip(f.loops,uv):
            loop[layer].uv=p
    return layer


def pixels(uv,coords):
    a,b,c=uv*SIZE-.5
    lo=np.maximum(0,np.floor(np.minimum(np.minimum(a,b),c))).astype(int)
    hi=np.minimum(SIZE-1,np.ceil(np.maximum(np.maximum(a,b),c))).astype(int)
    # Intersect the triangle's UV box with the inverse footprint first.
    # A short stroke on a four-corner floor should not visit a million
    # pixels for every dab.
    basis=coords[1:,:2]-coords[0,:2]
    area=basis[0,0]*basis[1,1]-basis[1,0]*basis[0,1]
    if abs(area)>1.e-8 and np.prod(hi-lo)>4096:
        inverse=np.array([[basis[1,1],-basis[0,1]],[-basis[1,0],basis[0,0]]])/area
        corners=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])
        box=a+(corners-coords[0,:2]) @ inverse @ np.array([b-a,c-a])
        lo=np.maximum(lo,np.floor(box.min(axis=0)).astype(int)-1)
        hi=np.minimum(hi,np.ceil(box.max(axis=0)).astype(int)+1)
    if (hi<lo).any():
        return
    d=b-a
    e=c-a
    det=d[0]*e[1]-d[1]*e[0]
    if abs(det)<1.e-10:
        return
    for y0 in range(lo[1],hi[1]+1,96):
        y,x=np.mgrid[y0:min(hi[1]+1,y0+96),lo[0]:hi[0]+1]
        px=x-a[0]
        py=y-a[1]
        h=(px*e[1]-py*e[0])/det
        k=(py*d[0]-px*d[1])/det
        take=(h>=-1.e-6)&(k>=-1.e-6)&(h+k<=1.000001)
        if take.any():
            p=coords[0]+h[take,None]*d3(coords,1)+k[take,None]*d3(coords,2)
            yield y[take],x[take],p


def d3(arr,i):
    return arr[i]-arr[0]


def previous(obj):
    for m in obj.data.materials:
        if m and m.node_tree:
            node=m.node_tree.nodes.get(NODE)
            if node and node.image:
                return node.image


def rasterize(obj,surf,field,path):
    image=getattr(field.tex,'image',None)
    if not image:
        raise ValueError("Select a photographic brush for Material Paint")
    uv=source_layer(surf)
    uv_name=uv.name
    source=thumbnail(image,min(1024,max(image.size)))
    mask=np.zeros((SIZE,SIZE),dtype='f')
    rgb=np.zeros((SIZE,SIZE,3),dtype='f')
    # Compute coverage on the undeformed mesh. Subsequent local tessellation
    # interpolates this UV chart, so Paint + Sculpt stay aligned.
    triangles=surf.bm.calc_loop_triangles()
    for c,n in path:
        u,v=axes(n)
        faces=patch(surf,c,n,field.radius)
        mat=np.array([u[:],v[:],n[:]]).T/field.radius
        for tri in triangles:
            if tri[0].face not in faces:
                continue
            coords=np.array([(l.vert.co-c)[:] for l in tri]) @ mat
            tc=np.array([l[uv].uv[:] for l in tri])
            for ys,xs,q in pixels(tc,coords):
                x,y,z=q.T
                near=(abs(x)<1.01)&(abs(y)<1.01)&(abs(z)<.92)
                if not near.any():
                    continue
                ys,xs=ys[near],xs[near]
                x,y,z=x[near],y[near],z[near]
                a,b=field.texcoords(x,y)
                rgba,inside=sample(source,a,b,field.repeat)
                opacity=field.opacity*field.coverage(x,y)*inside*rgba[:,3]*np.clip((.92-abs(z))*2.5,0,1)
                valid=opacity>mask[ys,xs]
                mask[ys[valid],xs[valid]]=opacity[valid]
                rgb[ys[valid],xs[valid]]=rgba[valid,:3]
    if not mask.any():
        raise ValueError("No paint coverage. Use a non-overlapping UV chart in the 0–1 tile")
    out=np.zeros((SIZE,SIZE,4),dtype='f')
    prior=previous(obj)
    if prior and tuple(prior.size)==(SIZE,SIZE):
        prior.pixels.foreach_get(out.ravel())
    back=out[:,:,3]*(1-mask)
    alpha=mask+back
    out[:,:,:3]=(rgb*mask[:,:,None]+out[:,:,:3]*back[:,:,None])/np.maximum(1.e-7,alpha[:,:,None])
    out[:,:,3]=alpha
    return uv_name,out


def attach(obj,canvas):
    name,rgba=canvas
    im=bpy.data.images.new(obj.name+" • ObjectCast",width=SIZE,height=SIZE,alpha=True)
    im['oc4_canvas']=True
    im.alpha_mode='STRAIGHT'
    im.pixels.foreach_set(rgba.ravel())
    im.update()
    im.pack()
    slots=obj.data.materials
    if not slots:
        slots.append(None)
    for i,original in enumerate(list(slots)):
        m=original.copy() if original else bpy.data.materials.new(obj.name+" • Paint")
        if not m.node_tree:
            m.use_nodes=True
        m['oc4_canvas']=True
        slots[i]=m
        nt=m.node_tree
        nodes=nt.nodes
        tex=nodes.get(NODE)
        if tex is not None:
            tex.image=im
            continue
        output=next((x for x in nodes if x.type=='OUTPUT_MATERIAL' and x.is_active_output),None)
        if not output:
            output=nodes.new('ShaderNodeOutputMaterial')
        socket=output.inputs['Surface']
        old=socket.links[0].from_socket if socket.is_linked else None
        direct=old and old.node.type=='BSDF_PRINCIPLED'
        shader=old.node if direct else nodes.new('ShaderNodeBsdfPrincipled')
        x,y=shader.location
        tex=nodes.new('ShaderNodeTexImage')
        tex.name=NODE
        tex.label=NODE
        tex.image=im
        tex.location=(x-600,y+150)
        chart=nodes.new('ShaderNodeUVMap')
        chart.uv_map=name
        chart.location=(x-830,y+150)
        nt.links.new(chart.outputs[0],tex.inputs[0])
        if direct:
            base=shader.inputs['Base Color']
            mix=nodes.new('ShaderNodeMixRGB')
            mix.location=(x-280,y+130)
            mix.inputs[1].default_value=base.default_value
            if base.is_linked:
                nt.links.new(base.links[0].from_socket,mix.inputs[1])
            nt.links.new(tex.outputs['Alpha'],mix.inputs[0])
            nt.links.new(tex.outputs['Color'],mix.inputs[2])
            nt.links.new(mix.outputs[0],base)
        else:
            nt.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
            if old:
                mix=nodes.new('ShaderNodeMixShader')
                mix.location=(output.location.x-210,output.location.y)
                nt.links.new(old,mix.inputs[1])
                nt.links.new(shader.outputs[0],mix.inputs[2])
                nt.links.new(tex.outputs['Alpha'],mix.inputs[0])
                nt.links.new(mix.outputs[0],socket)
            else:
                nt.links.new(shader.outputs[0],socket)
    return im


def free_canvas(mesh):
    """Discard only abandoned, add-on-owned intermediate paint buffers."""
    if mesh.users or not mesh.get("oc4_canvas"):
        return
    mats=set(m for m in mesh.materials if m and m.get("oc4_canvas"))
    bpy.data.meshes.remove(mesh)
    for m in mats:
        if m.users or not m.node_tree:
            continue
        node=m.node_tree.nodes.get(NODE)
        im=node.image if node and node.type=='TEX_IMAGE' else None
        bpy.data.materials.remove(m)
        if im and not im.users and im.get("oc4_canvas"):
            bpy.data.images.remove(im)
