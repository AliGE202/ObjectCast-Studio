"""Transfer the actual clipped reference shell into a containing planar face.

The footprint is an explicit constrained hole. The rim is shared by reference
faces and the graded exterior triangulation. No ray envelope is used inside.
"""
import math
import numpy as np
import bmesh
from mathutils import Vector,geometry
from .mesh import axes


def ordered_loop(edges):
    neighbors={}
    for e in edges:
        a,b=e.verts
        neighbors.setdefault(a,[]).append(b)
        neighbors.setdefault(b,[]).append(a)
    if not neighbors or any(len(x)!=2 for x in neighbors.values()):
        return []
    start=next(iter(neighbors))
    loop=[start]
    prev=None
    while True:
        cur=loop[-1]
        a,b=neighbors[cur]
        nxt=b if a==prev else a
        if nxt==start:
            return loop if len(loop)==len(neighbors) else []
        if len(loop)>=len(neighbors):
            return []
        prev=cur
        loop.append(nxt)


def polygon_distance(xy,outline):
    """Positive outside, negative inside, closed polygon in 2D."""
    x,y=xy.T
    inside=np.zeros(len(x),dtype=bool)
    best=np.full(len(x),np.inf)
    a=outline[-1]
    for b in outline:
        dx,dy=b-a
        px,py=x-a[0],y-a[1]
        if dy:
            inside ^= ((a[1]>y)!=(b[1]>y)) & (px < py*dx/dy)
        t=np.clip((px*dx+py*dy)/max(dx*dx+dy*dy,1.e-20),0,1)
        best=np.minimum(best,(px-t*dx)**2+(py-t*dy)**2)
        a=b
    return np.sqrt(best)*np.where(inside,-1,1)


def padding(outline,ring,span):
    """Graded Steiner sampling. Distance bands prevent fans to remote corners."""
    lo=ring.min(axis=0)
    hi=ring.max(axis=0)
    spacing=span*.061
    outer_span=np.ptp(outline,axis=0).max()
    samples=[]
    start=0.
    for stage in range(16):
        stop=start+spacing*2.6
        x0,y0=np.maximum(lo-stop,outline.min(axis=0))
        x1,y1=np.minimum(hi+stop,outline.max(axis=0))
        dy=spacing*.8660254
        y,x=np.mgrid[y0:y1:dy,x0:x1:spacing]
        x[1::2]+=spacing*.5
        p=np.stack((x.ravel(),y.ravel()),axis=1)
        d=polygon_distance(p,ring)
        ok=(d>start+spacing*.52)&(d<stop)&(polygon_distance(p,outline)<-spacing*.48)
        samples.extend(zip(p[ok],d[ok]))
        if stop>outer_span*1.5:
            break
        start=stop
        spacing*=1.65
    return samples


def shoulder_loops(ring,outline,span):
    """Exact parallel offsets of convex contours, retaining corner miters.
    Irregular concave boundaries use a distance field instead of folding a rim.
    """
    edges=np.roll(ring,-1,axis=0)-ring
    outward=np.stack((edges[:,1],-edges[:,0]),axis=1)
    outward/=np.linalg.norm(outward,axis=1)[:,None]
    prev=np.roll(outward,1,axis=0)
    turns=prev[:,0]*outward[:,1]-prev[:,1]*outward[:,0]
    if np.min(turns)<-1.e-4:
        return []
    bisector=(prev+outward)/np.maximum(.001,1.+np.sum(prev*outward,axis=1))[:,None]
    if np.max(np.linalg.norm(bisector,axis=1))>2:
        return []
    bands=[]
    for k in (.045,.090,.135):
        q=ring+bisector*(k*span)
        if np.max(polygon_distance(q,outline))>-span*.026:
            return []
        bands.append((q,k*span))
    return bands


def transfer(surf,ref,dg,mode,strength,n):
    if mode not in {'PRESS','LIFT'} or not strength:
        return None
    ev=ref.evaluated_get(dg)
    if not ev.data.polygons or len(ev.data.vertices)>16000:
        return None
    cut=bmesh.new()
    try:
        cut.from_mesh(ev.data)
        cut.transform(ev.matrix_world)
        if not cut.faces or any(not e.is_manifold for e in cut.edges):
            return None
        center=sum((v.co for v in cut.verts),Vector())/len(cut.verts)
        p0,normal,index,_=surf.tree.find_nearest(center)
        if p0 is None or abs(normal.dot(n))<.99999:
            return None
        parent=surf.bm.faces[index]
        if len(parent.verts)>64:
            return None
        u,v=axes(normal)
        def xy(p):
            return Vector(((p-p0).dot(u),(p-p0).dot(v)))
        footprint=np.array([xy(a.co)[:] for a in cut.verts])
        span=float(np.ptp(footprint,axis=0).max())
        if span<1e-6:
            return None
        if any(abs((a.co-p0).dot(n))>span*1e-6 for a in parent.verts):
            return None
        outline=np.array([xy(a.co)[:] for a in parent.verts])
        if np.max(polygon_distance(footprint,outline))>-span*.004:
            return None
        inward=-n if mode=='PRESS' else n
        height=[(a.co-p0).dot(inward) for a in cut.verts]
        if min(height)>=0 or max(height)<=span*1.e-6:
            return None
        # Keep planar box walls and floors planar, with regular support along
        # long sides. Subdivision is confined to the temporary reference shell.
        if len(cut.faces)<=12 and all(len(f.verts)==4 for f in cut.faces):
            bmesh.ops.subdivide_edges(cut,edges=list(cut.edges),cuts=6,use_grid_fill=True)
        bmesh.ops.bisect_plane(cut,geom=list(cut.verts)+list(cut.edges)+list(cut.faces),
            plane_co=p0,plane_no=inward,dist=span*1.e-7,clear_inner=True)
        rim=ordered_loop([e for e in cut.edges if e.is_boundary])
        if len(rim)<3 or any(abs((a.co-p0).dot(inward))>span*1.e-4 for a in rim):
            return None
        if any(len(f.verts)>4 for f in cut.faces):
            bmesh.ops.triangulate(cut,faces=[f for f in cut.faces if len(f.verts)>4])
        cut.normal_update()
        # Reject isolated shells and non-orientable input before editing.
        reached=set()
        todo=[rim[0]]
        while todo:
            a=todo.pop()
            if a not in reached:
                reached.add(a)
                todo.extend(e.other_vert(a) for e in a.link_edges)
        if any(a not in reached and a.link_faces for a in cut.verts):
            return None
        ring=np.array([xy(a.co)[:] for a in rim])
        if np.min(np.linalg.norm(ring-np.roll(ring,1,axis=0),axis=1))<span*1e-6:
            return None
        if np.sum(ring[:,0]*np.roll(ring[:,1],-1)-ring[:,1]*np.roll(ring[:,0],-1)) < 0:
            rim.reverse()
            ring=ring[::-1].copy()
        bands=shoulder_loops(ring,outline,span)
        supports=[(q,d) for loop,d in bands for q in loop]
        if bands:
            supports.extend((p,d+bands[-1][1]) for p,d in padding(outline,bands[-1][0],span))
        else:
            supports.extend(padding(outline,ring,span))
        bm=surf.bm
        # Boundary supports are collinear. Only split free edges of the parent,
        # with no topology changes in neighboring faces.
        border=max(span*.145,np.ptp(outline,axis=0).max()*.098)
        for e in list(parent.edges):
            if not e.is_boundary:
                continue
            a=e.verts[0]
            count=math.ceil(e.calc_length()/border)
            for left in range(count,1,-1):
                _,a=bmesh.utils.edge_split(e,a,1./left)
                a[surf.generated]=1
        outer=list(parent.verts)
        coords=[xy(a.co) for a in outer]+[Vector(q) for q in ring]+[Vector(q) for q,d in supports]
        end=len(outer)+len(rim)
        loops=[list(range(len(outer))),list(range(len(outer),end))]
        constraints=[]
        for band in range(len(bands)):
            first=end+band*len(rim)
            constraints.extend((first+i,first+(i+1)%len(rim)) for i in range(len(rim)))
        points,_,tris,ids,_,ids_f=geometry.delaunay_2d_cdt(coords,constraints,loops,1,span*1.e-7,True)
        if len(points)!=len(coords) or any(len(src)!=1 for src in ids):
            raise ValueError("Non-simple contact outline. Check the reference mesh")
        # Harmonic interior coordinates transfer the initial UV chart onto
        # vertical walls, avoiding stacked UVs on an extruded box.
        uv_pos={a:xy(a.co) for a in reached}
        inner=reached-set(rim)
        for _ in range(14):
            buf={}
            for a in inner:
                adjacent=[uv_pos[e.other_vert(a)] for e in a.link_edges]
                avg=sum(adjacent,Vector((0.,0.)))/len(adjacent)
                buf[a]=uv_pos[a].lerp(avg,.55)
            uv_pos.update(buf)
        desired={}
        def vertex(q,co):
            a=bm.verts.new(p0+u*q[0]+v*q[1])
            a.copy_from_face_interp(parent)
            a[surf.generated]=1
            desired[a]=co
            return a
        mapping={}
        for a in reached:
            h=(a.co-p0).dot(inward)
            co=a.co+inward*(h*(strength-1))
            mapping[a]=vertex(uv_pos[a],co)
        ordered=outer+[mapping[a] for a in rim]
        for q,d in supports:
            # A low rounded shoulder, completely flat outside a narrow band.
            t=min(1.,d/(span*.135))
            rise=math.sin(math.pi*t)**2*span*.003*strength
            ordered.append(vertex(q,p0+u*q[0]+v*q[1]-inward*rise))
        byid=[ordered[src[0]] for src in ids]
        patch=[]
        def face(verts,smooth):
            f=bm.faces.new(verts,parent)
            f.material_index=parent.material_index
            f.smooth=smooth
            for l in f.loops:
                l.copy_from_face_interp(parent,False,False)
            patch.append(f)
            return f
        for tri,src in zip(tris,ids_f):
            if 0 in src and 1 not in src:
                face([byid[i] for i in tri],True)
        for f in cut.faces:
            face([mapping[a] for a in f.verts],parent.smooth or f.smooth)
        bm.faces.remove(parent)
        for a,co in desired.items():
            a.co=co
        bm.normal_update()
        bmesh.ops.recalc_face_normals(bm,faces=patch)
        # Orient to the existing sheet, including a mirrored target.
        if patch[0].normal.dot(normal)<0:
            bmesh.ops.reverse_faces(bm,faces=patch)
        bm.normal_update()
        if any(not a.link_faces for a in ordered):
            raise ValueError("Incomplete boundary triangulation")
        boundary={e for a in outer for e in a.link_edges if e.other_vert(a) in outer}
        for e in {e for f in patch for e in f.edges}:
            if e in boundary:
                continue
            if not e.is_manifold or not e.is_contiguous:
                raise ValueError("Inconsistent seam in reference shell")
            if e.calc_face_angle()>.62:
                e.smooth=False
        if any(f.calc_area()<span*span*1.e-12 for f in patch):
            raise ValueError("Degenerate triangle in reference contact")
        return len(inner)
    finally:
        cut.free()
