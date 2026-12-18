"""Stroke transaction. One BMesh load, one acceleration structure and one
mesh write per complete stroke. No mesh writes on hover or mouse movement.
"""
import math
import numpy as np
from mathutils import Vector
from .mesh import axes


def patch(surface, center, normal, radius):
    nearby = surface.nearby(center,radius*1.08)
    hit = surface.tree.find_nearest(center)
    if hit[0] is None:
        return set()
    first = surface.bm.faces[hit[2]]
    todo = [first]
    found = set()
    while todo:
        f = todo.pop()
        if f in found or f not in nearby or f.normal.dot(normal) < -.1:
            continue
        found.add(f)
        for e in f.edges:
            for adj in e.link_faces:
                if adj not in found and adj in nearby:
                    todo.append(adj)
    return found


class Spacing:
    """Exclude redundant points over the complete drag, including overlaps."""
    def __init__(self, distance):
        self.step = distance
        self.buckets = {}

    def key(self,p):
        s = self.step
        return (math.floor(p.x/s),math.floor(p.y/s),math.floor(p.z/s))

    def add(self,p):
        self.buckets.setdefault(self.key(p),[]).append(p.copy())

    def near(self,p):
        a,b,c = self.key(p)
        d = self.step**2
        for x in (a-1,a,a+1):
            for y in (b-1,b,b+1):
                for z in (c-1,c,c+1):
                    for q in self.buckets.get((x,y,z),()):
                        if (p-q).length_squared < d:
                            return True
        return False


def sculpt(surface, field, path):
    if field.strength <= 0 or (field.depth <= 0 and field.kind not in {'RESTORE','FLATTEN','SMOOTH'}):
        return 0
    R = field.radius
    stamps = field.candidates()
    if not stamps and field.kind not in {'SMOOTH','RESTORE','FLATTEN'}:
        return 0
    nearby = set()
    seeds, edges = [], []
    frames = []
    space = Spacing(R*field.gap)
    for c,n in path:
        faces = patch(surface,c,n,R)
        if not faces:
            continue
        u,v = axes(n)
        frames.append((c,n,u,v))
        projected = Spacing(R*field.gap)
        def flat(p):
            return p-n*(p-c).dot(n)
        for f in faces:
            for vert in f.verts:
                if stamps:
                    projected.add(flat(vert.co))
                if vert not in nearby:
                    nearby.add(vert)
                    if stamps:
                        space.add(vert.co)
        if not stamps:
            continue
        # Catch existing long edges crossing the stroke, even if there are
        # no vertices inside. Split shared edges, never duplicate boundaries.
        for edge in {e for f in faces for e in f.edges}:
            a,b = (vert.co for vert in edge.verts)
            ab = b-a
            d = flat(b)-flat(a)
            L = d.length
            if L < R*.20:
                continue
            if L < R*.65 and all(v[surface.generated] for v in edge.verts):
                # Coarse chords through a quiet patch are already supported
                # by the analyzed seeds. Do not fill them on a second dab.
                continue
            mid = (c-a).dot(d)/(L*L)
            dist2 = (flat(a)+mid*d-c).length_squared
            if dist2 >= R*R:
                continue
            dt = math.sqrt(R*R-dist2)/L
            lo, hi = max(mid-dt,0),min(mid+dt,1)
            if lo >= hi:
                continue
            count = max(1,math.ceil((hi-lo)*L/(R*.081)))
            for i in range(count+1):
                t = lo+(hi-lo)*i/count
                p = a+t*ab
                if not projected.near(flat(p)) and not space.near(p):
                    edges.append((edge,t,R*field.gap*.96))
                    space.add(p)
                    projected.add(flat(p))
        for x,y in stamps:
            p = c+u*(x*R)+v*(y*R)
            if projected.near(p):
                continue
            q, _, idx, _ = surface.tree.ray_cast(p+n*(R*.86), -n, R*1.72)
            if q is None:
                continue
            f = surface.bm.faces[idx]
            if f not in faces or space.near(q):
                continue
            space.add(q)
            projected.add(p)
            seeds.append((f,q,R*field.gap*.96))
    if not frames:
        return 0
    if seeds or edges:
        nearby.update(surface.refine(seeds, edges))
    verts = list(nearby)
    if not verts:
        return 0

    pos = np.array([v.co[:] for v in verts])
    weights = np.zeros(len(verts))
    vecs = np.zeros_like(pos)
    mode = field.kind
    # Blend overlapping footprints once, so event frequency never multiplies
    # the applied depth. Stamps get one footprint per press.
    total = np.zeros(len(verts))
    for c,n,u,v in frames:
        rel = pos - c[:]
        count = np.flatnonzero(np.sum(rel*rel,axis=1) < (R*1.05)**2)
        if not len(count):
            continue
        q = rel[count]/R
        x,y,z = q @ u[:],q @ v[:],q @ n[:]
        h,mask,_ = field.values(x,y)
        mask *= np.clip((.92-abs(z))*2.5,0,1)
        weights[count] = np.maximum(weights[count],mask)
        total[count] += mask**2
        if mode == 'FLATTEN':
            h = -z*R
        else:
            h = h*field.depth
        vecs[count] += (h*mask**2)[:,None]*np.array(n[:])
    active = np.flatnonzero(weights > .0001)
    updates = {}
    for i in active:
        vert = verts[i]
        factor = field.strength*weights[i]
        delta = Vector(vecs[i]/max(total[i],1.e-12))
        if mode == 'RESTORE':
            delta = surface.m @ vert[surface.rest] - vert.co
        elif mode in {'SMOOTH','BLEND','FINISH'}:
            normal = vert.normal.normalized()
            neighbors = [e.other_vert(vert).co-vert.co for e in vert.link_edges]
            good = [d for d in neighbors if 1e-8 < d.length < R*.45]
            # Normal-only relaxation avoids shrinkage along open borders.
            relax = Vector()
            if good and normal.length_squared > .8:
                weighted = [1/d.length for d in good]
                relax = normal * (sum(d.dot(normal)*w for d,w in zip(good,weighted))/sum(weighted))
            if mode == 'SMOOTH':
                delta = relax*.88
            elif mode == 'BLEND':
                delta = relax*.68+delta*.35
            else:
                delta = relax*.38+delta
        if delta.length_squared > 1.e-20:
            updates[vert] = delta*factor
    for vert,d in updates.items():
        vert.co += d
    # Shade the inserted relief continuously without touching remote faces.
    if stamps:
        for f in {f for v in updates for f in v.link_faces}:
            if all(v[surface.generated] for v in f.verts):
                f.smooth = True
    if mode in {'SMOOTH','RESTORE','FLATTEN','BLEND'}:
        surface.simplify([verts[i] for i in active], R*.0008)
    return len(updates)
