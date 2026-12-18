"""Local face insertion. Coordinates are world space while editing.
The source mesh, corner data and the first rest pose stay independent.
"""
import bmesh
import math
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree
from collections import defaultdict


def axes(normal):
    u = Vector((1, 0, 0)) if abs(normal.x) < .92 else Vector((0, 1, 0))
    u = (u - normal * u.dot(normal)).normalized()
    return u, normal.cross(u)


def validate_target(obj):
    if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT' or not obj.data.polygons:
        raise ValueError("Choose a mesh surface in Object Mode")
    if obj.data.shape_keys or any(m.type == 'MULTIRES' for m in obj.modifiers):
        raise ValueError("Use a copy without shape keys or Multires")
    if not obj.is_editable or not obj.data.is_editable:
        raise ValueError("Make the target local before editing")
    if abs(obj.matrix_world.to_3x3().determinant()) < 1e-13:
        raise ValueError("Target scale must be nonzero")


def stats(data):
    return len(data.vertices), len(data.loops) - 2 * len(data.polygons)


class Surface:
    def __init__(self, obj, data=None):
        validate_target(obj)
        self.m = obj.matrix_world.copy()
        self.inv = self.m.inverted()
        bm = self.bm = bmesh.new()
        bm.from_mesh(data or obj.data)
        self.generated = bm.verts.layers.int.get('.oc4_added') or bm.verts.layers.int.new('.oc4_added')
        self.rest = bm.verts.layers.float_vector.get('.oc4_rest')
        if self.rest is None:
            self.rest = bm.verts.layers.float_vector.new('.oc4_rest')
            for v in bm.verts:
                v[self.rest] = v.co
        bm.transform(self.m)
        bm.normal_update()
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        self.tree = BVHTree.FromBMesh(bm)

    def close(self):
        self.bm.free()

    def write(self, mesh):
        self.bm.transform(self.inv)
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        mesh.update()

    def nearby(self, center, radius):
        return {self.bm.faces[i] for _, _, i, _ in self.tree.find_nearest_range(center, radius)}

    def refine(self, seeds, edges=(), rings=()):
        """Seeds are (face, position on face, exclusion radius). A seed near
        an edge is inserted ON that edge and shared by both polygons. Triangulate
        in each parent face's plane, inheriting material and per-loop data.
        """
        bm = self.bm
        interior = defaultdict(list)
        cuts = defaultdict(list)
        touched = set()
        for e, t, gap in edges:
            cuts[e].append((t, gap))
        for f, p, gap in seeds:
            if any((v.co-p).length_squared < gap*gap for v in f.verts):
                continue
            nearest = None
            d2 = (.62 * gap)**2
            for e in f.edges:
                a, b = e.verts
                delta = b.co - a.co
                l2 = delta.length_squared
                if l2 < 1e-20:
                    continue
                t = (p-a.co).dot(delta) / l2
                if 0 < t < 1:
                    d = (a.co + t*delta - p).length_squared
                    if d < d2:
                        d2, nearest = d, (e, t)
            if nearest:
                cuts[nearest[0]].append((nearest[1], gap))
            else:
                interior[f].append((p, gap))

        # A very coarse receiving face also needs a graded *flat* surround.
        # Otherwise the Delaunay hull would fan all the way to its corners.
        for f,items in interior.items():
            if (len(items)<100 and not rings) or len(f.verts)>8:
                continue
            from .contact import padding
            import numpy as np
            u,w=axes(f.normal)
            origin=f.verts[0].co.copy()
            outline=np.array([((a.co-origin).dot(u),(a.co-origin).dot(w)) for a in f.verts])
            coords=[Vector(((p-origin).dot(u),(p-origin).dot(w))) for p,g in items]
            hull=geometry.convex_hull_2d(coords)
            if len(hull)<3:
                continue
            ring=np.array([coords[i][:] for i in hull])
            span=float(np.ptp(ring,axis=0).max())
            broad=float(np.ptp(outline,axis=0).max())
            if span<=1.e-7 or broad<span*.8:
                continue
            for q,d in padding(outline,ring,span):
                items.append((origin+u*q[0]+w*q[1],span*.018))
            for e in f.edges:
                count=math.ceil(e.calc_length()/max(span*.14,broad*.1))
                if e.is_boundary:
                    cuts[e].extend((j/count,span*.027) for j in range(1,count))
        for e, samples in cuts.items():
            a, b = e.verts
            length = e.calc_length()
            if not length:
                continue
            prev = 0.
            for t, gap in sorted(samples):
                if min(t-prev, 1-t) * length < gap * .88:
                    continue
                touched.update(e.link_faces)
                _, a = bmesh.utils.edge_split(e, a, (t-prev)/(1-prev))
                a[self.generated] = 1
                prev = t

        touched.update(interior)
        result = set()
        for f in touched:
            vs = list(f.verts)
            result.update(vs)
            if not interior[f] and len(vs) == 3:
                continue
            f.normal_update()
            if f.normal.length_squared < .1:
                raise ValueError("Degenerate face near contact. Clean up the surface first")
            u, w = axes(f.normal)
            origin = vs[0].co.copy()

            def xy(p):
                q = p - origin
                return Vector((q.dot(u), q.dot(w)))

            coords = [xy(v.co) for v in vs]
            size = max(q.length for q in coords)
            eps = max(size * 1.0e-7, 1.e-10)
            outer = len(coords)
            new = []
            for p, gap in interior[f]:
                if len(vs) != 3 and any((v.co-p).length_squared < (.53*gap)**2 for v in vs):
                    continue
                coords.append(xy(p))
                new.append(p)
            if outer == 3 and not new:
                continue
            constraints = []
            for parent,ring in rings:
                if parent != f:
                    continue
                indices = []
                for q in ring:
                    q2 = xy(q)
                    k = min(range(outer,len(coords)),key=lambda i:(coords[i]-q2).length_squared)
                    if (coords[k]-q2).length > eps*5:
                        break
                    indices.append(k)
                if len(indices)==len(ring):
                    constraints.extend((indices[i-1],j) for i,j in enumerate(indices))
            points, _, tris, ids, _, _ = geometry.delaunay_2d_cdt(
                coords, constraints, [list(range(outer))], 1, eps, True)
            # Reject an ambiguous outline rather than emitting a T-junction.
            if any(not src or sum(i < outer for i in src) > 1 for src in ids):
                raise ValueError("Ambiguous face boundary. Merge duplicate vertices first")
            if len(tris) != 2*len(points)-outer-2:
                raise ValueError("Cannot triangulate this surface safely")
            verts = []
            for src in ids:
                i = min(src)
                if i < outer:
                    v = vs[i]
                else:
                    v = bm.verts.new(new[i-outer])
                    v.copy_from_face_interp(f)
                    v[self.generated] = 1
                    result.add(v)
                verts.append(v)
            for tri in tris:
                if len(tri) != 3:
                    raise ValueError("Invalid local triangle")
                face = bm.faces.new([verts[i] for i in tri], f)
                face.material_index = f.material_index
                face.smooth = f.smooth
                for loop in face.loops:
                    loop.copy_from_face_interp(f, False, False)
            bm.faces.remove(f)
        return result

    def simplify(self, verts, tolerance):
        """Dissolve only our own redundant points in locally flat fans.
        Protect open borders, hard edges, material boundaries and UV seams.
        """
        bm = self.bm
        bm.normal_update()
        uvs = list(bm.loops.layers.uv.values())
        removed = 0
        pool = {v for v in verts if v.is_valid and v[self.generated]}
        for _ in range(5):
            skip = set()
            drop = []
            for v in pool:
                if v in skip or not v.is_manifold or v.is_boundary or len(v.link_edges) > 12:
                    continue
                if any(e.seam or not e.smooth for e in v.link_edges):
                    continue
                n = v.normal
                if n.length_squared < .8 or any(f.normal.dot(n) < .998 for f in v.link_faces):
                    continue
                if any(abs((e.other_vert(v).co-v.co).dot(n)) > tolerance for e in v.link_edges):
                    continue
                if len({f.material_index for f in v.link_faces}) > 1:
                    continue
                if any(len({tuple(round(x, 5) for x in l[layer].uv) for l in v.link_loops}) > 1
                       for layer in uvs):
                    continue
                drop.append(v)
                skip.update(e.other_vert(v) for e in v.link_edges)
            if not drop:
                break
            pool.difference_update(drop)
            removed += len(drop)
            bmesh.ops.dissolve_verts(bm, verts=drop, use_face_split=False, use_boundary_tear=False)
            pool = {v for v in pool if v.is_valid}
            ngons = {f for v in pool for f in v.link_faces if len(f.verts) > 3}
            if ngons:
                bmesh.ops.triangulate(bm, faces=list(ngons), ngon_method='BEAUTY')
            bm.normal_update()
        return removed


def projected_reference(obj, dg, origin, u, v, n):
    if not obj or obj.type != 'MESH':
        raise ValueError("Choose a mesh reference")
    ev = obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    try:
        points = []
        for vertex in mesh.vertices:
            p = ev.matrix_world @ vertex.co - origin
            points.append(Vector((p.dot(u), p.dot(v), p.dot(n))))
        tris = [tuple(t.vertices) for t in mesh.loop_triangles]
        if not tris:
            raise ValueError("Empty reference")
        return points, tris, BVHTree.FromPolygons(points, tris, all_triangles=True)
    finally:
        ev.to_mesh_clear()
