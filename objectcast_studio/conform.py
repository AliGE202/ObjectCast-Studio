"""Adaptive contact sampling in target-local Z, as in ObjectCast V1."""
import math
from mathutils import Vector, geometry
from .mesh import projected_reference, axes
from .contact import transfer


def convex_mesh(points, triangles, eps):
    # A closed mesh with consistently oriented convex dihedrals has a
    # directly projectable silhouette. Avoids raster edges on boxes and balls.
    if len(points)>5000:
        return False
    center = sum(points,Vector())/len(points)
    edges = {}
    for a,b,c in triangles:
        for i,j,k in ((a,b,c),(b,c,a),(c,a,b)):
            other = edges.pop((j,i),None)
            if other is None:
                edges[i,j] = k
            else:
                p = points[i]
                n = (points[j]-p).cross(points[k]-p).normalized()
                if (center-p).dot(n)>0:
                    n.negate()
                if (points[other]-p).dot(n)>eps:
                    return False
    return not edges


def hull_points(candidates, scale):
    points = [Vector(p) for p in sorted(set(candidates))]
    if len(points) < 3:
        return []
    ring = [points[i] for i in geometry.convex_hull_2d(points)]
    # Remove nearly collinear hits from the split diagonals of planar sides.
    while len(ring)>3:
        for i,p in enumerate(ring):
            a,b = ring[i-1],ring[(i+1)%len(ring)]
            if (p-a).length < scale*.001 or abs((p-a).cross(b-a)) < (b-a).length*scale*.0001:
                ring.pop(i)
                break
        else:
            break
    return ring


def conform(surf, ref, dg, mode, strength):
    n = (surf.m.to_3x3() @ Vector((0, 0, 1))).normalized()
    exact = transfer(surf,ref,dg,mode,strength,n)
    if exact is not None:
        return exact
    u, v = axes(n)
    origin = ref.matrix_world.translation.copy()
    pts, tris, tree = projected_reference(ref, dg, origin, u, v, n)
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    width, length, height = [b-a for a, b in zip(lo, hi)]
    span = max(width, length)
    if min(width, length, height) < 1e-7 or not strength:
        return 0
    eps = max(span, height)*1e-5
    center = Vector([(a+b)*.5 for a,b in zip(lo, hi)])
    world_c = origin + u*center.x + v*center.y + n*center.z
    nearest = surf.tree.find_nearest(world_c)[0]
    if nearest is None:
        return 0
    floor = (nearest-origin).dot(n)
    # Establish the press direction and the approximate contact plane.
    # A tangent tool receives a small preload, fading out just above contact.
    press = mode == 'PRESS'
    lift = mode == 'LIFT'
    gap = lo[2]-floor if press else floor-hi[2]
    bias = max(0., height*.055 - max(-gap, 0.)*.55 - max(gap, 0.)*3) if press or lift else 0.
    up = Vector((0, 0, 1))
    cache = {}

    def skin(x, y):
        key = (x, y)
        if key in cache:
            return cache[key]
        a = tree.ray_cast((x, y, lo[2]-eps), up, height+eps*2)[0]
        b = tree.ray_cast((x, y, hi[2]+eps), -up, height+eps*2)[0] if a else None
        result = None if a is None or b is None else (a.z, b.z)
        cache[key] = result
        return result

    def offset(x, y, z):
        bounds = skin(x, y)
        if not bounds:
            return 0.
        a, b = bounds
        if press:
            return min(0., a-z-bias) if z <= b+eps else 0.
        if lift:
            return max(0., b-z+bias) if z >= a-eps else 0.
        if mode == 'SHAPE':
            return -.5*(b-a)
        return max(0., b-z)

    # Direct reference samples and intersection polylines. Retain silhouette
    # corners, even on a cutter with only eight vertices.
    raw = []
    level = floor + (bias if press else -bias)
    stride = max(1, math.ceil(len(pts)/4400))
    for p in pts[::stride]:
        bounds = skin(p.x, p.y)
        if bounds and ((press and abs(p.z-bounds[0]) < eps*4 and p.z < level) or
                       (not press and abs(p.z-bounds[1]) < eps*4 and (not lift or p.z > level))):
            raw.append((p.x, p.y))
        if len(pts) < 250:
            raw.append((p.x, p.y))
    if press or lift:
        for tri in tris[::stride]:
            a = pts[tri[-1]]
            for i in tri:
                b = pts[i]
                if (a.z <= level) != (b.z <= level):
                    t = (level-a.z)/(b.z-a.z)
                    raw.append((a.x+(b.x-a.x)*t, a.y+(b.y-a.y)*t))
                a = b

    # Bracket discontinuities independently of source tessellation. Two
    # closely spaced rows retain vertical sides without splitting distant faces.
    def base(x, y):
        start = origin + u*x + v*y + n*(max(hi[2], floor)+eps*4)
        p, normal, idx, _ = surf.tree.ray_cast(start, -n)
        if p is None or abs(normal.dot(n)) < .035:
            return None
        return surf.bm.faces[idx], p

    def sample(x, y):
        hit = base(x, y)
        if not hit:
            return 0.
        return offset(x, y, (hit[1]-origin).dot(n))

    size = min(width, length)
    grid = 20
    step = size/grid
    margin = .007*size
    outline = []
    extra = []
    count_x, count_y = min(60, round(width/step)), min(60, round(length/step))
    X = [lo[0]+width*i/count_x for i in range(-1, count_x+2)]
    Y = [lo[1]+length*i/count_y for i in range(-1, count_y+2)]
    grid_d = [[sample(x, y) for x in X] for y in Y]
    for j, y in enumerate(Y):
        for i, x in enumerate(X):
            value = grid_d[j][i]
            if value and i and j and i < len(X)-1 and j < len(Y)-1:
                avg = (grid_d[j][i-1]+grid_d[j][i+1]+grid_d[j-1][i]+grid_d[j+1][i])*.25
                if abs(value-avg) > height*.006:
                    extra.append((x,y))
            for ii, jj in ((i-1,j), (i,j-1)):
                if ii < 0 or jj < 0 or bool(value) == bool(grid_d[jj][ii]):
                    continue
                ax, ay, bx, by = x, y, X[ii], Y[jj]
                if not value:
                    ax, ay, bx, by = bx, by, ax, ay
                for _ in range(7):
                    mx, my = .5*(ax+bx), .5*(ay+by)
                    if sample(mx, my):
                        ax, ay = mx, my
                    else:
                        bx, by = mx, my
                dx, dy = (bx-ax)*128, (by-ay)*128
                norm = max(math.hypot(dx, dy), eps)
                dx, dy = dx/norm, dy/norm
                outline.append((ax-dx*margin*.42, ay-dy*margin*.42))
                outer = size*.12 if mode == 'WRAP' else margin
                outline.append((bx+dx*outer, by+dy*outer))

    # Pair vertices at sharp corners where grid probes can miss the apex.
    corner = []
    for x,y in raw:
        if len(raw) > 550 and abs(offset(x,y,floor)) < height*.02:
            continue
        vals = [(x+dx*margin*.6, y+dy*margin*.6) for dx,dy in ((1,1),(-1,-1),(1,-1),(-1,1))]
        ds = [offset(xx, yy, floor) for xx,yy in vals]
        if max(ds)-min(ds) > height*.09 and not all(ds):
            for (xx,yy),d in zip(vals,ds):
                if d or mode != 'WRAP':
                    corner.append((xx,yy))
    # On an uninterrupted plane, clip the convex reference at the plane.
    # Paired homothetic rings define a crisp wall with no samples in its
    # flat interior. This reduces an ordinary box stamp to just eight points.
    nearface = base(center.x,center.y)
    direct = False
    rings = []
    if nearface and convex_mesh(pts,tris,eps):
        f0 = nearface[0]
        planar = all(abs((a.co-origin).dot(n)-floor) < eps for a in f0.verts)
        clipped = [(p.x,p.y) for p in pts if mode=='SHAPE' or (p.z <= level if press else p.z >= level)]
        if planar and clipped:
            for tri in tris:
                a = pts[tri[-1]]
                for i in tri:
                    b = pts[i]
                    if (a.z <= level) != (b.z <= level):
                        p = a.lerp(b,(level-a.z)/(b.z-a.z))
                        clipped.append((p.x,p.y))
                    a = b
            hull = hull_points(clipped,size)
            if hull:
                pivot = sum(hull,Vector((0.,0.)))/len(hull)
                factor = 1.24 if mode=='WRAP' else 1.002
                outside = [pivot+(p-pivot)*factor for p in hull]
                if all((h:=base(*p)) and h[0]==f0 for p in outside):
                    direct = True
                    inside = [pivot+(p-pivot)*.999 for p in hull]
                    rim = [tuple(p) for p in outside]
                    rings.append((f0,[base(*p)[1] for p in outside]))
                    for p in inside:
                        if abs(offset(p.x,p.y,floor))>height*.01:
                            rim.append(tuple(p))
                    if len(rim)==2*len(outside):
                        rings.append((f0,[base(*p)[1] for p in inside]))
                    # Retain true skin vertices away from the contact rim.
                    keep = []
                    for p in pts:
                        if (press and p.z>=level-eps) or (not press and p.z<=level+eps):
                            continue
                        bounds = skin(p.x,p.y)
                        if not bounds or abs(p.z-bounds[0 if press else 1])>eps*3:
                            continue
                        if any((p.xy-q).length < size*.009 for q in hull):
                            continue
                        keep.append((p.x,p.y))
                    raw,extra,corner,outline = keep,[],[],rim

    seeds = []
    seen = set()
    changed = False
    cell = size*(.0002 if direct else .004)
    for group, distance in ((corner,.003), (outline,.0004 if direct else .004), (raw,.007), (extra,.016)):
        for x, y in group:
            key = (round(x/cell), round(y/cell))
            if key in seen:
                continue
            seen.add(key)
            hit = base(x, y)
            if hit is None:
                continue
            face, p = hit
            d = offset(x, y, (p-origin).dot(n))
            if abs(d) > eps:
                changed = True
            elif group is raw and mode == 'WRAP':
                continue
            seeds.append((face, p, distance*size))

    radius = math.sqrt(width*width + length*length + height*height)*.65
    faces = surf.nearby(world_c if press or lift else nearest, radius)
    verts = {pt for f in faces for pt in f.verts}
    # Edges crossing the footprint (including a diagonal through two large
    # triangles) require their own contact brackets.
    splits = []
    for edge in {e for f in faces for e in f.edges}:
        a, b = (vert.co-origin for vert in edge.verts)
        d = b-a
        dx, dy = d.dot(u), d.dot(v)
        x, y = a.dot(u), a.dot(v)
        L = math.hypot(dx,dy)
        if L < size*.027:
            continue
        mid = ((center.x-x)*dx+(center.y-y)*dy)/(L*L)
        start = max(0., mid-radius/L)
        end = min(1., mid+radius/L)
        if end <= start:
            continue
        def along(t):
            return offset(x+t*dx,y+t*dy,a.dot(n)+t*d.dot(n))
        count = min(96,max(2,math.ceil((end-start)*L/(size*.05))))
        prev, last = start, along(start)
        for i in range(1,count+1):
            t = start+(end-start)*i/count
            cur = along(t)
            if bool(cur) != bool(last):
                left, right = prev,t
                for _ in range(8):
                    m = (left+right)*.5
                    if bool(along(m)) == bool(cur):
                        right = m
                    else:
                        left = m
                for val in (left-margin*.55/L,right+margin*.55/L):
                    if 0 < val < 1:
                        splits.append((edge,val,size*.003))
            if cur and abs(cur-last) > height*.002:
                splits.append((edge,t,size*.018))
            prev,last = t,cur
    if changed or splits:
        verts.update(surf.refine(seeds, splits, rings))
    moved = 0
    for vert in verts:
        q = vert.co-origin
        delta = offset(q.dot(u),q.dot(v),q.dot(n))
        if abs(delta) > eps:
            vert.co += n*(delta*strength)
            moved += 1
    if moved:
        if not direct:
            surf.simplify(verts, size*.00022)
        # A smooth rim normal must not bleed across remote planar faces.
        surf.bm.normal_update()
        for f in {f for a in verts if a.is_valid for f in a.link_faces}:
            if f.smooth and abs(f.normal.dot(n))>.999999:
                if any(a[surf.generated] for a in f.verts):
                    f.smooth = False
    return moved
