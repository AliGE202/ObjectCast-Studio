"""CPU texture analysis. No nodes, maps, baking, or third-party packages."""
import numpy as np
import math
from collections import OrderedDict
from .mesh import projected_reference
from mathutils import Vector

_cache = OrderedDict()


def thumbnail(image, side):
    w,h = image.size
    if w < 1 or h < 1:
        raise ValueError("Missing image. Reload or pack the source")
    pixels = np.empty(len(image.pixels), dtype='f')
    image.pixels.foreach_get(pixels)
    rgb = pixels.reshape(h, w, -1)
    # Area average before sampling. A 4K image costs no more vertices than 1K.
    sy, sx = max(1,h//side), max(1,w//side)
    if sx*sy > 1:
        ny,nx = h//sy,w//sx
        rgb = rgb[:ny*sy,:nx*sx].reshape(ny,sy,nx,sx,-1).mean(axis=(1,3))
    y = np.linspace(0,len(rgb)-1,side).round().astype(int)
    x = np.linspace(0,rgb.shape[1]-1,side).round().astype(int)
    return rgb[y[:,None],x].copy()


def blur(a, distance=1):
    p = np.pad(a, distance, mode='reflect')
    d = distance
    return (4*a+p[:-2*d,d:-d]+p[2*d:,d:-d]+p[d:-d,:-2*d]+p[d:-d,2*d:])*.125


def extremum(a, radius, operation):
    p = np.pad(a,radius,mode='reflect')
    h,w = a.shape
    return operation.reduce([p[y:y+h,x:x+w] for x in range(2*radius+1)
                             for y in range(2*radius+1)])


def coherent_relief(high,gain):
    """Perona-Malik diffusion. Transport detail along similar neighbors,
    stop at persistent jumps, and attenuate isolated color noise."""
    m=high/gain
    for _ in range(5):
        p=np.pad(m,1,mode='reflect')
        diff=np.stack((p[:-2,1:-1],p[2:,1:-1],p[1:-1,:-2],p[1:-1,2:]))-m
        m=m+.21*np.sum(diff/(1+(diff/.48)**2),axis=0)
    return gain*(.85*m+.15*blur(m,2))


class Texture:
    def __init__(self, image):
        rgb = thumbnail(image, 224)
        self.image = image
        lum = rgb[:,:,:3] @ np.array([.2126,.7152,.0722], 'f')
        lum = np.sqrt(np.maximum(lum,0))
        soft = blur(blur(lum))
        broad = blur(blur(blur(soft,3),6),11)
        # Suppress broad lighting gradients while retaining deep dark seams.
        mid = np.median(soft)
        high = .64*(soft-broad) + .36*(soft-mid) + .14*(lum-soft)
        gain = max(float(np.percentile(abs(high),97)), .027)
        # Persistent dark local outliers suggest narrow shadowed grooves.
        # Suppress color noise on the brighter plateaus of fractured soil.
        neg, pos = np.percentile(high, [2,98])
        self.grooves = -neg > 1.55*max(pos,.01)
        if self.grooves:
            # Black top-hat separates continuous narrow, dark grooves from
            # broad color changes. Enlarge their support before downsampling.
            rgb = thumbnail(image,512)
            lum = np.sqrt(np.maximum(0,rgb[:,:,:3] @ np.array([.2126,.7152,.0722],'f')))
            closed = extremum(extremum(lum,3,np.maximum),3,np.minimum)
            lines = np.maximum(closed-lum,0)
            # Require brighter neighbors on both sides along at least one
            # normal to a line. This rejects broad gradients and color steps.
            valley=np.zeros_like(lum)
            for dx,dy in ((3,0),(0,3),(2,2),(2,-2)):
                a=np.roll(lum,(dy,dx),(0,1))
                b=np.roll(lum,(-dy,-dx),(0,1))
                valley=np.maximum(valley,np.minimum(a,b)-lum)
            lines=np.sqrt(lines*valley)
            white = max(.032,float(np.percentile(lines,98.8)))
            lines = np.clip((lines/white-.19)*1.55,0,1.24)
            # Close one-sample interruptions, then soften the banks.
            connected=extremum(extremum(lines,1,np.maximum),1,np.minimum)
            lines=blur(.7*connected+.3*lines)
            high = -gain*lines
        else:
            base=coherent_relief(high,gain)
            # Fine aggregate is structurally different from a weathered slab.
            # Retain a bounded band of measured grain when it dominates the
            # large-scale signal. Constant-color images still produce zero.
            ratio=float(np.std(lum-soft))/max(.006,float(np.std(soft)))
            grain=np.clip((ratio-.42)*1.35,0.,1.)
            high=base+grain*(.50*(lum-soft)+.32*(high-base))
        self.h = np.clip(high/gain,-1.4,1.2)*rgb[:,:,3]
        self.color = rgb[:,:,:3]**.4545


def get_texture(image):
    if not image:
        raise ValueError("Import a PNG or JPEG brush first")
    key = (image.as_pointer(), image.name_full, image.filepath, tuple(image.size))
    if key not in _cache:
        _cache[key] = Texture(image)
        if len(_cache) > 8:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    return _cache[key]


class ObjectTexture:
    def __init__(self, obj, dg):
        X,Y,Z = [Vector(row) for row in ((1,0,0),(0,1,0),(0,0,1))]
        points, tris, tree = projected_reference(obj, dg, obj.matrix_world.translation, X,Y,Z)
        lo = [min(p[i] for p in points) for i in range(3)]
        hi = [max(p[i] for p in points) for i in range(3)]
        w = max(hi[0]-lo[0],hi[1]-lo[1])
        h = hi[2]-lo[2]
        if min(w,h) < 1.e-7:
            raise ValueError("Object brush requires a 3D mesh")
        a = np.zeros((97,97), dtype='f')
        for i in range(97):
            for j in range(97):
                x = (lo[0]+hi[0])*.5+(j-48)*w/78
                y = (lo[1]+hi[1])*.5+(i-48)*w/78
                hit = tree.ray_cast((x,y,hi[2]+h*.01), -Z)[0]
                if hit:
                    a[i,j] = .18+.82*(hit.z-lo[2])/h
        self.h = a
        self.color = np.repeat(a[:,:,None],3,axis=2)


def sample(a,x,y,repeat):
    # Bilinear filtering at the brush's rotated, scaled coordinates.
    m = len(a)-1
    x = .5+.5*x
    y = .5+.5*y
    inside = True if repeat else ((x>=0)&(y>=0)&(x<=1)&(y<=1))
    x = ((x % 1) if repeat else np.clip(x,0,1))*m
    y = ((y % 1) if repeat else np.clip(y,0,1))*m
    i,j = np.minimum(x.astype(int),m-1),np.minimum(y.astype(int),m-1)
    fx,fy = x-i,y-j
    if a.ndim == 3:
        fx,fy = fx[...,None],fy[...,None]
    return ((1-fy)*((1-fx)*a[j,i]+fx*a[j,i+1])+
            fy*((1-fx)*a[j+1,i]+fx*a[j+1,i+1])), inside


def falloff(r, softness):
    f = np.clip((1.-r)/max(.025,softness),0,1)
    return f*f*(3.-2.*f)


class Field:
    def __init__(self, s, dg):
        self.kind = s.brush
        self.radius = s.radius
        self.depth = s.depth
        self.strength = s.power
        self.softness = s.softness
        self.invert = -1 if s.invert else 1
        self.cos = math.cos(s.rotation)*s.scale
        self.sin = math.sin(s.rotation)*s.scale
        self.repeat = s.repeat
        self.output = getattr(s,'output','SCULPT') if self.kind not in {'SMOOTH','RESTORE','FLATTEN','OBJECT'} else 'SCULPT'
        self.opacity = getattr(s,'opacity',1.)
        self.shape = getattr(s,'shape','ROUND')
        self.aspect = getattr(s,'aspect',1.)
        self.shape_angle = getattr(s,'shape_angle',0.)
        self.variation = getattr(s,'edge_noise',0.)
        self.contrast = getattr(s,'contrast',1.)
        self.alpha = None
        if getattr(s,'alpha',None):
            mask = thumbnail(s.alpha,128)
            self.alpha = mask[:,:,:3].mean(axis=2)*mask[:,:,3]
        self.gap = .016 if s.brush == 'STAMP' else .031
        self.tex = None
        if self.kind == 'OBJECT':
            if s.reference == s.target:
                raise ValueError("Choose a different mesh as the brush")
            self.tex = ObjectTexture(s.reference,dg)
        elif self.kind not in {'RESTORE','SMOOTH','FLATTEN'}:
            img = s.library[s.index].image if 0 <= s.index < len(s.library) else None
            if img or self.kind not in {'RAISE','CARVE'}:
                self.tex = get_texture(img)

        if self.kind=='STAMP' and getattr(self.tex,'grooves',False):
            self.gap=.0115

    def texcoords(self,x,y):
        return self.cos*x+self.sin*y, self.cos*y-self.sin*x

    def coverage(self,x,y):
        c,s=math.cos(self.shape_angle),math.sin(self.shape_angle)
        a,b=c*x+s*y,c*y-s*x
        if self.shape == 'ELLIPSE':
            b=b/self.aspect
        if self.shape == 'SQUARE':
            r=(a**6+b**6)**(1/6)*1.27
        else:
            r=np.hypot(a,b)
        organic=(np.sin(14*a+6*b)*np.sin(9*b-4*a)+.5*np.sin(22*b+13*a))
        r=r*(1+self.variation*.083*(1.5+organic))
        mask=falloff(r,self.softness)
        if self.alpha is not None:
            mask=mask*sample(self.alpha,a,b,False)[0]
        if self.tex and not self.repeat:
            tx,ty=self.texcoords(x,y)
            mask=mask*falloff(np.maximum(abs(tx),abs(ty)),self.softness*.55)
        return mask

    def values(self,x,y,preview=False):
        r = np.hypot(x,y)
        mask = self.coverage(x,y)
        color = None
        if self.tex:
            a,b = self.texcoords(x,y)
            h, inside = sample(self.tex.h,a,b,self.repeat)
            h = np.tanh(h*self.contrast)*1.23
            mask = mask*inside
            if preview:
                color = sample(self.tex.color,a,b,self.repeat)[0]
            if self.kind in {'RAISE','CARVE'}:
                h = np.clip(.48+.49*h,0,1.2)
            elif self.kind == 'FINISH':
                h = h*.48-.12
        else:
            h = np.maximum(0.,1-r*r)
        if self.kind == 'CARVE':
            h = -h
        if preview and self.output=='PAINT':
            mask = mask*self.opacity
        return self.invert*h, mask, color

    def candidates(self):
        """A bounded analysis raster, NOT a vertex lattice. Keep local extrema,
        high residuals and sparse support inside the feathered contour.
        """
        if self.kind in {'RESTORE','SMOOTH','FLATTEN'}:
            return []
        N = (100 if self.gap<.012 else 74) if self.kind == 'STAMP' else 40
        y,x = np.mgrid[-N:N+1,-N:N+1]/N
        h,mask,_ = self.values(x,y)
        a = h*mask
        if abs(a).max() < 1.e-5:
            return []
        err = abs(a-blur(a)) + .40*abs(a-blur(a,2))
        contrast = np.clip(self.strength*self.depth/self.radius*18,.35,1.6)
        fine = err*contrast > (.030 if N>40 else .064)
        if getattr(self.tex,"grooves",False):
            # Preserve both walls of each local cut.
            fine |= extremum(abs(a),2,np.maximum) > .21
        medium = (abs(a-blur(a,3))+.4*abs(a-blur(a,5)))*contrast > .061
        I,J = np.indices(a.shape)
        alt = (I%2==0)&((J+I//2)%2==0)
        coarse = (I%5==0)&(J%5==0)&(abs(a)>.015)
        keep = (fine | (medium & alt) | coarse) & (np.hypot(x,y)<.993)
        # Cluster close responses using error priority and a spatial hash.
        points = []
        bins = set()
        limit = (7200 if N>80 else 5200) if N>40 else 1550
        for k in np.argsort(-err.ravel()):
            i,j = divmod(int(k),2*N+1)
            if not keep[i,j]:
                continue
            if any((i+di,j+dj) in bins for di,dj in ((1,0),(-1,0),(0,-1),(0,1))):
                continue
            bins.add((i,j))
            points.append((float(x[i,j]),float(y[i,j])))
            if len(points) == limit:
                break
        if not points:
            return []
        for k in range(48):
            angle = math.tau*k/48
            points.append((math.cos(angle)*1.006, math.sin(angle)*1.006))
        return points
