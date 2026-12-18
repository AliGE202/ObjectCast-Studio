"""Viewport projection and input. GPU resources exist only while painting."""
import bpy
import bmesh
import gpu
import math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from . import actions
from .texture import Field
from .mesh import axes

_running = set()


def pick_tree(obj):
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        bm.normal_update()
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def location(tree, region, rv3d, coord, radius):
    a = view3d_utils.region_2d_to_origin_3d(region,rv3d,coord)
    d = view3d_utils.region_2d_to_vector_3d(region,rv3d,coord)
    point,n,_,_ = tree.ray_cast(a,d)
    if point is None:
        return None
    # Average nearby normals to avoid turning the brush with every tiny facet.
    normals = [m for _,m,_,_ in tree.find_nearest_range(point,radius*.26) if m.dot(n)>.32]
    if normals:
        n = sum(normals,Vector()).normalized()
    return point,n


def build_preview(tree, hit, field, trail):
    c,n = hit
    u,v = axes(n)
    r = field.radius

    def cast(x,y):
        p = c+u*(x*r)+v*(y*r)
        q,m,_,_ = tree.ray_cast(p+n*(r*.86),-n,r*1.72)
        if q is None or m.dot(n) < -.1:
            return None
        return q + n*r*.0022

    line = []
    theta=np.arange(96)*math.tau/96
    xx,yy=np.cos(theta),np.sin(theta)
    low=np.zeros(96)
    high=np.ones(96)
    for _ in range(9):
        mid=(low+high)*.5
        active=field.coverage(xx*mid,yy*mid)>.012
        low=np.where(active,mid,low)
        high=np.where(active,high,mid)
    ring=[cast(a,b) for a,b in zip(xx*high,yy*high)]
    for i,p in enumerate(ring):
        if p is not None and ring[i-1] is not None:
            line.extend((ring[i-1],p))
    for a,b in zip(trail,trail[1:]):
        line.extend((a[0]+a[1]*.004*r,b[0]+b[1]*.004*r))
    # A sampled surface mesh displays the source colors, signed relief
    # and feathered edge at the exact orientation used by the operator.
    size = 32 if field.tex else 12
    y,x = np.mgrid[0:size+1,0:size+1]*(2./size)-1.
    h,mask,rgb = field.values(x,y,True)
    if rgb is None:
        rgb = np.zeros((*x.shape,3))
        rgb[:,:,1:] = (.54,.78)
    color = np.clip(rgb*.72+.22*h[:,:,None]+.12,0,1)
    colors = np.concatenate((color,(mask*.72)[:,:,None]),axis=2).reshape(-1,4)
    coords,ids,tris = [],{},[]
    width = size+1
    for k,(a,b) in enumerate(zip(x.flat,y.flat)):
        if a*a+b*b > 1.03:
            continue
        p = cast(a,b)
        if p is None:
            continue
        ids[k] = len(coords)
        coords.append(p)
        if k-1 in ids and k-width in ids and k-width-1 in ids and k%width:
            a0,b0,c0,d0 = ids[k-width-1],ids[k-width],ids[k],ids[k-1]
            tris.extend(((a0,b0,c0),(a0,c0,d0)))
    uv = np.stack((.5+.5*(field.cos*x+field.sin*y),
                   .5+.5*(field.cos*y-field.sin*x)),axis=2).reshape(-1,2)
    return line,coords,colors[list(ids)].tolist(),tris,uv[list(ids)].tolist()


def photo_shader():
    # Sample the actual source image at display resolution. The geometry of
    # the overlay remains a lightweight patch projected onto the picked mesh.
    interface = gpu.types.GPUStageInterfaceInfo('oc4_photo_interface')
    interface.smooth('VEC2','brushUV')
    interface.smooth('VEC4','relief')
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('MAT4','viewProjection')
    info.sampler(0,'FLOAT_2D','photo')
    info.vertex_in(0,'VEC3','pos')
    info.vertex_in(1,'VEC4','color')
    info.vertex_in(2,'VEC2','uv')
    info.vertex_out(interface)
    info.fragment_out(0,'VEC4','outColor')
    info.vertex_source("""
        void main(){
            brushUV = uv;
            relief = color;
            gl_Position = viewProjection * vec4(pos,1.0);
        }
    """)
    info.fragment_source("""
        void main(){
            vec4 sourceColor = texture(photo, fract(brushUV));
            vec3 rgb = pow(max(sourceColor.rgb,vec3(0.0)),vec3(0.45455));
            outColor = vec4(mix(rgb,relief.rgb,0.24),sourceColor.a * relief.a * 1.15);
        }
    """)
    return gpu.shader.create_from_info(info)


class OC4_OT_paint(bpy.types.Operator):
    bl_idname = 'objectcast.paint'
    bl_label = 'Start Painting'
    bl_description = 'Drag to sculpt. Release to commit. Esc or right click exits. [ and ] change radius'
    _handle = None
    _preview = None
    _batches = None

    def _draw(self):
        if not self._preview or bpy.context.area != self._area or bpy.context.region != self._region:
            return
        if self._batches is None:
            line,points,colors,tris,uv = self._preview
            img = getattr(self._field.tex,'image',None)
            photo = None
            attrs = {'pos':points,'color':colors}
            if img and self._shader is not False:
                try:
                    if self._shader is None:
                        self._shader = photo_shader()
                    photo = gpu.texture.from_image(img)
                    attrs['uv'] = uv
                except Exception:
                    self._shader = False
            a = self._shader if photo else gpu.shader.from_builtin('SMOOTH_COLOR')
            b = gpu.shader.from_builtin('UNIFORM_COLOR')
            fill = batch_for_shader(a,'TRIS',attrs,indices=tris) if tris else None
            ring = batch_for_shader(b,'LINES',{'pos':line}) if line else None
            self._batches = a,b,fill,ring,photo
        a,b,fill,ring,photo = self._batches
        blend = gpu.state.blend_get()
        depth = gpu.state.depth_test_get()
        width = gpu.state.line_width_get()
        try:
            gpu.state.blend_set('ALPHA')
            gpu.state.depth_test_set('LESS_EQUAL')
            if fill:
                a.bind()
                if photo:
                    a.uniform_float('viewProjection',gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
                    a.uniform_sampler('photo',photo)
                fill.draw(a)
            if ring:
                gpu.state.line_width_set(2.)
                b.bind()
                b.uniform_float('color',(.18,1.,.82,1.))
                ring.draw(b)
        finally:
            gpu.state.line_width_set(width)
            gpu.state.depth_test_set(depth)
            gpu.state.blend_set(blend)

    def finish(self):
        if self._handle:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle,'WINDOW')
            self._handle = None
        _running.discard(self)
        try:
            self._area.header_text_set(None)
            self._area.tag_redraw()
            self._window.cursor_modal_restore()
        except ReferenceError:
            pass

    def cancel(self,context):
        self.finish()

    def invoke(self,context,event):
        try:
            if context.area.type != 'VIEW_3D' or _running:
                raise ValueError("Finish the current brush session first")
            s = context.scene.oc4
            if s.live_obj:
                raise ValueError("Apply or cancel the live conform first")
            self._obj = actions.target(context,s)
            self._field = Field(s,context.evaluated_depsgraph_get())
            self._tree = pick_tree(self._obj)
            self._window = context.window
            self._area = context.area
            self._region = next(r for r in context.area.regions if r.type=='WINDOW')
            self._path = []
            self._shader = None
            self._pressed = False
            self._signature = self.signature(s)
            self._handle = bpy.types.SpaceView3D.draw_handler_add(self._draw,(),'WINDOW','POST_VIEW')
            self._window.cursor_modal_set('CROSSHAIR')
            self._area.header_text_set('ObjectCast   •   LMB paint   |   [ ] radius   |   Esc / RMB exit   |   Ctrl Z undo & exit')
            _running.add(self)
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}

    @staticmethod
    def signature(s):
        return (s.brush,s.index,len(s.library),s.radius,s.power,s.depth,s.rotation,
                s.softness,s.scale,s.invert,s.repeat,s.reference,s.opacity,s.output,
                s.shape,s.shape_angle,s.edge_noise,s.aspect,s.alpha,s.contrast)

    def modal(self,context,event):
        try:
            return self.process(context,event)
        except Exception as exc:
            self.finish()
            self.report({'ERROR'},str(exc))
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}

    def process(self,context,event):
        if not self._handle:
            return {'CANCELLED'}
        s = context.scene.oc4
        if (event.type in {'ESC','RIGHTMOUSE','RET','NUMPAD_ENTER'} or
            context.mode!='OBJECT' or s.target != self._obj or s.live_obj or context.area!=self._area):
            self.finish()
            return {'FINISHED'}
        if event.ctrl and event.type == 'Z' and event.value == 'PRESS':
            self.finish()
            if event.shift:
                bpy.ops.ed.redo()
            else:
                bpy.ops.ed.undo()
            return {'FINISHED'}
        if event.type in {'LEFT_BRACKET','RIGHT_BRACKET'} and event.value=='PRESS':
            s.radius *= 1.14 if event.type=='RIGHT_BRACKET' else 1/1.14
        elif event.type not in {'MOUSEMOVE','LEFTMOUSE'} or event.alt:
            if event.type in {'G','S','R','X','DEL','TAB','D'} and event.value=='PRESS':
                self.finish()
                return {'CANCELLED'}
            return {'PASS_THROUGH'}
        region = self._region
        coords = event.mouse_x-region.x,event.mouse_y-region.y
        inside = 0<=coords[0]<region.width and 0<=coords[1]<region.height
        # The sidebar may overlap the WINDOW region.
        if any(r.type in {'UI','TOOLS'} and r.width>2 and r.x<=event.mouse_x<r.x+r.width
               for r in self._area.regions):
            inside = False
        if not inside and not self._pressed:
            self._preview = None
            self._area.tag_redraw()
            return {'PASS_THROUGH'}
        if self.signature(s)!=self._signature and not self._pressed:
            self._field = Field(s,context.evaluated_depsgraph_get())
            self._signature = self.signature(s)
        field = self._field
        hit = location(self._tree,region,self._area.spaces.active.region_3d,coords,field.radius) if inside else None
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            self._path = []
            self._pressed = hit is not None
        if hit and self._pressed:
            if not self._path:
                self._path.append(hit)
            elif field.kind != 'STAMP':
                a,b = self._path[-1]
                dist = (hit[0]-a).length
                steps = int(dist/(field.radius*.50))
                if steps and dist < field.radius*16:
                    for k in range(1,steps+1):
                        t = k/steps
                        self._path.append((a.lerp(hit[0],t),b.lerp(hit[1],t).normalized()))
                elif steps:
                    self._path.append(hit)
        if event.type=='LEFTMOUSE' and event.value=='RELEASE' and self._pressed:
            self._pressed = False
            if self._path:
                actions.pending.append((self._path,field))
                # Nested operators inside a non-undo modal handler do not add
                # a Blender undo step. Commit exactly once at mouse release.
                if 'FINISHED' in bpy.ops.objectcast.stroke():
                    bpy.ops.ed.undo_push(message="ObjectCast • "+field.kind.title())
                self._tree = pick_tree(self._obj)
                self._path = []
        self._preview = build_preview(self._tree,hit,field,self._path) if hit else None
        self._batches = None
        self._area.tag_redraw()
        return {'RUNNING_MODAL'}


def stop():
    for op in list(_running):
        op.finish()
