"""Transactions shared by the N-panel, modal viewport tool and tests."""
import bpy
import os
import time
import traceback
from bpy.props import StringProperty, CollectionProperty, BoolProperty, IntProperty
from mathutils import Vector
from .mesh import Surface, validate_target, stats
from .conform import conform
from .texture import Field
from .sculpt import sculpt
from . import paint

_live = {}
pending = []


def target(context,s):
    obj = s.target or context.active_object
    validate_target(obj)
    if context.mode != 'OBJECT':
        raise ValueError("Switch to Object Mode")
    if not obj.visible_get():
        raise ValueError("Unhide the target first")
    if s.target is None:
        s.target = obj
    return obj


def record(s,before,obj,start):
    s.before_v,s.before_t = before
    s.after_v,s.after_t = stats(obj.data)
    s.millis = (time.perf_counter()-start)*1000
    s.message = ""


def snapshot(o):
    return tuple(x for row in o.matrix_world for x in row)


def signature(s):
    return (s.mode,s.force,s.reference.as_pointer(),snapshot(s.reference),snapshot(s.live_obj))


def discard(data):
    if data and data.users == 0:
        bpy.data.meshes.remove(data)


def end_preview(s,keep):
    obj, source = s.live_obj,s.base
    _live.pop(s.as_pointer(),None)
    if obj and source:
        if keep:
            if not obj.oc4_original:
                obj.oc4_original = source
        elif obj.mode == 'OBJECT':
            temp = obj.data
            obj.data = source
            s.after_v,s.after_t = stats(source)
            if temp != source:
                discard(temp)
    s.live_obj = None
    s.base = None
    s.message = ""


def update_preview(ctx,s):
    obj = s.live_obj
    if not s.reference or s.reference == obj:
        raise ValueError("Select a different reference mesh")
    start = time.perf_counter()
    surf = Surface(obj,s.base)
    try:
        moved = conform(surf,s.reference,ctx.evaluated_depsgraph_get(),s.mode,s.force)
        if moved:
            surf.write(obj.data)
        else:
            old = obj.data
            obj.data = s.base.copy()
            discard(old)
        record(s,stats(s.base),obj,start)
        s.contact = moved > 0
        s.message = "" if moved else "No contact · move the reference closer"
        _live[s.as_pointer()] = signature(s)
        return moved
    finally:
        surf.close()


def live_tick():
    ctx = bpy.context
    if not ctx.scene or not hasattr(ctx.scene,"oc4"):
        return .25
    s = ctx.scene.oc4
    if not s.live_obj or not s.base:
        return .20
    if ctx.mode != 'OBJECT' or not s.reference or bpy.app.is_job_running('RENDER'):
        return .12
    key = s.as_pointer()
    state = signature(s)
    if _live.get(key) != state:
        try:
            update_preview(ctx,s)
        except Exception as exc:
            _live[key] = state
            s.message = str(exc)
            s.contact = False
            traceback.print_exc()
        for area in ctx.screen.areas if ctx.screen else []:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return .045


class OC4_OT_target(bpy.types.Operator):
    bl_idname = "objectcast.target"
    bl_label = "Use Active Mesh"
    bl_options = {'UNDO'}
    def execute(self,context):
        try:
            validate_target(context.active_object)
            s = context.scene.oc4
            if s.live_obj:
                raise ValueError("Apply or cancel the preview first")
            s.target = context.active_object
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class OC4_OT_conform(bpy.types.Operator):
    bl_idname = "objectcast.conform"
    bl_label = "Object Conform"
    bl_options = {'UNDO'}
    action: StringProperty(default='APPLY')

    def execute(self,context):
        s = context.scene.oc4
        fresh = not s.live_obj
        try:
            if context.mode != 'OBJECT':
                raise ValueError("Switch to Object Mode")
            if self.action == 'CANCEL':
                end_preview(s,False)
                return {'FINISHED'}
            obj = target(context,s)
            if not s.reference or obj == s.reference:
                raise ValueError("Choose a different reference mesh")
            if fresh:
                s.live_obj,s.base = obj,obj.data
                obj.data = s.base.copy()
            if obj != s.live_obj:
                raise ValueError("Cancel the other preview first")
            if not update_preview(context,s) and self.action == 'APPLY':
                raise ValueError("No contact. Intersect the reference with the target")
            if self.action == 'APPLY':
                end_preview(s,True)
            return {'FINISHED'}
        except Exception as exc:
            if fresh and s.live_obj:
                end_preview(s,False)
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class OC4_OT_original(bpy.types.Operator):
    bl_idname = "objectcast.original"
    bl_label = "Restore Entire Original"
    bl_description = "Replace the edited mesh with the saved original. Undo reverses this"
    bl_options = {'UNDO'}
    def execute(self,context):
        s = context.scene.oc4
        obj = s.target
        if s.live_obj or not obj or obj.mode != 'OBJECT' or not obj.oc4_original:
            return {'CANCELLED'}
        start = time.perf_counter()
        before = stats(obj.data)
        obj.data = obj.oc4_original
        obj.oc4_original = None
        record(s,before,obj,start)
        return {'FINISHED'}


class OC4_OT_import(bpy.types.Operator):
    bl_idname = "objectcast.import_images"
    bl_label = "Import Brush Images"
    bl_options = {'UNDO'}
    files: CollectionProperty(type=bpy.types.OperatorFileListElement,options={'HIDDEN','SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH')
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg",options={'HIDDEN'})

    def invoke(self,context,event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        s = context.scene.oc4
        added = 0
        paths = [os.path.join(self.directory,f.name) for f in self.files] or [self.filepath]
        for path in paths:
            try:
                image = bpy.data.images.load(path,check_existing=True)
                if not image.size[0]:
                    raise ValueError("Invalid image")
                idx = next((i for i,item in enumerate(s.library) if item.image == image),None)
                if idx is None:
                    item = s.library.add()
                    item.name = bpy.path.display_name_from_filepath(path)
                    item.image = image
                    idx = len(s.library)-1
                s.index = idx
                added += 1
            except Exception:
                self.report({'WARNING'}, "Cannot load "+os.path.basename(path))
        return {'FINISHED'} if added else {'CANCELLED'}


class OC4_OT_remove(bpy.types.Operator):
    bl_idname = "objectcast.remove"
    bl_label = "Remove from Brush Library"
    bl_options = {'UNDO'}
    def execute(self,context):
        s = context.scene.oc4
        if 0 <= s.index < len(s.library):
            s.library.remove(s.index)
            s.index = max(0,min(s.index,len(s.library)-1))
        return {'FINISHED'}


def stroke(context, path, field=None):
    start = time.perf_counter()
    s = context.scene.oc4
    if s.live_obj:
        raise ValueError("Apply or cancel live conform first")
    obj = target(context,s)
    before = stats(obj.data)
    field = field or Field(s,context.evaluated_depsgraph_get())
    surf = Surface(obj)
    try:
        canvas = paint.rasterize(obj,surf,field,path) if field.output in {'PAINT','BOTH'} else None
        count = sculpt(surf,field,path) if field.output != 'PAINT' else 0
        if not count and not canvas:
            return 0
        if obj.oc4_original is None or obj.data.users > 1 or canvas:
            old = obj.data
            data = old.copy()
            try:
                surf.write(data)
            except Exception:
                discard(data)
                raise
            if not obj.oc4_original:
                obj.oc4_original = old
            obj.data = data
        else:
            surf.write(obj.data)
        if canvas:
            try:
                paint.attach(obj,canvas)
                count = count or 1
            except Exception:
                obj.data = old
                discard(data)
                if obj.oc4_original == old:
                    obj.oc4_original = None
                raise
            data['oc4_canvas']=True
            paint.free_canvas(old)
        record(s,before,obj,start)
        return count
    finally:
        surf.close()


class OC4_OT_stroke(bpy.types.Operator):
    bl_idname = "objectcast.stroke"
    bl_label = "Sculpt Stroke"
    bl_options = {'INTERNAL'}

    def execute(self,context):
        if not pending:
            return {'CANCELLED'}
        path,field = pending.pop()
        try:
            count = stroke(context,path,field)
            if count:
                return {'FINISHED'}
            self.report({'INFO'},"No surface change here")
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'},str(exc))
        return {'CANCELLED'}


classes = (OC4_OT_target,OC4_OT_conform,OC4_OT_original,OC4_OT_import,OC4_OT_remove,OC4_OT_stroke)
