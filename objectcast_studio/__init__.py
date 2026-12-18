bl_info = {
    "name": "ObjectCast Adaptive Conform Studio V4",
    "author": "ObjectCast",
    "version": (4, 0, 0),
    "blender": (5, 0, 0),
    "location": "3D Viewport > N > ObjectCast",
    "description": "Local object impressions and adaptive photo relief brushes",
    "category": "Object",
}

import bpy
import json
import bpy.utils.previews
from bpy.props import (BoolProperty, IntProperty, PointerProperty, CollectionProperty,
                       FloatProperty, StringProperty, EnumProperty)
from . import actions, texture, viewport
from .mesh import stats

_icons = None


def mesh_only(self,obj):
    return obj.type=='MESH'


def reset_stats(self,ctx):
    self.before_v = 0
    self.message = ""


class OC4_Image(bpy.types.PropertyGroup):
    image: PointerProperty(type=bpy.types.Image)


_enums = []


def image_choices(self,context):
    global _enums
    _enums = [(str(i), item.name, item.name, icon_for(item.image), i)
              for i,item in enumerate(self.library)]
    return _enums


def selected(self):
    return self.index


def select(self,value):
    self.index = value


class OC4_Preset(bpy.types.PropertyGroup):
    values: StringProperty()
    image: PointerProperty(type=bpy.types.Image)
    alpha: PointerProperty(type=bpy.types.Image)
    tool: PointerProperty(type=bpy.types.Object)


class OC4_Settings(bpy.types.PropertyGroup):
    presets: CollectionProperty(type=OC4_Preset)
    preset_name: StringProperty(name="Preset",default="My brush")
    target: PointerProperty(name="Target",type=bpy.types.Object,poll=mesh_only,update=reset_stats)
    reference: PointerProperty(name="Reference",type=bpy.types.Object,poll=mesh_only)
    live_obj: PointerProperty(type=bpy.types.Object)
    base: PointerProperty(type=bpy.types.Mesh)
    mode: EnumProperty(name="Form",items=[
        ('PRESS',"Press","Press into the lower skin along the target local Z"),
        ('LIFT',"Lift","Lift onto the intersecting upper skin"),
        ('SHAPE',"Shape","Imprint half the reference thickness along local Z"),
        ('WRAP',"Wrap","Drape over the upper surface with a transition skirt")])
    force: FloatProperty(name="Strength",default=1,min=0,max=1,subtype='FACTOR')
    contact: BoolProperty()
    library: CollectionProperty(type=OC4_Image)
    index: IntProperty(default=0,min=0)
    choice: EnumProperty(name="Brush image",items=image_choices,get=selected,set=select)
    brush: EnumProperty(name="Brush",items=[
        ('SCULPT',"Texture Sculpt","Draw signed relief from image contrast"),
        ('STAMP',"Texture Stamp","One impression on each click"),
        ('RAISE',"Raise","Raise with the selected texture or a plain brush"),
        ('CARVE',"Carve","Cut with the selected texture or a plain brush"),
        ('FINISH',"Finish","Weather and soften surface details"),
        ('BLEND',"Blend","Mix the selected relief into softened existing details"),
        ('SMOOTH',"Smooth","Relax local surface irregularities"),
        ('FLATTEN',"Flatten","Move vertices onto the tangent plane"),
        ('RESTORE',"Restore","Return toward the original positions"),
        ('OBJECT',"Object Brush","Stamp the reference mesh as viewed from world +Z")])
    output: EnumProperty(name="Output",items=[
        ('SCULPT',"Sculpt","Edit geometry only"),
        ('PAINT',"Material Paint","Paint into a packed UV image without adding vertices"),
        ('BOTH',"Paint + Sculpt","Paint and displace with one stroke")])
    opacity: FloatProperty(name="Paint Opacity",default=.85,min=0,max=1,subtype='FACTOR')
    shape: EnumProperty(name="Shape",items=[
        ('ROUND',"Round","Circular footprint"),
        ('ELLIPSE',"Ellipse","Elongated brush"),
        ('SQUARE',"Soft Square","Superellipse with softened corners")])
    aspect: FloatProperty(name="Aspect",min=.15,max=1,default=.55)
    shape_angle: FloatProperty(name="Shape Angle",subtype='ANGLE',default=0)
    contrast: FloatProperty(name="Relief Contrast",min=.1,max=3,default=1)
    edge_noise: FloatProperty(name="Edge Variation",min=0,max=1,default=.32,subtype='FACTOR')
    alpha: PointerProperty(name="Shape Mask",type=bpy.types.Image)
    designer: BoolProperty(default=False)
    radius: FloatProperty(name="Radius",min=.0001,soft_max=4,default=.55,subtype='DISTANCE',precision=3)
    power: FloatProperty(name="Strength",min=0,max=1,default=.62,subtype='FACTOR')
    depth: FloatProperty(name="Depth",min=0,soft_max=.2,default=.025,subtype='DISTANCE',precision=4)
    softness: FloatProperty(name="Soft Edge",min=0,max=1,default=.36,subtype='FACTOR')
    rotation: FloatProperty(name="Rotation",default=0,subtype='ANGLE')
    scale: FloatProperty(name="Detail Scale",min=.1,max=12,soft_max=4,default=1)
    invert: BoolProperty(name="Invert",default=False)
    repeat: BoolProperty(name="Repeat",default=False)
    before_v: IntProperty()
    after_v: IntProperty()
    before_t: IntProperty()
    after_t: IntProperty()
    millis: FloatProperty()
    message: StringProperty()


def icon_for(img):
    if _icons is None or not img:
        return 0
    key = str(img.as_pointer())+img.name_full
    if key not in _icons:
        import os
        src = bpy.path.abspath(img.filepath,library=img.library)
        if os.path.isfile(src) and not img.packed_file:
            _icons.load(key,src,'IMAGE')
        else:
            icon = _icons.new(key)
            try:
                buf = texture.thumbnail(img,64)
                buf[:,:,:3] = buf[:,:,:3].clip(0,1)**.4545
                icon.image_size = (64,64)
                icon.image_pixels_float = buf.ravel()
                icon.icon_size = (32,32)
                icon.icon_pixels_float = buf[::2,::2].flatten()
            except Exception:
                return 0
    return _icons[key].icon_id


class OC4_OT_cycle(bpy.types.Operator):
    bl_idname = 'objectcast.cycle'
    bl_label = 'Cycle brush images'
    direction: IntProperty(default=1)
    def execute(self,context):
        s = context.scene.oc4
        if s.library:
            s.index = (s.index+self.direction)%len(s.library)
        return {'FINISHED'}


class OC4_OT_preset(bpy.types.Operator):
    bl_idname = 'objectcast.preset'
    bl_label = 'Brush Preset'
    bl_options = {'UNDO'}
    action: StringProperty()
    keys = ('brush','output','radius','power','softness','depth','rotation','scale','repeat',
            'invert','opacity','shape','aspect','shape_angle','edge_noise','contrast')

    def execute(self,context):
        s=context.scene.oc4
        name=s.preset_name.strip()
        if not name:
            self.report({'ERROR'},"Name your brush first")
            return {'CANCELLED'}
        idx=s.presets.find(name)
        if self.action=='SAVE':
            item=s.presets[idx] if idx>=0 else s.presets.add()
            item.name=name
            item.values=json.dumps({k:getattr(s,k) for k in self.keys})
            item.image=s.library[s.index].image if s.index<len(s.library) else None
            item.alpha=s.alpha
            item.tool=s.reference if s.brush=='OBJECT' else None
        elif idx<0:
            return {'CANCELLED'}
        elif self.action=='LOAD':
            item=s.presets[idx]
            for k,value in json.loads(item.values).items():
                if k in self.keys:
                    setattr(s,k,value)
            s.alpha=item.alpha
            if item.tool:
                s.reference=item.tool
            if item.image:
                index=next((i for i,p in enumerate(s.library) if p.image==item.image),None)
                if index is None:
                    p=s.library.add()
                    p.name=item.image.name
                    p.image=item.image
                    index=len(s.library)-1
                s.index=index
        else:
            s.presets.remove(idx)
            s.preset_name=s.presets[0].name if s.presets else 'My brush'
        return {'FINISHED'}


def draw_stats(layout,s):
    if not s.target or s.target.type!='MESH':
        return
    v,t = stats(s.target.data)
    box = layout.box()
    if s.before_v:
        box.label(text=f"Vertices   {s.before_v:,}   →   {v:,}")
        box.label(text=f"Triangles   {s.before_t:,}   →   {t:,}")
        box.label(text=f"{s.millis:.0f} ms",icon='TIME')
    else:
        box.label(text=f"{v:,} verts   ·   {t:,} tris",icon='MESH_DATA')
    if s.message:
        box.label(text=s.message,icon='INFO')


class OC4_PT_conform(bpy.types.Panel):
    bl_label = "Object Conform"
    bl_idname = "OC4_PT_conform"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "ObjectCast"

    def draw(self,context):
        l = self.layout
        s = context.scene.oc4
        row = l.row(align=True)
        row.enabled = not s.live_obj
        row.prop(s,'target')
        row.operator("objectcast.target",text="",icon='RESTRICT_SELECT_OFF')
        l.prop(s,'reference')
        l.prop(s,'mode')
        l.prop(s,'force',slider=True)
        row = l.row(align=True)
        if s.live_obj:
            row.operator("objectcast.conform",text="Cancel",icon='X').action = 'CANCEL'
        else:
            row.operator("objectcast.conform",text="Live Preview",icon='HIDE_OFF').action = 'PREVIEW'
        row.operator("objectcast.conform",text="Apply",icon='CHECKMARK').action = 'APPLY'
        draw_stats(l,s)
        if s.target and s.target.oc4_original and not s.live_obj:
            l.operator("objectcast.original",text="Restore Original",icon='LOOP_BACK')


class OC4_PT_sculpt(bpy.types.Panel):
    bl_label = "Texture Sculpt Studio"
    bl_idname = "OC4_PT_sculpt"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "ObjectCast"

    def draw(self,context):
        l = self.layout
        s = context.scene.oc4
        row = l.row(align=True)
        row.operator('objectcast.import_images',text="Import Images",icon='FILE_FOLDER')
        if s.library:
            row.operator('objectcast.remove',text="",icon='REMOVE')
            row = l.row(align=True)
            row.alignment = 'CENTER'
            row.operator("objectcast.cycle",text="",icon='TRIA_LEFT').direction = -1
            row.template_icon_view(s,"choice",scale=3.5,scale_popup=5.0,show_labels=True)
            row.operator("objectcast.cycle",text="",icon='TRIA_RIGHT').direction = 1
            if s.index < len(s.library):
                l.label(text=f"{s.index+1} / {len(s.library)}    {s.library[s.index].name}",icon='IMAGE_DATA')
        l.prop(s,'brush',text="")
        if s.brush == 'OBJECT':
            l.prop(s,'reference')
        photo = s.brush not in {'SMOOTH','RESTORE','FLATTEN','OBJECT'}
        if photo:
            l.prop(s,'output',text="")
        col = l.column(align=True)
        col.prop(s,'radius')
        if not photo or s.output!='PAINT':
            col.prop(s,'power',slider=True)
        if photo and s.output!='SCULPT':
            col.prop(s,'opacity',slider=True)
        col.prop(s,'softness',slider=True)
        if s.brush not in {'SMOOTH','RESTORE','FLATTEN'}:
            if not photo or s.output!='PAINT':
                col.prop(s,'depth')
            col.prop(s,'rotation')
            col.prop(s,'scale')
            row = l.row()
            row.prop(s,'invert')
            row.prop(s,'repeat')
        box=l.box()
        box.prop(s,'designer',text='Advanced Brush Designer',emboss=False,
                 icon='TRIA_DOWN' if s.designer else 'TRIA_RIGHT')
        if s.designer:
            box.prop(s,'shape')
            if s.shape == 'ELLIPSE':
                box.prop(s,'aspect')
            if s.shape != 'ROUND' or s.alpha:
                box.prop(s,'shape_angle')
            box.prop(s,'edge_noise')
            box.prop(s,'contrast')
            box.label(text='Optional shape mask')
            box.template_ID(s,'alpha',open='image.open')
            box.prop(s,'preset_name',text='Name')
            if s.presets:
                box.prop_search(s,'preset_name',s,'presets',text='Saved')
            pr=box.row(align=True)
            pr.operator('objectcast.preset',text='Save').action='SAVE'
            if s.presets:
                pr.operator('objectcast.preset',text='Load').action='LOAD'
                pr.operator('objectcast.preset',text='',icon='X').action='DELETE'
        if photo and s.output!='SCULPT' and context.space_data.shading.type=='SOLID':
            show=l.operator('wm.context_set_enum',text='Material Preview',icon='SHADING_TEXTURE')
            show.data_path='space_data.shading.type'
            show.value='MATERIAL'
        row = l.row()
        row.scale_y = 1.35
        row.enabled = not s.live_obj and not viewport._running
        row.operator('objectcast.paint',icon='BRUSH_DATA')
        if s.live_obj:
            l.label(text="Apply or cancel conform first",icon='INFO')
        elif viewport._running:
            l.label(text="Esc exits   ·   [ ] size",icon='MOUSE_LMB')
        else:
            l.label(text="Ctrl Z undo   ·   Ctrl Shift Z redo")


classes = (OC4_Image,OC4_Preset,OC4_Settings,OC4_OT_preset,*actions.classes,viewport.OC4_OT_paint,OC4_OT_cycle,
           OC4_PT_conform,OC4_PT_sculpt)


def register():
    global _icons
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.oc4_original = PointerProperty(type=bpy.types.Mesh)
    bpy.types.Scene.oc4 = PointerProperty(type=OC4_Settings)
    _icons = bpy.utils.previews.new()
    bpy.app.timers.register(actions.live_tick,first_interval=.2,persistent=True)


def unregister():
    global _icons
    viewport.stop()
    if bpy.app.timers.is_registered(actions.live_tick):
        bpy.app.timers.unregister(actions.live_tick)
    for scene in bpy.data.scenes:
        if scene.oc4.live_obj:
            actions.end_preview(scene.oc4,False)
    bpy.utils.previews.remove(_icons)
    _icons = None
    texture._cache.clear()
    actions._live.clear()
    del bpy.types.Scene.oc4
    del bpy.types.Object.oc4_original
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
