"""Runs INSIDE Blender: render fixed views of one (already unit-normalised) GLB.

blender --background --python c4_render_views.py -- IN.glb OUT_PREFIX RES SAMPLES AZ1,AZ2,... [ELEV_DEG] [WHITE_BG]
Writes OUT_PREFIX_az<AZ>.png. Same camera + light for GT and prediction so LPIPS compares like with like.
"""
import math
import sys

import bpy
from mathutils import Vector

glb, prefix, res, samples, azs = sys.argv[sys.argv.index("--") + 1:][:5]
extra = sys.argv[sys.argv.index("--") + 6:]
elev = float(extra[0]) if extra else 15.0
res, samples = int(res), int(samples)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"

w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
bg.inputs[0].default_value = (1, 1, 1, 1)
bg.inputs[1].default_value = 1.0

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
bpy.context.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 50
for loc, en in (((2, -2, 3), 400), ((-3, -1, 1.5), 150)):
    ld = bpy.data.lights.new("l", "AREA")
    ld.energy, ld.size = en, 2
    lo = bpy.data.objects.new("l", ld)
    bpy.context.collection.objects.link(lo)
    lo.location = loc

R = 2.4
for az in azs.split(","):
    a, e = math.radians(float(az)), math.radians(elev)
    cam.location = Vector((R * math.sin(a) * math.cos(e) * -1, -R * math.cos(a) * math.cos(e), R * math.sin(e)))
    d = Vector((0, 0, 0)) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{prefix}_az{int(float(az))}.png"
    bpy.ops.render.render(write_still=True)
    print("C4_VIEW", sc.render.filepath)
