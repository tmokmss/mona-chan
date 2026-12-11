"""Sculpt Mona in Blender. Run blender -b -P tools/blender/build_bird.py,
then run finish.py to bake the page assets. Units and axes match index.html:
+x bird's left, +y up, +z towards the bill, bill to tail 2.3 units.
"""
import sys
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from plumage import smooth, wing_layers

VOXEL = 0.012

# Subdivision cages traced over the profiles, allowing room for down.
# Each torso section gives z, half width, back height and belly height.
# A high keel in front rolls into the breast. The back slopes more steeply
# than the underside, tapering to the narrow wedge of undertail coverts.
TORSO = [
    ( .929, .055,  .185,  .117),
    ( .900, .119,  .288,  .018),
    ( .822, .220,  .395, -.154),
    ( .715, .295,  .460, -.279),
    ( .540, .366,  .554, -.417),
    ( .365, .403,  .495, -.501),
    ( .188, .386,  .403, -.552),
    ( .010, .328,  .295, -.545),
    (-.170, .244,  .127, -.481),
    (-.320, .176, -.055, -.433),
    (-.435, .142, -.157, -.429),
    (-.578, .121, -.242, -.430),
    (-.710, .086, -.382, -.472),
    (-.800, .034, -.444, -.494),
    (-.820, .015, -.476, -.499),
]

# Horizontal rings of the skull and neck. The widest point is below the
# eyes. Leave a short throat under the cheeks and a round crown above.
# y, half width, forehead, nape
HEAD = [
    (.111, .113, .810, .505),
    (.174, .179, .887, .452),
    (.236, .226, .950, .435),
    (.300, .255, .995, .431),
    (.374, .247, 1.015, .419),
    (.449, .216, 1.011, .415),
    (.524, .210, .994, .451),
    (.595, .183, .946, .506),
    (.647, .117, .860, .606),
    (.676, .041, .784, .690),
]

# Folded wings in cross-section. The curved shell wraps from the mantle
# down the flank, with a round lip over the pale flight feathers.
# z, inner edge x, outer edge x, ridge y, lower edge y
WING = [
    ( .602, .167, .260,  .203,  .035),
    ( .474, .107, .383,  .329, -.045),
    ( .322, .085, .423,  .401, -.155),
    ( .173, .053, .412,  .367, -.211),
    ( .000, .022, .376,  .272, -.247),
    (-.148, .013, .326,  .146, -.298),
    (-.286,-.002, .272,  .038, -.316),
    (-.415,-.018, .212, -.054, -.329),
    (-.491,-.016, .183, -.127, -.342),
    (-.551,-.008, .156, -.181, -.345),
    (-.600, .002, .127, -.230, -.338),
    (-.630, .036, .108, -.269, -.329),
]
# Around the outside to the lower lip and back along the hidden surface.
WING_LOOP = [
    (0,.89), (.07,.98), (.28,1.015), (.56,.95), (.85,.76), (1,.47),
    (1.015,.26), (.966,.044), (.86,-.015), (.78,0), (.68,.09),
    (.54,.18), (.35,.14), (.09,.27), (.025,.65),
]

# The black fan sits on the rump underneath the primaries. Its last few
# millimetres are left to the moving rectrices in the page.
TAIL = [
    (-.352, .079, -.235, -.287),
    (-.447, .107, -.214, -.346),
    (-.576, .124, -.234, -.391),
    (-.710, .125, -.297, -.460),
    (-.892, .121, -.414, -.529),
    (-1.007,.112, -.506, -.599),
    (-1.082,.103, -.570, -.646),
    (-1.115,.078, -.609, -.661),
    (-1.123,.035, -.625, -.661),
]


def cage(bm, sections):
    rings = [[bm.verts.new(point) for point in section] for section in sections]
    for row, following in zip(rings, rings[1:]):
        for j in range(len(row)):
            bm.faces.new((row[j-1], row[j], following[j], following[j-1]))
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1])


def oval(rows, horizontal=False, power=1):
    angles = np.arange(24) * math.tau / 24
    def shape(a):
        return np.sign(a) * np.abs(a)**power
    for depth, radius, high, low in rows:
        x = radius * shape(np.sin(angles))
        y = (high + low)/2 + (high - low)/2 * shape(np.cos(angles))
        z = np.full_like(x, depth)
        yield zip(x, z, y) if horizontal else zip(x, y, z)


def wing(side):
    for z, inner, outer, high, low in WING:
        # The right primaries ride over the left and cross the spine.
        tuck = max(0, -z-.22)/.36
        reach = .041*tuck
        lift = .015*tuck
        yield [(side*(inner + u*(outer-inner)) + reach*(1-u),
                low + v*(high-low) - side*lift*(1-u)*v,
                z + side*.014*tuck - .015*tuck*v)
               for u, v in WING_LOOP]



def sculpt(me):
    # Raise two low, overlapping planes on each wing. Fade both into
    # the mantle at the shoulders, keeping a rolled edge near the tips.
    vertices = me.vertices
    points = np.empty((len(vertices), 3), dtype=np.float32)
    normals = np.empty_like(points)
    vertices.foreach_get('co', points.ravel())
    vertices.foreach_get('normal', normals.ravel())
    weight, flights, coverts, vanes = wing_layers(points)
    relief = smooth(-.018, .024, flights) + smooth(-.017, .027, coverts)
    # Carry the ridges around the outer face where they roll down
    # the flank. Stop before the tucked-away undersides.
    weight *= smooth(-.06, .49, normals[:, 1] + .46*np.abs(normals[:, 0]))
    points += normals * (weight*(.011*relief + .0022*vanes))[:, None]
    # Twin round tips under the separate moving rectrices.
    x, y, z = points.T
    tip = smooth(-.984, -1.117, z)
    notch = .031*np.exp(-(x/.022)**2) + .032*(x/.096)**4
    z += tip*notch
    y += tip*notch*.88
    vertices.foreach_set('co', points.ravel())
    me.update()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm = bmesh.new()
    cage(bm, oval(TORSO, power=.90))
    cage(bm, oval(HEAD, horizontal=True))
    cage(bm, oval(TAIL, power=.68))
    for side in (-1, 1):
        cage(bm, wing(side))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("body")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("body", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    sub = ob.modifiers.new("Round the cages", "SUBSURF")
    sub.levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)
    ob.data.remesh_voxel_size = VOXEL
    bpy.ops.object.voxel_remesh()
    # Discard trapped voxel pockets beneath the overlapping wings.
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bm = bmesh.from_edit_mesh(ob.data)
    max(bm.verts, key=lambda v: v.co.y).select_set(True)
    bpy.ops.mesh.select_linked()
    bpy.ops.mesh.select_all(action="INVERT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")
    smooth = ob.modifiers.new("Blend joins", "SMOOTH")
    smooth.factor = 1
    smooth.iterations = 10
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    sculpt(ob.data)
    bpy.ops.object.shade_smooth()

    # A single loop separates two charts. Follow the face centres so
    # a column of quads straddling the midline goes entirely to one side.
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for f in bm.faces:
        f.tag = f.calc_center_median().x > .001
    for edge in bm.edges:
        a, b = edge.link_faces
        edge.seam = a.tag != b.tag
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=.006)
    bpy.ops.uv.minimize_stretch(iterations=15)
    bpy.ops.object.mode_set(mode="OBJECT")
    # a placeholder textured material, so the exporter keeps the uv map (finish.py paints the real texture)
    img = bpy.data.images.new("tex", 8, 8); mat = bpy.data.materials.new("body"); mat.use_nodes = True
    tn = mat.node_tree.nodes.new("ShaderNodeTexImage"); tn.image = img
    mat.node_tree.links.new(tn.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]); ob.data.materials.append(mat)
    # glTF is y-up already in Blender's exporter convention (it converts z-up to y-up); our coordinates are y-up, so rotate the object to Blender's z-up first
    ob.rotation_euler = (math.pi / 2, 0, 0); bpy.ops.object.transform_apply(rotation=True)
    bpy.ops.export_scene.gltf(filepath=str(HERE / "body.glb"), export_format="GLB", use_selection=True, export_yup=True, export_normals=True, export_texcoords=True)
    print("built", len(me.vertices), "vertices")

main()
