import os
import bpy
import bmesh


def clear_scene():
    """清空場景中所有物件與未使用的資料區塊。"""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_units():
    """設定場景單位為公制公尺 (1 BU = 1 m)。"""
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = 'METERS'


def create_material(name, base_color, metallic=0.0, roughness=0.5):
    """建立 Principled BSDF 材質。"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def create_box_object(name, size_xyz, center_xyz, parent, material):
    """建立獨立長方體凸面網格物件，並維持 scale=(1,1,1)。"""
    mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size_xyz, verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name=name, object_data=mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = center_xyz
    obj.parent = parent
    if material is not None:
        obj.data.materials.append(material)
    return obj


def create_cone_object(name, segments, radius1, radius2, depth, center_xyz, parent, material):
    """建立獨立圓錐凸面網格物件，並維持 scale=(1,1,1)。"""
    mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name=name, object_data=mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = center_xyz
    obj.parent = parent
    if material is not None:
        obj.data.materials.append(material)
    return obj


def build_terminal_block():
    clear_scene()
    setup_units()

    # 材質：淺灰色塑膠 & 黃銅金色
    mat_plastic = create_material(
        name="LightGray_Plastic",
        base_color=(0.72, 0.74, 0.76, 1.0),
        metallic=0.0,
        roughness=0.45,
    )
    mat_brass = create_material(
        name="Brass_Gold",
        base_color=(0.83, 0.65, 0.22, 1.0),
        metallic=0.95,
        roughness=0.25,
    )

    # 父物件 Empty：對齊世界原點 (0, 0, 0)
    root = bpy.data.objects.new(name="TerminalBlock_Root", object_data=None)
    root.empty_display_type = 'PLAIN_AXES'
    root.empty_display_size = 0.02
    root.location = (0.0, 0.0, 0.0)
    bpy.context.collection.objects.link(root)

    # 1. 主體底座 (Base)：X=0.045, Y=0.038, Z=0.015，底面在 Z=0
    create_box_object(
        name="Base",
        size_xyz=(0.045, 0.038, 0.015),
        center_xyz=(0.0, 0.0, 0.0075),
        parent=root,
        material=mat_plastic,
    )

    # 2. 左右固定耳 (Left_Flange, Right_Flange)：X=0.008, Y=0.032, Z=0.010，X=±0.0265，底面在 Z=0
    create_box_object(
        name="Left_Flange",
        size_xyz=(0.008, 0.032, 0.010),
        center_xyz=(-0.0265, 0.0, 0.005),
        parent=root,
        material=mat_plastic,
    )
    create_box_object(
        name="Right_Flange",
        size_xyz=(0.008, 0.032, 0.010),
        center_xyz=(0.0265, 0.0, 0.005),
        parent=root,
        material=mat_plastic,
    )

    # 3. 縱向隔板 (V_Barrier_1 ~ 4)：X=0.0025, Y=0.038, Z=0.012，底面在 Z=0.015 (中心 Z=0.021)
    v_barrier_xs = [-0.02125, -0.007, 0.007, 0.02125]
    for idx, x_pos in enumerate(v_barrier_xs, start=1):
        create_box_object(
            name=f"V_Barrier_{idx}",
            size_xyz=(0.0025, 0.038, 0.012),
            center_xyz=(x_pos, 0.0, 0.021),
            parent=root,
            material=mat_plastic,
        )

    # 4. 橫向中隔板 (H_Barrier_Center)：X=0.045, Y=0.003, Z=0.012，底面在 Z=0.015 (中心 Z=0.021)，Y=0
    create_box_object(
        name="H_Barrier_Center",
        size_xyz=(0.045, 0.003, 0.012),
        center_xyz=(0.0, 0.0, 0.021),
        parent=root,
        material=mat_plastic,
    )

    # 5. 6 根導引圓錐 (Pin_1 ~ Pin_6)
    # 上排 (Y=+0.009): Pin_1 ~ Pin_3；下排 (Y=-0.009): Pin_4 ~ Pin_6
    # X 三排: -0.014, 0.0, +0.014；底面 Z=0.015，高度 0.022 -> 中心 Z=0.026
    pin_xs = [-0.014, 0.0, 0.014]
    pin_ys = [0.009, -0.009]
    pin_idx = 1
    for y_pos in pin_ys:
        for x_pos in pin_xs:
            create_cone_object(
                name=f"Pin_{pin_idx}",
                segments=24,
                radius1=0.002,
                radius2=0.0003,
                depth=0.022,
                center_xyz=(x_pos, y_pos, 0.026),
                parent=root,
                material=mat_brass,
            )
            pin_idx += 1

    bpy.context.view_layer.update()
    return root


def verify_model(root):
    """驗證各子物件的層級、邊界盒 (世界座標) 與縮放。"""
    from mathutils import Vector

    children = [o for o in bpy.data.objects if o.parent == root]
    print(f"[VERIFY] Root: {root.name} (type={root.type}, loc={tuple(root.location)})")
    print(f"[VERIFY] Child count: {len(children)}")

    global_min = Vector((float('inf'), float('inf'), float('inf')))
    global_max = Vector((float('-inf'), float('-inf'), float('-inf')))

    for obj in sorted(children, key=lambda o: o.name):
        world_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
        bmin = Vector((min(v.x for v in world_corners), min(v.y for v in world_corners), min(v.z for v in world_corners)))
        bmax = Vector((max(v.x for v in world_corners), max(v.y for v in world_corners), max(v.z for v in world_corners)))
        dims = bmax - bmin
        global_min = Vector((min(global_min.x, bmin.x), min(global_min.y, bmin.y), min(global_min.z, bmin.z)))
        global_max = Vector((max(global_max.x, bmax.x), max(global_max.y, bmax.y), max(global_max.z, bmax.z)))
        mat_name = obj.data.materials[0].name if obj.data.materials else "None"
        print(
            f"  - {obj.name:16s} | verts={len(obj.data.vertices):2d} | "
            f"dims=({dims.x:.5f}, {dims.y:.5f}, {dims.z:.5f}) | "
            f"z=[{bmin.z:.5f}, {bmax.z:.5f}] | mat={mat_name}"
        )

    total_dims = global_max - global_min
    center_xy = ((global_min.x + global_max.x) / 2.0, (global_min.y + global_max.y) / 2.0)
    print(f"[VERIFY] Overall AABB min={tuple(round(v, 6) for v in global_min)}, max={tuple(round(v, 6) for v in global_max)}")
    print(f"[VERIFY] Overall dims=({total_dims.x:.5f}, {total_dims.y:.5f}, {total_dims.z:.5f}) m")
    print(f"[VERIFY] Bottom center=({center_xy[0]:.6f}, {center_xy[1]:.6f}, {global_min.z:.6f}) m")


def export_outputs(output_dir):
    """匯出 .blend, .usd, .obj 檔案。"""
    blend_path = os.path.join(output_dir, "custom_terminal_block.blend")
    usd_path = os.path.join(output_dir, "custom_terminal_block.usd")
    obj_path = os.path.join(output_dir, "custom_terminal_block.obj")

    # 1. 儲存 .blend
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[EXPORT] Saved BLEND: {blend_path}")

    # 2. 匯出 .usd (供 NVIDIA Isaac Sim 使用，Z-up, 公尺單位)
    bpy.ops.wm.usd_export(
        filepath=usd_path,
        selected_objects_only=False,
        export_materials=True,
        generate_preview_surface=True,
        export_normals=True,
        export_uvmaps=True,
        root_prim_path="/World",
    )
    print(f"[EXPORT] Saved USD:   {usd_path}")

    # 3. 匯出 .obj 備用 (Z-up)
    bpy.ops.wm.obj_export(
        filepath=obj_path,
        export_selected_objects=False,
        export_materials=True,
        forward_axis='Y',
        up_axis='Z',
    )
    print(f"[EXPORT] Saved OBJ:   {obj_path}")


def main():
    output_dir = os.getcwd()
    root = build_terminal_block()
    verify_model(root)
    export_outputs(output_dir)


if __name__ == "__main__":
    main()
