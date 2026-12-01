"""Build load_dobot_gripper.usd from load_dobot.usd using pxr (OpenUSD API).

Modifications performed non-destructively in a layered USD asset:
1. Deactivates /magician/joints/joint_suction and /magician/link_suction (collision & visual).
2. Mounts a parallel 2-finger gripper beneath /magician/link_6:
   - /magician/gripper_base (0.020 x 0.040 x 0.015 m, fixed to link_6 via PhysicsFixedJoint)
   - /magician/left_finger  (0.012 x 0.006 x 0.035 m, RigidBody + Box Collision + high-friction PhysicsMaterial)
   - /magician/right_finger (0.012 x 0.006 x 0.035 m, RigidBody + Box Collision + high-friction PhysicsMaterial)
3. Adds symmetric prismatic finger joints:
   - /magician/joints/left_finger_joint  (axis Y, limits [0.0, 0.014] m -> moves +Y)
   - /magician/joints/right_finger_joint (axis Y, limits [0.0, 0.014] m -> moves -Y via 180 deg joint frame)
   - Finger inner gap: 0.002 m (closed at q=0.0) to 0.030 m (open at q=0.014).
   - PhysicsDriveAPI:linear (stiffness=500.0, damping=50.0, maxForce=20.0).
"""

import os
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

PROJ_DIR = r"C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin"
DOBOT_SRC_USD = os.path.join(
    PROJ_DIR,
    "external",
    "Dobot-Magician-DT-IsaacSim-Extension",
    "load_dobot",
    "load_dobot.usd",
)
OUT_USD = os.path.join(PROJ_DIR, "assets", "load_dobot_gripper.usd")


def _quatd_to_quatf(qd: Gf.Quatd) -> Gf.Quatf:
    im = qd.GetImaginary()
    return Gf.Quatf(float(qd.GetReal()), Gf.Vec3f(float(im[0]), float(im[1]), float(im[2])))


def create_visual_material(stage: Usd.Stage, path: str, color_rgb, metallic=0.2, roughness=0.4) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def create_physics_material(
    stage: Usd.Stage,
    path: str,
    static_friction: float = 1.4,
    dynamic_friction: float = 1.3,
    restitution: float = 0.0,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    phys_api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_api.CreateStaticFrictionAttr(float(static_friction))
    phys_api.CreateDynamicFrictionAttr(float(dynamic_friction))
    phys_api.CreateRestitutionAttr(float(restitution))
    return mat


def create_rigid_box_link(
    stage: Usd.Stage,
    prim_path: str,
    size_xyz: tuple[float, float, float],
    world_pos: Gf.Vec3d,
    mass: float,
    diag_inertia: tuple[float, float, float],
    visual_mat: UsdShade.Material,
    physics_mat: UsdShade.Material | None = None,
):
    """Create a rigid body link Xform (unit scale) with a child Box Cube (visual + Box collider)."""
    xf = UsdGeom.Xform.Define(stage, prim_path)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(world_pos)
    xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    xf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))

    prim = xf.GetPrim()
    rb_api = UsdPhysics.RigidBodyAPI.Apply(prim)
    rb_api.CreateRigidBodyEnabledAttr(True)

    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(float(mass))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diag_inertia))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    # Native USD Cube (size=1.0 scaled by size_xyz) serves as both visual and exact Box collider
    cube = UsdGeom.Cube.Define(stage, f"{prim_path}/geometry")
    cube.CreateSizeAttr(1.0)
    cube.ClearXformOpOrder()
    cube.AddScaleOp().Set(Gf.Vec3f(*size_xyz))

    cube_prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(cube_prim)

    # Bind visual material (default purpose)
    binding_api = UsdShade.MaterialBindingAPI.Apply(cube_prim)
    binding_api.Bind(visual_mat)

    # Bind physics material (purpose="physics") for high friction
    if physics_mat is not None:
        binding_api.Bind(physics_mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    return prim


def build_dobot_gripper():
    # First inspect source stage to get exact link_6 world transform
    src_stage = Usd.Stage.Open(DOBOT_SRC_USD)
    link6_prim = src_stage.GetPrimAtPath("/magician/link_6")
    assert link6_prim and link6_prim.IsValid(), "/magician/link_6 not found!"
    m_link6 = UsdGeom.Xformable(link6_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    # Create new layered USD referencing load_dobot.usd via relative subLayer path
    os.makedirs(os.path.dirname(OUT_USD), exist_ok=True)
    if os.path.exists(OUT_USD):
        os.remove(OUT_USD)

    stage = Usd.Stage.CreateNew(OUT_USD)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    rel_src = os.path.relpath(DOBOT_SRC_USD, os.path.dirname(OUT_USD)).replace("\\", "/")
    stage.GetRootLayer().subLayerPaths.append(rel_src)

    magician = stage.OverridePrim("/magician")
    stage.SetDefaultPrim(magician)

    # 0. Move ArticulationRootAPI from hardcoded world FixedJoint (/magician/root_joint) to /magician/base_link
    #    (which has RigidBodyAPI) so Isaac Lab's ArticulationCfg (pos, rot, fix_root_link=True, multi-env) works cleanly.
    root_joint = stage.OverridePrim("/magician/root_joint")
    root_joint.SetActive(False)
    base_link = stage.OverridePrim("/magician/base_link")
    UsdPhysics.ArticulationRootAPI.Apply(base_link)

    # 1. Remove / deactivate suction cup link & fixed joint (disables both visual & collision)
    suction_link = stage.OverridePrim("/magician/link_suction")
    suction_link.SetActive(False)

    suction_joint = stage.OverridePrim("/magician/joints/joint_suction")
    suction_joint.SetActive(False)

    # 2. Materials (Visual + High-friction PhysicsMaterial for fingers)
    UsdGeom.Scope.Define(stage, "/magician/GripperMaterials")
    mat_base_vis = create_visual_material(
        stage, "/magician/GripperMaterials/GripperBaseMat", (0.20, 0.22, 0.26), metallic=0.6, roughness=0.35
    )
    mat_finger_vis = create_visual_material(
        stage, "/magician/GripperMaterials/GripperFingerMat", (0.85, 0.35, 0.10), metallic=0.1, roughness=0.55
    )
    mat_finger_phys = create_physics_material(
        stage,
        "/magician/GripperMaterials/GripperFingerPhysMat",
        static_friction=1.4,
        dynamic_friction=1.3,
        restitution=0.0,
    )

    # 3. Geometry & placement (in /magician world frame at rest pose, aligned vertically downward -Z)
    # link_6 front underside (X in [-0.151, -0.130]) has min Z = 0.3810 m;
    # link_6 rear hub is at X in [-0.115, -0.095].
    # Place gripper_base (X=0.020, Y=0.040, Z=0.015 m) at X=-0.140, Y=0.0, Z=0.3725 m:
    #   - X spans [-0.150, -0.130] (clear of link_6 rear hub & link_5)
    #   - Z spans [0.3650, 0.3800] (1.0 mm below link_6 front underside -> zero overlap)
    #   - Y spans [-0.020, +0.020] (0.040 m linear rail for symmetric Y-axis finger opening)
    gb_size = (0.020, 0.040, 0.015)
    gb_pos = Gf.Vec3d(-0.140, 0.0, 0.3725)

    # Fingers: X=0.012 m, Y=0.006 m (thickness along opening axis), Z=0.035 m (vertical downward)
    # Placed 0.5 mm below gripper_base bottom (Z=0.3650):
    #   - finger top at Z = 0.3645, center at Z = 0.3470, tip at Z = 0.3295 m
    #   - Closed rest pose (q = 0.0): centers at Y = ±0.004 m -> inner faces at ±0.001 m -> gap = 0.002 m
    #   - Max open (q = +0.014 m):    centers at Y = ±0.018 m -> inner faces at ±0.015 m -> gap = 0.030 m
    finger_size = (0.012, 0.006, 0.035)
    finger_z_offset = -(gb_size[2] / 2.0 + 0.0005 + finger_size[2] / 2.0)  # -0.0255 m
    finger_closed_y = 0.004  # inner gap = 2 * (0.004 - 0.003) = 0.002 m
    finger_stroke = 0.014    # max gap   = 0.002 + 2 * 0.014   = 0.030 m

    lf_pos = gb_pos + Gf.Vec3d(0.0, +finger_closed_y, finger_z_offset)
    rf_pos = gb_pos + Gf.Vec3d(0.0, -finger_closed_y, finger_z_offset)

    create_rigid_box_link(
        stage=stage,
        prim_path="/magician/gripper_base",
        size_xyz=gb_size,
        world_pos=gb_pos,
        mass=0.04,
        diag_inertia=(1.0e-5, 1.0e-5, 1.0e-5),
        visual_mat=mat_base_vis,
        physics_mat=None,
    )
    create_rigid_box_link(
        stage=stage,
        prim_path="/magician/left_finger",
        size_xyz=finger_size,
        world_pos=lf_pos,
        mass=0.01,
        diag_inertia=(2.0e-6, 2.0e-6, 2.0e-6),
        visual_mat=mat_finger_vis,
        physics_mat=mat_finger_phys,
    )
    create_rigid_box_link(
        stage=stage,
        prim_path="/magician/right_finger",
        size_xyz=finger_size,
        world_pos=rf_pos,
        mass=0.01,
        diag_inertia=(2.0e-6, 2.0e-6, 2.0e-6),
        visual_mat=mat_finger_vis,
        physics_mat=mat_finger_phys,
    )

    # 4. Fixed joint connecting link_6 -> gripper_base
    # Compute gripper_base pose expressed in link_6 local frame: M_rel = M_gb * M_link6^-1
    m_gb = Gf.Matrix4d(1.0)
    m_gb.SetTranslate(gb_pos)
    m_rel = m_gb * m_link6.GetInverse()
    rel_pos = m_rel.ExtractTranslation()
    rel_rot = _quatd_to_quatf(m_rel.ExtractRotationQuat())

    fixed_joint = UsdPhysics.FixedJoint.Define(stage, "/magician/joints/joint_gripper_base")
    fixed_joint.CreateBody0Rel().SetTargets(["/magician/link_6"])
    fixed_joint.CreateBody1Rel().SetTargets(["/magician/gripper_base"])
    fixed_joint.CreateLocalPos0Attr(Gf.Vec3f(float(rel_pos[0]), float(rel_pos[1]), float(rel_pos[2])))
    fixed_joint.CreateLocalRot0Attr(rel_rot)
    fixed_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    fixed_joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    fixed_joint.CreateCollisionEnabledAttr(False)

    # 5. Symmetric Prismatic Joints: left_finger_joint (+Y) & right_finger_joint (-Y via 180° Z joint frame)
    # Both joints share identical command semantics: q = 0.0 (closed, gap=2mm) -> q = +0.014 (open, gap=30mm)
    rot_id = Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    rot_z180 = Gf.Quatf(0.0, 0.0, 0.0, 1.0)  # 180 deg around Z flips +Y to -Y

    finger_joint_specs = [
        ("left_finger_joint", "/magician/left_finger", Gf.Vec3f(0.0, +finger_closed_y, finger_z_offset), rot_id),
        ("right_finger_joint", "/magician/right_finger", Gf.Vec3f(0.0, -finger_closed_y, finger_z_offset), rot_z180),
    ]

    for j_name, body1_path, local_pos0, j_rot in finger_joint_specs:
        j_prim_path = f"/magician/joints/{j_name}"
        pj = UsdPhysics.PrismaticJoint.Define(stage, j_prim_path)
        pj.CreateAxisAttr("Y")
        pj.CreateBody0Rel().SetTargets(["/magician/gripper_base"])
        pj.CreateBody1Rel().SetTargets([body1_path])
        pj.CreateLocalPos0Attr(local_pos0)
        pj.CreateLocalRot0Attr(j_rot)
        pj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        pj.CreateLocalRot1Attr(j_rot)
        pj.CreateLowerLimitAttr(0.0)
        pj.CreateUpperLimitAttr(float(finger_stroke))
        pj.CreateCollisionEnabledAttr(False)

        drive = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(5000.0)
        drive.CreateDampingAttr(200.0)
        drive.CreateMaxForceAttr(60.0)
        drive.CreateTargetPositionAttr(0.0)

    stage.GetRootLayer().Save()
    print(f"[BUILD] Saved Dobot parallel gripper USD: {OUT_USD}")


def verify_built_usd():
    print("\n=== Verifying load_dobot_gripper.usd ===")
    s = Usd.Stage.Open(OUT_USD)
    print("metersPerUnit:", UsdGeom.GetStageMetersPerUnit(s), "upAxis:", UsdGeom.GetStageUpAxis(s), "defaultPrim:", s.GetDefaultPrim().GetPath())

    suction_p = s.GetPrimAtPath("/magician/link_suction")
    suction_j = s.GetPrimAtPath("/magician/joints/joint_suction")
    print("link_suction active:", suction_p.IsActive() if suction_p else None)
    print("joint_suction active:", suction_j.IsActive() if suction_j else None)

    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for ppath in ["/magician/link_6", "/magician/gripper_base", "/magician/left_finger", "/magician/right_finger"]:
        p = s.GetPrimAtPath(ppath)
        bb = bc.ComputeWorldBound(p).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        sz = mx - mn
        print(f"  {ppath:24s} | size=({sz[0]:.4f},{sz[1]:.4f},{sz[2]:.4f}) | min=({mn[0]:.4f},{mn[1]:.4f},{mn[2]:.4f}) | max=({mx[0]:.4f},{mx[1]:.4f},{mx[2]:.4f})")

    print("Active Joints:")
    for p in s.Traverse():
        if "Joint" in p.GetTypeName():
            axis = p.GetAttribute("physics:axis").Get() if p.HasAttribute("physics:axis") else None
            low = p.GetAttribute("physics:lowerLimit").Get() if p.HasAttribute("physics:lowerLimit") else None
            high = p.GetAttribute("physics:upperLimit").Get() if p.HasAttribute("physics:upperLimit") else None
            b0 = [str(t) for t in p.GetRelationship("physics:body0").GetTargets()]
            b1 = [str(t) for t in p.GetRelationship("physics:body1").GetTargets()]
            print(f"  {str(p.GetPath()):38s} | {p.GetTypeName():22s} | axis={axis} | lim=[{low}, {high}] | {b0} -> {b1}")


if __name__ == "__main__":
    build_dobot_gripper()
    verify_built_usd()
