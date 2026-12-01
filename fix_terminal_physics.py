"""Inspect and fix physics properties for cleanterminal.usd and custom_terminal_block.usd."""
import os
import shutil
from pxr import Gf, Usd, UsdGeom, UsdPhysics

PROJ_DIR = r"C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin"
ASSETS_DIR = os.path.join(PROJ_DIR, "assets")


def fix_o_terminal(usd_path: str):
    print(f"\n=== Fixing O-Terminal: {usd_path} ===")
    stage = Usd.Stage.Open(usd_path)

    # 1. Verify units and upAxis
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    # Remove stray Omniverse viewport /Render prim if present
    if stage.GetPrimAtPath("/Render"):
        stage.RemovePrim("/Render")

    root = stage.GetPrimAtPath("/OTerminal")
    assert root and root.IsValid(), "/OTerminal prim not found!"
    stage.SetDefaultPrim(root)

    # 2. Compute current world bounding box of all child meshes to center XY and set bottom Z = 0
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bb = bc.ComputeWorldBound(root).ComputeAlignedRange()
    wmin, wmax = bb.GetMin(), bb.GetMax()
    cx = 0.5 * (wmin[0] + wmax[0])
    cy = 0.5 * (wmin[1] + wmax[1])
    min_z = wmin[2]
    print(f"  Before normalize: world min={tuple(round(v, 5) for v in wmin)}, max={tuple(round(v, 5) for v in wmax)}")

    # Reset /OTerminal root transform to identity and adjust child mesh transforms so
    # local bottom center is at (0, 0, 0).
    root_xf = UsdGeom.Xformable(root)
    root_mat = root_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    shift = Gf.Vec3d(-cx, -cy, -min_z)

    # First bake each child's world offset + shift into its local translate
    for child in root.GetChildren():
        if child.GetTypeName() == "Mesh":
            c_xf = UsdGeom.Xformable(child)
            c_world = c_xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = c_world.ExtractTranslation() + shift
            c_xf.ClearXformOpOrder()
            c_xf.AddTranslateOp().Set(t)

    root_xf.ClearXformOpOrder()
    root_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    root_xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    root_xf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))

    # 3. Ensure RigidBodyAPI + realistic MassAPI (5 g) on /OTerminal
    if not root.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(root)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.GetMassAttr().Set(0.005)

    # 4. Ensure CollisionAPI + MeshCollisionAPI (convexDecomposition) on Ring, Neck, Barrel
    for part_name in ("Ring", "Neck", "Barrel"):
        prim = stage.GetPrimAtPath(f"/OTerminal/{part_name}")
        assert prim and prim.IsValid(), f"/OTerminal/{part_name} not found!"
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(prim)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_col.GetApproximationAttr().Set("convexDecomposition")

    stage.GetRootLayer().Save()

    # Re-verify
    bc2 = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bb2 = bc2.ComputeWorldBound(root).ComputeAlignedRange()
    print(f"  After normalize:  world min={tuple(round(v, 5) for v in bb2.GetMin())}, max={tuple(round(v, 5) for v in bb2.GetMax())}")
    for part_name in ("Ring", "Neck", "Barrel"):
        prim = stage.GetPrimAtPath(f"/OTerminal/{part_name}")
        approx = prim.GetAttribute("physics:approximation").Get()
        print(f"  /OTerminal/{part_name}: schemas={list(prim.GetAppliedSchemas())}, approx={approx}")


def fix_terminal_block(usd_path: str):
    print(f"\n=== Fixing Terminal Block: {usd_path} ===")
    stage = Usd.Stage.Open(usd_path)

    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    mesh_count = 0
    for prim in stage.Traverse():
        # Ensure NO RigidBodyAPI anywhere (static collider)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)

        if prim.GetTypeName() == "Mesh":
            UsdPhysics.CollisionAPI.Apply(prim)
            mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
            mesh_col.GetApproximationAttr().Set("convexHull")
            mesh_count += 1

    stage.GetRootLayer().Save()
    print(f"  Applied static convexHull collision to {mesh_count} meshes (no RigidBodyAPI).")


def main():
    o_term_path = os.path.join(ASSETS_DIR, "cleanterminal.usd")
    tb_assets_path = os.path.join(ASSETS_DIR, "custom_terminal_block.usd")
    tb_root_path = os.path.join(PROJ_DIR, "custom_terminal_block.usd")

    fix_o_terminal(o_term_path)
    fix_terminal_block(tb_assets_path)
    shutil.copy2(tb_assets_path, tb_root_path)
    print(f"  Synced updated terminal block USD to {tb_root_path}")


if __name__ == "__main__":
    main()
