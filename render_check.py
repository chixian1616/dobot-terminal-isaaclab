r"""Headless 雙鏡頭渲染驗收腳本 (render_check.py)。

功能：
  1. 全程 headless + enable_cameras 執行，避免 3D GUI 卡頓。
  2. 在 InteractiveScene 中架設兩個固定攝影機（於 USD 階段即設定正確 OpenGL Look-At 姿態）：
     - camera_overview：斜 45 度俯視全景
     - camera_gripper ：近拍平行夾爪、客製化端子台與 O 型端子
  3. 分別在「夾爪全開 (30 mm)」與「夾爪閉合 (2 mm)」兩個時間點存成 PNG：
     - view_overview_open.png
     - view_overview_close.png
     - view_gripper_open.png
     - view_gripper_close.png
  4. 印出手臂底座、夾爪中心、端子台、O 型端子的世界座標與水平距離，
     確認三者位於手臂正前方可達範圍內（非背對）。

執行方式 (於 C:\Users\student\IsaacLab 下執行)：
  uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\render_check.py --headless --enable_cameras
"""

from __future__ import annotations

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Headless dual-camera render check for Dobot parallel gripper scene")
parser.add_argument("--headless", action="store_true", default=True, help="以無頭模式執行 (預設開啟)")
parser.add_argument("--enable_cameras", action="store_true", default=True, help="啟用離屏相機渲染 (預設開啟)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# 確保全程 headless + 啟用相機渲染（不開啟視窗），並在匯入 pxr / isaaclab.sim 前啟動 Kit
args_cli.headless = True
args_cli.enable_cameras = True
args_cli.visualizer = None

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""以下匯入需在 AppLauncher 啟動後執行。"""

import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sensors.camera.utils import save_images_to_file
from isaaclab.utils import configclass
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOBOT_GRIPPER_USD = os.path.join(SCRIPT_DIR, "assets", "load_dobot_gripper.usd")
TERMINAL_BLOCK_USD = os.path.join(SCRIPT_DIR, "assets", "custom_terminal_block.usd")
O_TERMINAL_USD = os.path.join(SCRIPT_DIR, "assets", "cleanterminal.usd")

TABLE_HEIGHT = 0.75
TERMINAL_BLOCK_POS = (-0.23, -0.04, TABLE_HEIGHT)
O_TERMINAL_INIT_POS = (-0.23, 0.05, TABLE_HEIGHT + 0.03)


def make_lookat_offset(eye: tuple[float, float, float], target: tuple[float, float, float]) -> CameraCfg.OffsetCfg:
    """依據 eye 與 target 計算 OpenGL 相機座標系的 OffsetCfg (rot 為 x, y, z, w)。"""
    eye_t = torch.tensor([eye], dtype=torch.float32)
    target_t = torch.tensor([target], dtype=torch.float32)
    rot_xyzw = quat_from_matrix(create_rotation_matrix_from_view(eye_t, target_t, up_axis="Z", device="cpu"))[0]
    return CameraCfg.OffsetCfg(
        pos=eye,
        rot=tuple(float(v) for v in rot_xyzw.tolist()),
        convention="opengl",
    )


# 兩個固定攝影機位置與注視點
OVERVIEW_EYE = (-0.68, 0.48, 1.32)
OVERVIEW_TARGET = (-0.14, 0.00, 0.88)

GRIPPER_EYE = (-0.50, 0.20, 0.98)
GRIPPER_TARGET = (-0.235, 0.00, 0.855)


@configclass
class DobotRenderSceneCfg(InteractiveSceneCfg):
    """Dobot Magician 平行夾爪驗證場景配置（含雙固定鏡頭）。"""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=700.0, color=(0.88, 0.88, 0.88)),
    )

    distant_light = AssetBaseCfg(
        prim_path="/World/DistantLight",
        spawn=sim_utils.DistantLightCfg(intensity=1200.0, color=(1.0, 0.98, 0.95)),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.90, 0.70, TABLE_HEIGHT),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.32, 0.28),
                roughness=0.65,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.15, 0.0, TABLE_HEIGHT / 2.0)),
    )

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=DOBOT_GRIPPER_USD,
            activate_contact_sensors=False,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, TABLE_HEIGHT + 0.002),
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity in Isaac Lab 3.1
            joint_pos={
                "joint_1": 0.0,
                "joint_2": 0.45,
                "joint_5": 0.65,
                "joint_6": 1.10,  # 補償 joint_2 + joint_5，使夾爪垂直朝下
                "left_finger_joint": 0.014,
                "right_finger_joint": 0.014,
            },
        ),
        actuators={
            "dobot_arm": ImplicitActuatorCfg(
                joint_names_expr=["joint_1", "joint_2", "joint_5", "joint_6"],
                stiffness=400.0,
                damping=40.0,
            ),
            "dobot_gripper": ImplicitActuatorCfg(
                joint_names_expr=["left_finger_joint", "right_finger_joint"],
                stiffness=500.0,
                damping=50.0,
            ),
        },
    )

    terminal_block = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TerminalBlock",
        spawn=sim_utils.UsdFileCfg(
            usd_path=TERMINAL_BLOCK_USD,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=TERMINAL_BLOCK_POS,
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity
        ),
    )

    o_terminal: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/OTerminal",
        spawn=sim_utils.UsdFileCfg(
            usd_path=O_TERMINAL_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.05,
                angular_damping=0.05,
                max_depenetration_velocity=1.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=O_TERMINAL_INIT_POS,
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity
        ),
    )

    # 攝影機 1：斜 45 度俯視全景
    camera_overview = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraOverview",
        update_period=0,
        height=720,
        width=960,
        data_types=["rgb"],
        renderer_cfg=IsaacRtxRendererCfg(),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=1.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 100.0),
        ),
        offset=make_lookat_offset(OVERVIEW_EYE, OVERVIEW_TARGET),
    )

    # 攝影機 2：近拍平行夾爪與端子台
    camera_gripper = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraGripper",
        update_period=0,
        height=720,
        width=960,
        data_types=["rgb"],
        renderer_cfg=IsaacRtxRendererCfg(),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=0.4,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 100.0),
        ),
        offset=make_lookat_offset(GRIPPER_EYE, GRIPPER_TARGET),
    )


def save_camera_rgb(camera, out_path: str):
    rgb = camera.data.output["rgb"].torch[0:1]
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    save_images_to_file(rgb.float() / 255.0, out_path)
    print(f"[RENDER] Saved {out_path} (shape={tuple(rgb.shape)})")


def run_render_check(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    robot = scene["robot"]
    o_terminal = scene["o_terminal"]
    cam_overview = scene["camera_overview"]
    cam_gripper = scene["camera_gripper"]

    lf_j_idx = robot.joint_names.index("left_finger_joint")
    rf_j_idx = robot.joint_names.index("right_finger_joint")
    bl_b_idx = robot.body_names.index("base_link")
    gb_b_idx = robot.body_names.index("gripper_base")
    lf_b_idx = robot.body_names.index("left_finger")
    rf_b_idx = robot.body_names.index("right_finger")

    # 重置狀態
    root_state = o_terminal.data.default_root_state.clone()
    root_state[:, :3] += scene.env_origins
    o_terminal.write_root_pose_to_sim(root_state[:, :7])
    o_terminal.write_root_velocity_to_sim(root_state[:, 7:])

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    target_joint_pos = joint_pos.clone()
    robot.set_joint_position_target(target_joint_pos)
    scene.write_data_to_sim()

    sim_dt = sim.get_physics_dt()

    # ===== Phase 1: 夾爪全開 (q = 0.014 m, 內距 30 mm) =====
    target_joint_pos[:, lf_j_idx] = 0.014
    target_joint_pos[:, rf_j_idx] = 0.014
    for _ in range(80):
        robot.set_joint_position_target(target_joint_pos)
        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(sim_dt)
    for _ in range(5):
        sim.render()
    cam_overview.update(dt=sim_dt)
    cam_gripper.update(dt=sim_dt)

    # 讀取並印出世界座標與相對方位
    bl_pos = robot.data.body_pos_w.torch[0, bl_b_idx].cpu().tolist()
    gb_pos = robot.data.body_pos_w.torch[0, gb_b_idx].cpu().tolist()
    gb_quat = robot.data.body_quat_w.torch[0, gb_b_idx].cpu().tolist()
    lf_pos = robot.data.body_pos_w.torch[0, lf_b_idx].cpu()
    rf_pos = robot.data.body_pos_w.torch[0, rf_b_idx].cpu()
    grip_center = (0.5 * (lf_pos + rf_pos)).tolist()
    gap_open_mm = (torch.norm(lf_pos - rf_pos).item() - 0.006) * 1000.0
    ot_pos = o_terminal.data.root_pos_w.torch[0].cpu().tolist()
    tb_pos = list(TERMINAL_BLOCK_POS)

    # Isaac Lab 3.1 四元數為 (x, y, z, w)
    qx, qy, qz, qw = gb_quat
    gb_z_w = (2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy))

    def xy_info(p):
        dx, dy = p[0] - bl_pos[0], p[1] - bl_pos[1]
        return math.hypot(dx, dy), math.degrees(math.atan2(dy, dx))

    r_grip, a_grip = xy_info(grip_center)
    r_tb, a_tb = xy_info(tb_pos)
    r_ot, a_ot = xy_info(ot_pos)
    dot_tb = (grip_center[0] - bl_pos[0]) * (tb_pos[0] - bl_pos[0]) + (grip_center[1] - bl_pos[1]) * (tb_pos[1] - bl_pos[1])
    dot_ot = (grip_center[0] - bl_pos[0]) * (ot_pos[0] - bl_pos[0]) + (grip_center[1] - bl_pos[1]) * (ot_pos[1] - bl_pos[1])

    print("\n" + "=" * 72)
    print("[COORD CHECK] 世界座標與可達範圍驗證 (Open State)")
    print(f"  1. 手臂底座 (base_link)      : ({bl_pos[0]:+.4f}, {bl_pos[1]:+.4f}, {bl_pos[2]:+.4f}) m")
    print(f"  2. 夾爪底座 (gripper_base)   : ({gb_pos[0]:+.4f}, {gb_pos[1]:+.4f}, {gb_pos[2]:+.4f}) m | local +Z=({gb_z_w[0]:+.2f}, {gb_z_w[1]:+.2f}, {gb_z_w[2]:+.2f})")
    print(f"  3. 夾爪中心 (finger midpoint): ({grip_center[0]:+.4f}, {grip_center[1]:+.4f}, {grip_center[2]:+.4f}) m | r={r_grip:.3f}m, angle={a_grip:+.1f} deg")
    print(f"  4. 端子台   (TerminalBlock)  : ({tb_pos[0]:+.4f}, {tb_pos[1]:+.4f}, {tb_pos[2]:+.4f}) m | r={r_tb:.3f}m, angle={a_tb:+.1f} deg")
    print(f"  5. O 型端子 (OTerminal)      : ({ot_pos[0]:+.4f}, {ot_pos[1]:+.4f}, {ot_pos[2]:+.4f}) m | r={r_ot:.3f}m, angle={a_ot:+.1f} deg")
    print(f"  -> 夾爪全開內距              : {gap_open_mm:.2f} mm")
    print(f"  -> 端子台位於手臂正前方？    : {'YES (同側)' if dot_tb > 0 else 'NO (背對!)'} | 水平距夾爪 {math.hypot(tb_pos[0]-grip_center[0], tb_pos[1]-grip_center[1])*100:.1f} cm")
    print(f"  -> O 型端子位於手臂正前方？  : {'YES (同側)' if dot_ot > 0 else 'NO (背對!)'} | 水平距夾爪 {math.hypot(ot_pos[0]-grip_center[0], ot_pos[1]-grip_center[1])*100:.1f} cm")
    print("=" * 72 + "\n")

    save_camera_rgb(cam_overview, os.path.join(SCRIPT_DIR, "view_overview_open.png"))
    save_camera_rgb(cam_gripper, os.path.join(SCRIPT_DIR, "view_gripper_open.png"))

    # ===== Phase 2: 夾爪閉合 (q = 0.000 m, 內距 2 mm) =====
    target_joint_pos[:, lf_j_idx] = 0.0
    target_joint_pos[:, rf_j_idx] = 0.0
    for _ in range(100):
        robot.set_joint_position_target(target_joint_pos)
        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(sim_dt)
    for _ in range(5):
        sim.render()
    cam_overview.update(dt=sim_dt)
    cam_gripper.update(dt=sim_dt)

    lf_pos_c = robot.data.body_pos_w.torch[0, lf_b_idx].cpu()
    rf_pos_c = robot.data.body_pos_w.torch[0, rf_b_idx].cpu()
    gap_close_mm = (torch.norm(lf_pos_c - rf_pos_c).item() - 0.006) * 1000.0
    q_now = robot.data.joint_pos.torch[0].cpu()
    print(
        f"[CLOSE CHECK] q_L={q_now[lf_j_idx]*1000:.2f} mm, q_R={q_now[rf_j_idx]*1000:.2f} mm | "
        f"夾爪閉合內距 = {gap_close_mm:.2f} mm"
    )

    save_camera_rgb(cam_overview, os.path.join(SCRIPT_DIR, "view_overview_close.png"))
    save_camera_rgb(cam_gripper, os.path.join(SCRIPT_DIR, "view_gripper_close.png"))


def main():
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=1,
        device=args_cli.device,
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = DobotRenderSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    run_render_check(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
