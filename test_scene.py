r"""Step 2+: Isaac Lab InteractiveScene 場景整合與平行夾爪開合驗證腳本。

放入：
  - 地面 (GroundPlane) 與工作桌 (Table, 桌面高度 Z = 0.75 m)
  - Dobot Magician + 平行夾爪 (load_dobot_gripper.usd，固定於桌面，朝向 +X)
  - 客製化 6 孔圓錐導引端子台 (靜態碰撞體，固定於手臂工作範圍內的桌面)
  - O 型端子 (剛體 + convexDecomposition，於端子台旁上方 3 cm 釋放驗證重力與碰撞)
  - 模擬迴圈中讓平行夾爪重複「張開 (30 mm) → 閉合 (2 mm)」動作

執行方式 (於 C:\Users\student\IsaacLab 下執行，預設開啟 3D 視窗)：
  uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\test_scene.py
"""

from __future__ import annotations

import argparse
import math
import os

from isaaclab.app import AppLauncher

# CLI 參數（預設開啟 GUI，不開 headless）
parser = argparse.ArgumentParser(description="Dobot Magician Parallel Gripper + Terminal Scene 驗證")
parser.add_argument("--num_envs", type=int, default=1, help="環境數量 (預設 1)")
parser.add_argument("--max_steps", type=int, default=0, help="模擬步數上限 (0 表示持續執行直到關閉視窗)")
parser.add_argument("--headless_test", action="store_true", help="僅用於自動化無頭物理驗證，一般執行請勿加此參數")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Isaac Lab 3.1 預設若未指定 --visualizer 會走 headless；這裡預設開啟 kit 3D 視窗
if not args_cli.headless_test and not getattr(args_cli, "visualizer", None):
    args_cli.visualizer = ["kit"]

# 啟動 Omniverse / Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""以下匯入需在 AppLauncher 啟動後執行。"""

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

# 專案與資產路徑
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOBOT_GRIPPER_USD = os.path.join(SCRIPT_DIR, "assets", "load_dobot_gripper.usd")
TERMINAL_BLOCK_USD = os.path.join(SCRIPT_DIR, "assets", "custom_terminal_block.usd")
O_TERMINAL_USD = os.path.join(SCRIPT_DIR, "assets", "cleanterminal.usd")

TABLE_HEIGHT = 0.75  # 桌面頂部高度 (m)


@configclass
class DobotTerminalSceneCfg(InteractiveSceneCfg):
    """Dobot Magician (平行夾爪版) 端子組裝驗證場景配置。"""

    # 1. 地面
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # 2. 燈光
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85)),
    )

    # 3. 工作桌 (寬 0.90 m, 深 0.70 m, 高 0.75 m -> 桌面在 Z = 0.75 m)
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

    # 4. Dobot Magician + 平行夾爪 (底座固定於桌面，繞 Z 轉 180° 使手臂自然朝 +X 工作區伸展)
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
            rot=(0.0, 0.0, 0.0, 1.0),  # (w, x, y, z) -> 繞 Z 轉 180°，將 Dobot 原生 -X 伸展方向對齊 +X
            joint_pos={
                "joint_1": 0.0,
                "joint_2": 0.35,
                "joint_5": 0.45,
                "joint_6": 0.80,  # 補償 joint_2 + joint_5 傾角，使夾爪垂直朝下 (-Z)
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

    # 5. 客製化 6 孔圓錐導引端子台 (靜態碰撞體，正對夾爪下方 X=-0.23 m, Y=-0.04 m)
    terminal_block = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TerminalBlock",
        spawn=sim_utils.UsdFileCfg(
            usd_path=TERMINAL_BLOCK_USD,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(-0.23, -0.04, TABLE_HEIGHT),
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity in Isaac Lab 3.1
        ),
    )

    # 6. O 型端子 (剛體，置於端子台旁 X=-0.23 m, Y=+0.05 m，桌面正上方 3 cm 驗證自由落體與碰撞)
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
            pos=(-0.23, 0.05, TABLE_HEIGHT + 0.03),
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity in Isaac Lab 3.1
        ),
    )


def run_simulator(sim: SimulationContext, scene: InteractiveScene):
    """執行物理模擬迴圈，重複進行夾爪張開/閉合驗證。"""
    robot = scene["robot"]
    o_terminal = scene["o_terminal"]

    print("\n" + "=" * 68)
    print("[INFO] Scene initialized with Dobot Magician Parallel Gripper!")
    print(f"[INFO] Robot joint names: {robot.joint_names}")
    print(f"[INFO] Robot body names:  {robot.body_names}")
    limits = robot.data.soft_joint_pos_limits.torch[0].cpu().numpy()
    for name, (low, high) in zip(robot.joint_names, limits):
        unit = "m" if "finger" in name else "rad"
        print(f"       - {name:18s}: [{low:+.4f}, {high:+.4f}] {unit}")
    print("=" * 68 + "\n")

    # 查詢夾爪關節與剛體索引
    lf_j_idx = robot.joint_names.index("left_finger_joint")
    rf_j_idx = robot.joint_names.index("right_finger_joint")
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
    step_count = 0
    cycle_period_s = 2.4  # 每 2.4 秒完成一次「張開保持 → 閉合保持」循環

    while simulation_app.is_running():
        t = step_count * sim_dt
        # 梯形波（張開 30mm 保持 → 閉合 2mm 保持），便於清楚觀察兩個極限位置
        u = (t % cycle_period_s) / cycle_period_s
        if u < 0.30:
            ratio = 1.0
        elif u < 0.50:
            ratio = 1.0 - (u - 0.30) / 0.20
        elif u < 0.80:
            ratio = 0.0
        else:
            ratio = (u - 0.80) / 0.20
        finger_cmd = 0.014 * ratio

        target_joint_pos[:, lf_j_idx] = finger_cmd
        target_joint_pos[:, rf_j_idx] = finger_cmd
        robot.set_joint_position_target(target_joint_pos)

        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)
        step_count += 1

        if step_count in (1, 90, 180, 220, 288) or (step_count % 288 == 0):
            q_now = robot.data.joint_pos.torch[0].cpu()
            lf_pos = robot.data.body_pos_w.torch[0, lf_b_idx].cpu()
            rf_pos = robot.data.body_pos_w.torch[0, rf_b_idx].cpu()
            gb_pos = robot.data.body_pos_w.torch[0, gb_b_idx].cpu()
            gb_quat = robot.data.body_quat_w.torch[0, gb_b_idx].cpu()
            bl_quat = robot.data.body_quat_w.torch[0, 0].cpu().tolist()
            # 計算兩指內側實際間距 (兩指中心距離減去單指厚度 0.006 m)
            center_dist = torch.norm(lf_pos - rf_pos).item()
            inner_gap_mm = (center_dist - 0.006) * 1000.0
            # 計算 gripper_base 局部 +Z 軸在世界座標的方向 (驗證是否垂直朝下)
            w, x, y, z = gb_quat.tolist()
            z_axis_w = (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
            ot_pos = o_terminal.data.root_pos_w.torch[0].cpu().tolist()
            print(
                f"[STEP {step_count:4d} | t={t:4.2f}s] cmd={finger_cmd*1000:4.1f}mm | "
                f"q_L={q_now[lf_j_idx]*1000:4.1f}mm q_R={q_now[rf_j_idx]*1000:4.1f}mm | "
                f"gap={inner_gap_mm:4.1f}mm | gb_z=({z_axis_w[0]:+.2f},{z_axis_w[1]:+.2f},{z_axis_w[2]:+.2f}) | "
                f"gb_pos=({gb_pos[0]:.3f},{gb_pos[1]:.3f},{gb_pos[2]:.3f}) | bl_q={[round(v,2) for v in bl_quat]} | OT_z={ot_pos[2]:.4f}m"
            )

        if args_cli.max_steps > 0 and step_count >= args_cli.max_steps:
            break


def main():
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=2,
        device=args_cli.device,
    )
    sim = SimulationContext(sim_cfg)

    # 設定初始觀察視角，近距離對準平行夾爪、端子台與 O 型端子
    sim.set_camera_view(eye=[-0.58, 0.40, 1.12], target=[-0.16, 0.0, 0.86])

    scene_cfg = DobotTerminalSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
