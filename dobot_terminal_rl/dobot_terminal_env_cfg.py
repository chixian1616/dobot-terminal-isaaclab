"""Dobot-Terminal-Gripper-Direct-v0 環境與場景配置 (Isaac Lab 3.1 DirectRLEnvCfg)。

嚴格遵守 Isaac Lab 3.1 規範：
- 所有四元數順序為 (x, y, z, w)，單位四元數為 (0.0, 0.0, 0.0, 1.0)。
- 沿用 render_check.py 驗證正確的桌面高度、手臂底座、端子台與 O 型端子座標。
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(PROJ_DIR, "assets")

DOBOT_GRIPPER_USD = os.path.join(ASSETS_DIR, "load_dobot_gripper.usd")
TERMINAL_BLOCK_USD = os.path.join(ASSETS_DIR, "custom_terminal_block.usd")
O_TERMINAL_USD = os.path.join(ASSETS_DIR, "cleanterminal.usd")

# 沿用 render_check.py 已驗證之場景幾何參數 (公尺)
TABLE_HEIGHT = 0.75
TABLE_CENTER_LOCAL = (-0.15, 0.0, TABLE_HEIGHT / 2.0)
TABLE_SIZE = (0.90, 0.70, TABLE_HEIGHT)

TERMINAL_BLOCK_POS_LOCAL = (-0.23, -0.04, TABLE_HEIGHT)
O_TERMINAL_POS_LOCAL = (-0.23, 0.05, TABLE_HEIGHT + 0.002)

# Pin_1 在 custom_terminal_block.usd 局部座標: X=-0.014, Y=+0.009, 底座頂 Z=0.015, 圓錐頂點 Z=0.037
PIN_1_TIP_LOCAL = (
    TERMINAL_BLOCK_POS_LOCAL[0] - 0.014,
    TERMINAL_BLOCK_POS_LOCAL[1] + 0.009,
    TERMINAL_BLOCK_POS_LOCAL[2] + 0.037,
)
PIN_1_BASE_Z = TERMINAL_BLOCK_POS_LOCAL[2] + 0.015  # 0.765 m (端子台底座頂面)


@configclass
class DobotTerminalSceneCfg(InteractiveSceneCfg):
    """支援多環境平行複製的 Dobot 平行夾爪端子插接場景配置。"""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=800.0, color=(0.88, 0.88, 0.88)),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.25,
                dynamic_friction=0.20,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.32, 0.28),
                roughness=0.65,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=TABLE_CENTER_LOCAL,
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity
        ),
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
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity
            joint_pos={
                "joint_1": 0.0,
                "joint_2": 0.45,
                "joint_5": 0.65,
                "joint_6": 1.10,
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
                stiffness=5000.0,
                damping=200.0,
            ),
        },
    )

    terminal_block = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TerminalBlock",
        spawn=sim_utils.UsdFileCfg(
            usd_path=TERMINAL_BLOCK_USD,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=TERMINAL_BLOCK_POS_LOCAL,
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
            pos=O_TERMINAL_POS_LOCAL,
            rot=(0.0, 0.0, 0.0, 1.0),  # (x, y, z, w) identity
        ),
    )


@configclass
class DobotTerminalEnvCfg(DirectRLEnvCfg):
    """Dobot-Terminal-Gripper-Direct-v0 強化學習環境配置。"""

    # 模擬與控制頻率：120 Hz 物理步、decimation=4 -> 30 Hz 策略控制
    decimation: int = 4
    episode_length_s: float = 8.0

    # 動作空間 (5 維): 4 個手臂關節增量 + 1 個對稱夾爪開合指令
    action_space: int = 5
    # 觀測空間 (35 維):
    #   joint_pos(6) + joint_vel(6)
    #   + gripper_center_pos(3) + gripper_quat_xyzw(4)
    #   + o_terminal_pos(3) + o_terminal_quat_xyzw(4)
    #   + pin1_tip_pos(3)
    #   + vec_grip_to_ot(3) + vec_ot_to_pin1(3)
    observation_space: int = 35
    state_space: int = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=decimation,
    )

    scene: DobotTerminalSceneCfg = DobotTerminalSceneCfg(
        num_envs=16,
        env_spacing=1.5,
        replicate_physics=True,
    )

    # 動作縮放與夾爪行程
    arm_delta_scale: float = 0.05  # rad / policy step
    finger_min_pos: float = 0.0    # 閉合 (內距 2 mm)
    finger_max_pos: float = 0.014  # 全開 (內距 30 mm)
    # 手指高度 0.035 m (半高 0.0175 m)，TCP 設於指尖底端上方 3 mm -> 局部 Z 偏移 = -0.0145 m
    tcp_finger_z_offset: float = -0.0145

    # 場景幾何常數
    table_height: float = TABLE_HEIGHT
    table_x_bounds: tuple[float, float] = (-0.60, 0.30)
    table_y_bounds: tuple[float, float] = (-0.35, 0.35)
    o_terminal_init_pos: tuple[float, float, float] = O_TERMINAL_POS_LOCAL
    o_terminal_xy_noise: float = 0.01  # Reset 隨機擾動 ±0.01 m

    pin1_tip_local: tuple[float, float, float] = PIN_1_TIP_LOCAL
    pin1_base_z: float = PIN_1_BASE_Z
    above_pin_offset_z: float = 0.02  # 階段 3 目標：圓錐頂點正上方 0.02 m

    # 階段判定門檻（第四輪：合理搬運高度 3~8 cm、放寬套入 XY 至 10 mm 利用圓錐導引）
    approach_open_dist: float = 0.030       # 僅在 TCP 距端子 > 30 mm 時給予微幅張開引導
    grasp_xy_threshold: float = 0.015       # grasp_close 放寬至 XY 誤差 < 15 mm
    grasp_z_threshold: float = 0.015        # grasp_close 放寬至 Z 誤差 < 15 mm
    lift_start_threshold: float = 0.003     # 高於桌面 > 3 mm 啟動搬運高度獎勵
    lift_carry_min_h: float = 0.030         # 理想搬運高度下限：桌面 + 3 cm (Z = 0.78 m)
    lift_carry_max_h: float = 0.080         # 理想搬運高度上限：桌面 + 8 cm (Z = 0.83 m)
    lift_overhigh_h: float = 0.120          # 超過桌面 12 cm (Z = 0.87 m) 後抬升獎勵遞減
    lift_height_threshold: float = 0.010    # 桌面 + 10 mm 以上啟用對準、水平與套入
    lift_sustain_threshold: float = 0.015   # 桌面 + 15 mm 以上給予抬升維持獎勵
    gripper_closed_threshold: float = 0.0065  # 單指行程 < 6.5 mm (內距 < 15 mm) 視為閉合
    gripper_open_threshold: float = 0.0090    # 單指行程 > 9.0 mm (內距 > 20 mm) 視為張開釋放
    xy_align_threshold: float = 0.010         # 階段 4 放寬 XY 誤差 < 10 mm（配合圓錐導引斜面）
    seated_z_tolerance: float = 0.008         # 端子套到底：落於底座上方 0 ~ 8 mm
    retract_z_threshold: float = 0.820        # 釋放後退爪高度：TCP 升至針尖 (0.787 m) 上方約 3.3 cm
    # OTerminal 局部座標中，中空圓環孔洞中心偏移 (cleanterminal.usd 實測)
    ot_ring_local_offset: tuple[float, float, float] = (-0.00585, 0.0, 0.0023)

    # 獎勵權重（v6_p5：保留壓穩尺規，並提高 time_bonus 確保退爪完成立即結束最划算）
    rew_reach_scale: float = 1.0
    rew_approach_open_scale: float = 0.1
    rew_grasp_close_scale: float = 0.8
    rew_lift_height_scale: float = 1.5
    rew_lift_sustain_scale: float = 0.5
    rew_ot_level_scale: float = 6.0
    rew_align_scale: float = 15.0
    rew_insert_scale: float = 25.0
    rew_success_bonus: float = 300.0
    rew_success_time_bonus: float = 85.0
    rew_action_rate_scale: float = -0.003
    rew_dropped_penalty: float = -10.0
