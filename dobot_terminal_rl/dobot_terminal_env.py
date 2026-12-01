"""Dobot-Terminal-Gripper-Direct-v0 DirectRLEnv 實作 (Isaac Lab 3.1)。

重點規格：
- 嚴格遵守 Isaac Lab 3.1 四元數順序 (x, y, z, w)。
- 5 維動作空間：4 維手臂關節增量 (Delta Joint Position) + 1 維對稱夾爪開合 [-1, +1] -> [0, 0.014] m。
- 35 維觀測空間：6 關節位置/速度、夾爪中心座標與姿態、O 型端子座標與姿態、Pin_1 頂點座標與相對向量。
- 5 階段密集獎勵塑形（抓取 -> 搬運 -> 對準 -> 下壓套入 -> 釋放並垂直退爪上升）+ Action Rate / 掉落桌面懲罰 + 成功終止獎勵。
- 多環境安全：所有世界座標在重置與計算時均正確套用 self.scene.env_origins 偏移。
"""

from __future__ import annotations

import torch
import warp as wp

from isaaclab.envs import DirectRLEnv
from isaaclab.utils import index_fill_

from .dobot_terminal_env_cfg import DobotTerminalEnvCfg


class DobotTerminalEnv(DirectRLEnv):
    """Dobot Magician 平行夾爪夾取 O 型端子並套入 6 孔圓錐端子台強化學習環境。"""

    cfg: DobotTerminalEnvCfg

    def __init__(self, cfg: DobotTerminalEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._robot = self.scene["robot"]
        self._o_terminal = self.scene["o_terminal"]

        # 查詢關節與剛體索引
        self._arm_joint_names = ["joint_1", "joint_2", "joint_5", "joint_6"]
        self._arm_joint_ids = [self._robot.joint_names.index(n) for n in self._arm_joint_names]
        self._lf_joint_idx = self._robot.joint_names.index("left_finger_joint")
        self._rf_joint_idx = self._robot.joint_names.index("right_finger_joint")

        self._gb_body_idx = self._robot.body_names.index("gripper_base")
        self._lf_body_idx = self._robot.body_names.index("left_finger")
        self._rf_body_idx = self._robot.body_names.index("right_finger")

        # 關節限位 (num_envs, 6, 2)
        joint_limits = self._robot.data.soft_joint_pos_limits.torch
        self._arm_lower_limits = joint_limits[:, self._arm_joint_ids, 0].clone()
        self._arm_upper_limits = joint_limits[:, self._arm_joint_ids, 1].clone()

        # 各環境的目標圓錐 Pin_1 頂點世界座標與正上方對準點世界座標
        pin1_tip_local = torch.tensor(self.cfg.pin1_tip_local, dtype=torch.float32, device=self.device)
        self._pin1_tip_w = self.scene.env_origins + pin1_tip_local.unsqueeze(0)
        self._pin1_above_w = self._pin1_tip_w.clone()
        self._pin1_above_w[:, 2] += self.cfg.above_pin_offset_z

        self._o_terminal_base_pos = torch.tensor(
            self.cfg.o_terminal_init_pos, dtype=torch.float32, device=self.device
        )
        # Isaac Lab 3.1 單位四元數 (x, y, z, w)
        self._identity_quat_xyzw = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)

        # 動作與目標緩衝區
        self._actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._joint_pos_targets = self._robot.data.default_joint_pos.torch.clone()

        # 暫存狀態供 _get_rewards / _get_dones 共用，避免重複運算
        self._is_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._is_dropped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # 回合分項獎勵紀錄
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            for key in (
                "reach",
                "approach_open",
                "grasp_close",
                "lift",
                "ot_level",
                "align",
                "insert",
                "success",
                "action_rate",
                "dropped",
            )
        }

    def _setup_scene(self):
        # 場景實體已於 DobotTerminalSceneCfg (InteractiveSceneCfg) 宣告，DirectRLEnv 會自動建立
        pass

    def _compute_gripper_tcp_w(self) -> torch.Tensor:
        """計算夾爪 TCP（兩指指尖底端上方 3 mm 處）的世界座標 (num_envs, 3)。

        嚴格遵守 Isaac Lab 3.1 四元數順序 (x, y, z, w)。
        """
        lf_pos_w = self._robot.data.body_pos_w.torch[:, self._lf_body_idx, :]
        rf_pos_w = self._robot.data.body_pos_w.torch[:, self._rf_body_idx, :]
        mid_w = 0.5 * (lf_pos_w + rf_pos_w)

        gb_quat = self._robot.data.body_quat_w.torch[:, self._gb_body_idx, :]  # (x, y, z, w)
        qx, qy, qz, qw = gb_quat[:, 0], gb_quat[:, 1], gb_quat[:, 2], gb_quat[:, 3]
        local_z_w = torch.stack(
            (
                2.0 * (qx * qz + qw * qy),
                2.0 * (qy * qz - qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ),
            dim=-1,
        )
        return mid_w + self.cfg.tcp_finger_z_offset * local_z_w

    def _compute_gripper_center_w(self) -> torch.Tensor:
        """別名：回傳下移至指尖底端上方 3 mm 的 TCP 世界座標。"""
        return self._compute_gripper_tcp_w()

    def _compute_ot_ring_and_level(self) -> tuple[torch.Tensor, torch.Tensor]:
        """計算 OTerminal 中空圓環孔洞中心世界座標 (num_envs, 3) 與局部 +Z 軸和世界 +Z 軸的內積。

        嚴格遵守 Isaac Lab 3.1 四元數順序 (x, y, z, w)。
        """
        ot_pos_w = self._o_terminal.data.root_pos_w.torch
        ot_quat = self._o_terminal.data.root_quat_w.torch  # (x, y, z, w)
        qx, qy, qz, qw = ot_quat[:, 0], ot_quat[:, 1], ot_quat[:, 2], ot_quat[:, 3]

        local_x_w = torch.stack(
            (
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy + qw * qz),
                2.0 * (qx * qz - qw * qy),
            ),
            dim=-1,
        )
        local_z_w = torch.stack(
            (
                2.0 * (qx * qz + qw * qy),
                2.0 * (qy * qz - qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ),
            dim=-1,
        )
        ox, _, oz = self.cfg.ot_ring_local_offset
        ring_center_w = ot_pos_w + ox * local_x_w + oz * local_z_w
        ot_z_dot_world_z = local_z_w[:, 2]
        return ring_center_w, ot_z_dot_world_z

    def _pre_physics_step(self, actions: torch.Tensor):
        self._previous_actions.copy_(self._actions)
        self._actions = torch.clamp(actions.clone(), -1.0, 1.0)

        # 1. 前 4 維：手臂關節目標角度增量，並嚴格裁剪在關節限位內
        arm_delta = self.cfg.arm_delta_scale * self._actions[:, :4]
        new_arm_targets = self._joint_pos_targets[:, self._arm_joint_ids] + arm_delta
        new_arm_targets = torch.clamp(new_arm_targets, self._arm_lower_limits, self._arm_upper_limits)
        self._joint_pos_targets[:, self._arm_joint_ids] = new_arm_targets

        # 2. 第 5 維：[-1.0, +1.0] 線性映射到 [0.0, 0.014] m，兩指完全對稱同步
        finger_cmd = 0.5 * (self._actions[:, 4] + 1.0) * (
            self.cfg.finger_max_pos - self.cfg.finger_min_pos
        ) + self.cfg.finger_min_pos
        finger_cmd = torch.clamp(finger_cmd, self.cfg.finger_min_pos, self.cfg.finger_max_pos)
        self._joint_pos_targets[:, self._lf_joint_idx] = finger_cmd
        self._joint_pos_targets[:, self._rf_joint_idx] = finger_cmd

    def _apply_action(self):
        self._robot.set_joint_position_target_index(target=self._joint_pos_targets)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        joint_pos = self._robot.data.joint_pos.torch
        joint_vel = self._robot.data.joint_vel.torch

        # 扣除 env_origins 以維持多環境平移不變性（env 0 即為世界座標）
        env_origins = self.scene.env_origins
        grip_center_w = self._compute_gripper_center_w()
        grip_center_env = grip_center_w - env_origins
        # Isaac Lab 3.1 四元數順序為 (x, y, z, w)
        grip_quat_xyzw = self._robot.data.body_quat_w.torch[:, self._gb_body_idx, :]

        ot_pos_w = self._o_terminal.data.root_pos_w.torch
        ot_pos_env = ot_pos_w - env_origins
        ot_quat_xyzw = self._o_terminal.data.root_quat_w.torch
        ring_center_w, _ = self._compute_ot_ring_and_level()

        pin1_tip_env = self._pin1_tip_w - env_origins

        # 相對向量：改用「圓環孔洞中心」計算到 Pin_1 頂點的向量，與獎勵標準一致
        vec_grip_to_ot = ot_pos_w - grip_center_w
        vec_ot_to_pin1 = self._pin1_tip_w - ring_center_w

        obs = torch.cat(
            [
                joint_pos,        # 6
                joint_vel,        # 6
                grip_center_env,  # 3
                grip_quat_xyzw,   # 4  (x, y, z, w)
                ot_pos_env,       # 3
                ot_quat_xyzw,     # 4  (x, y, z, w)
                pin1_tip_env,     # 3
                vec_grip_to_ot,   # 3
                vec_ot_to_pin1,   # 3
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        tcp_w = self._compute_gripper_tcp_w()
        tcp_z_env = tcp_w[:, 2] - self.scene.env_origins[:, 2]
        ot_pos_w = self._o_terminal.data.root_pos_w.torch
        ot_pos_env = ot_pos_w - self.scene.env_origins
        ring_center_w, ot_z_dot_world_z = self._compute_ot_ring_and_level()
        ring_center_env = ring_center_w - self.scene.env_origins

        joint_pos = self._robot.data.joint_pos.torch
        finger_pos_mean = 0.5 * (joint_pos[:, self._lf_joint_idx] + joint_pos[:, self._rf_joint_idx])
        open_ratio = torch.clamp(
            (finger_pos_mean - self.cfg.finger_min_pos) / (self.cfg.finger_max_pos - self.cfg.finger_min_pos),
            0.0,
            1.0,
        )

        # 幾何距離與狀態旗標（對準與套入以實際圓環孔洞中心 ring_center_w 計算）
        d_tcp_to_ot = torch.linalg.norm(ot_pos_w - tcp_w, dim=-1)
        d_tcp_to_ot_xy = torch.linalg.norm(ot_pos_w[:, :2] - tcp_w[:, :2], dim=-1)
        d_tcp_to_ot_z = torch.abs(ot_pos_w[:, 2] - tcp_w[:, 2])
        d_ring_to_pin_xy = torch.linalg.norm(ring_center_w[:, :2] - self._pin1_tip_w[:, :2], dim=-1)

        ot_height_above_table = ot_pos_env[:, 2] - self.cfg.table_height
        is_lifted = ot_height_above_table > self.cfg.lift_height_threshold
        is_closed = finger_pos_mean < self.cfg.gripper_closed_threshold
        is_open = finger_pos_mean > self.cfg.gripper_open_threshold
        is_xy_aligned = d_ring_to_pin_xy < self.cfg.xy_align_threshold

        # 端子套到底：圓環孔洞 XY 誤差小於門檻且 Z 落於端子台底座頂面附近
        is_seated = (
            is_xy_aligned
            & (ring_center_env[:, 2] >= (self.cfg.pin1_base_z - 0.002))
            & (ring_center_env[:, 2] <= (self.cfg.pin1_base_z + self.cfg.seated_z_tolerance))
        )
        # 釋放後退爪：TCP 垂直升至針尖上方安全高度
        is_retracted = tcp_z_env >= self.cfg.retract_z_threshold
        is_success = is_seated & is_open & is_retracted
        active_carry = is_lifted | is_seated

        # 端子掉出桌面邊界或低於桌面 5 cm
        is_dropped = (
            (ot_pos_env[:, 2] < self.cfg.table_height - 0.05)
            | (ot_pos_env[:, 0] < self.cfg.table_x_bounds[0])
            | (ot_pos_env[:, 0] > self.cfg.table_x_bounds[1])
            | (ot_pos_env[:, 1] < self.cfg.table_y_bounds[0])
            | (ot_pos_env[:, 1] > self.cfg.table_y_bounds[1])
        )

        self._is_success = is_success
        self._is_dropped = is_dropped

        # 1. 接近（Reach）：套到底後鎖定滿分，避免退爪上升遠離端子時被倒扣
        rew_reach = self.cfg.rew_reach_scale * torch.where(
            is_seated, torch.ones_like(d_tcp_to_ot), 1.0 - torch.tanh(10.0 * d_tcp_to_ot)
        )

        # 2. 張開靠近：僅在距離 > 30 mm 時給微幅張開引導 (0.1)
        not_lifted = ~is_lifted
        rew_approach_open = (
            self.cfg.rew_approach_open_scale
            * (not_lifted & (d_tcp_to_ot > self.cfg.approach_open_dist)).float()
            * open_ratio
        )

        # 3. 連續夾合獎勵：套到底 (is_seated) 後歸零，避免夾爪為了刷分而不肯張開釋放
        close_ratio = 1.0 - open_ratio
        in_grasp_box = (d_tcp_to_ot_xy < self.cfg.grasp_xy_threshold) & (d_tcp_to_ot_z < self.cfg.grasp_z_threshold)
        rew_grasp_close = self.cfg.rew_grasp_close_scale * (in_grasp_box & (~is_seated)).float() * close_ratio

        # 4. 目標搬運高度區間抬升獎勵：僅在「合理高度以內」對準 Pin_1 下降時免扣抬升分，過高一律衰減
        h = ot_height_above_table
        ramp_up = torch.clamp(
            (h - self.cfg.lift_start_threshold) / (self.cfg.lift_carry_min_h - self.cfg.lift_start_threshold),
            0.0,
            1.0,
        )
        taper_mid = 1.0 - 0.2 * torch.clamp(
            (h - self.cfg.lift_carry_max_h) / (self.cfg.lift_overhigh_h - self.cfg.lift_carry_max_h),
            0.0,
            1.0,
        )
        decay_high = torch.clamp(0.8 - (h - self.cfg.lift_overhigh_h) / 0.13, 0.0, 0.8)
        height_score = torch.where(
            h <= self.cfg.lift_carry_min_h,
            ramp_up,
            torch.where(h <= self.cfg.lift_overhigh_h, taper_mid, decay_high),
        )
        near_pin_xy = d_ring_to_pin_xy < 0.015
        descending_at_pin = near_pin_xy & (h <= self.cfg.lift_overhigh_h)
        effective_height_score = torch.where(
            descending_at_pin & active_carry, torch.ones_like(height_score), height_score
        )
        in_good_carry_band = (h > self.cfg.lift_sustain_threshold) & (h <= self.cfg.lift_overhigh_h)
        sustain_cond = ((in_good_carry_band | descending_at_pin) & is_lifted & is_closed) | is_seated
        rew_lift = (
            self.cfg.rew_lift_height_scale * effective_height_score
            + self.cfg.rew_lift_sustain_scale * sustain_cond.float()
        )

        # 5. 端子水平 + 夾爪垂直姿態獎勵（避免夾爪橫插卡進端子台隔板）
        gb_quat = self._robot.data.body_quat_w.torch[:, self._gb_body_idx, :]  # (x, y, z, w)
        gb_z_dot_world_z = 1.0 - 2.0 * (gb_quat[:, 0] * gb_quat[:, 0] + gb_quat[:, 1] * gb_quat[:, 1])
        gripper_upright = torch.clamp(gb_z_dot_world_z, 0.0, 1.0)
        ot_level_score = torch.clamp(ot_z_dot_world_z, 0.0, 1.0)

        # 兩者同時趨近 1.0（垂直向下且端子水平）才給滿分
        level_score = 0.5 * ot_level_score + 0.5 * gripper_upright
        level_gate = torch.pow(ot_level_score * gripper_upright, 2.0)
        rew_ot_level = self.cfg.rew_ot_level_scale * active_carry.float() * level_score

        # 6. 雙尺度對準 + 高度天花板門控：超過搬運上限 8 cm (Z > 0.83 m) 快速衰減，封死高空懸停刷分
        align_shaping = 0.3 * (1.0 - torch.tanh(5.0 * d_ring_to_pin_xy)) + 0.7 * (
            1.0 - torch.tanh(25.0 * d_ring_to_pin_xy)
        )
        excess_h = torch.clamp(h - self.cfg.lift_carry_max_h, min=0.0)
        z_ceiling_gate = torch.exp(-15.0 * excess_h)
        rew_align = self.cfg.rew_align_scale * active_carry.float() * align_shaping * z_ceiling_gate

        # 7. 雙尺度下降套入 + 釋放 + 垂直退爪上升引導
        xy_gate = torch.exp(-torch.square(d_ring_to_pin_xy / 0.025))
        insert_z_err = torch.abs(ring_center_env[:, 2] - (self.cfg.pin1_base_z + 0.002))
        z_descent = 0.35 * (1.0 - torch.tanh(4.0 * insert_z_err)) + 0.65 * (
            1.0 - torch.tanh(25.0 * insert_z_err)
        )
        retract_progress = torch.clamp(
            (tcp_z_env - self.cfg.pin1_base_z) / (self.cfg.retract_z_threshold - self.cfg.pin1_base_z),
            0.0,
            1.0,
        )
        rew_release = 8.0 * is_seated.float() * open_ratio
        rew_retract = 15.0 * is_seated.float() * open_ratio * retract_progress
        rew_insert = (
            self.cfg.rew_insert_scale
            * active_carry.float()
            * xy_gate
            * level_gate
            * z_descent
            + rew_release
            + rew_retract
        )

        # 8. 防拖延成功獎勵：bonus + 剩餘步數 * time_bonus
        remaining_steps = torch.clamp((self.max_episode_length - 1) - self.episode_length_buf, min=0).float()
        rew_success = is_success.float() * (
            self.cfg.rew_success_bonus + self.cfg.rew_success_time_bonus * remaining_steps
        )

        # 9. 懲罰項：動作變化過大 (Action Rate) & 端子掉出桌面
        action_rate_sq = torch.sum(torch.square(self._actions - self._previous_actions), dim=-1)
        rew_action_rate = self.cfg.rew_action_rate_scale * action_rate_sq
        rew_dropped = self.cfg.rew_dropped_penalty * is_dropped.float()

        rewards_dict = {
            "reach": rew_reach,
            "approach_open": rew_approach_open,
            "grasp_close": rew_grasp_close,
            "lift": rew_lift,
            "ot_level": rew_ot_level,
            "align": rew_align,
            "insert": rew_insert,
            "success": rew_success,
            "action_rate": rew_action_rate,
            "dropped": rew_dropped,
        }
        total_reward = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for key, val in rewards_dict.items():
            self._episode_sums[key] += val
            total_reward += val

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # 回合超時、端子掉出桌面、或成功套入釋放並退爪上升時觸發重置
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = self._is_success | self._is_dropped
        return terminated, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)

        self._robot.reset(env_ids)
        self._o_terminal.reset(env_ids)
        super()._reset_idx(env_ids)

        num_reset = len(env_ids)

        # 先紀錄本批重置環境的終止原因，再清空旗標
        num_success = float(torch.count_nonzero(self._is_success[env_ids]).item())
        num_dropped = float(torch.count_nonzero(self._is_dropped[env_ids]).item())
        num_timeout = float(torch.count_nonzero(self.reset_time_outs[env_ids]).item())

        # 1. 重置動作與目標緩衝區（第 5 維夾爪指令重置為 +1.0 = 全開，避免首步就關閉夾爪）
        index_fill_(self._actions, env_ids, 0.0)
        index_fill_(self._previous_actions, env_ids, 0.0)
        self._actions[env_ids, 4] = 1.0
        self._previous_actions[env_ids, 4] = 1.0
        self._is_success[env_ids] = False
        self._is_dropped[env_ids] = False

        # 2. 重置機械手臂回準備姿態，並強制將左右手指初始化為全開 0.014 m (內距 30 mm)
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_pos[:, self._lf_joint_idx] = self.cfg.finger_max_pos
        joint_pos[:, self._rf_joint_idx] = self.cfg.finger_max_pos
        joint_vel = self._robot.data.default_joint_vel.torch[env_ids].clone()
        self._joint_pos_targets[env_ids] = joint_pos
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        # 3. 重置 OTerminal：加入 ±0.01 m 安全 XY 隨機擾動，嚴格使用 (x, y, z, w) 單位四元數
        ot_pose = torch.zeros((num_reset, 7), dtype=torch.float32, device=self.device)
        ot_pose[:, :3] = self.scene.env_origins[env_ids] + self._o_terminal_base_pos.unsqueeze(0)
        xy_noise = (torch.rand((num_reset, 2), device=self.device) * 2.0 - 1.0) * self.cfg.o_terminal_xy_noise
        ot_pose[:, :2] += xy_noise
        ot_pose[:, 3:7] = self._identity_quat_xyzw.unsqueeze(0)  # (0, 0, 0, 1) -> (x, y, z, w)

        ot_vel = torch.zeros((num_reset, 6), dtype=torch.float32, device=self.device)
        self._o_terminal.write_root_pose_to_sim_index(root_pose=ot_pose, env_ids=env_ids)
        self._o_terminal.write_root_velocity_to_sim_index(root_velocity=ot_vel, env_ids=env_ids)

        # 4. 回合統計記錄
        log_extras: dict[str, float] = {}
        for key, buf in self._episode_sums.items():
            log_extras[f"Episode_Reward/{key}"] = torch.mean(buf[env_ids]).item()
            index_fill_(buf, env_ids, 0.0)
        log_extras["Episode_Termination/success"] = num_success
        log_extras["Episode_Termination/dropped"] = num_dropped
        log_extras["Episode_Termination/time_out"] = num_timeout

        self.extras["log"] = log_extras