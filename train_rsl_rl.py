r"""RSL-RL PPO 訓練啟動腳本 (全程 Headless，支援 Dobot-Terminal-Gripper-Direct-v0)。

執行方式 (於 C:\Users\student\IsaacLab 下執行)：
  uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\train_rsl_rl.py --task Dobot-Terminal-Gripper-Direct-v0 --headless --num_envs 16 --max_iterations 10
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from datetime import datetime

# 確保專案根目錄在 sys.path 中，便於匯入 dobot_terminal_rl 並註冊任務
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Dobot Magician Parallel Gripper RL with RSL-RL PPO (Headless).")
parser.add_argument("--task", type=str, default="Dobot-Terminal-Gripper-Direct-v0", help="Gym task ID.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel environments.")
parser.add_argument("--max_iterations", type=int, default=10, help="Number of PPO learning iterations.")
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
parser.add_argument("--run_name", type=str, default="", help="Optional run name suffix.")
parser.add_argument("--resume", action="store_true", default=False, help="Resume / fine-tune from --checkpoint.")
parser.add_argument("--checkpoint", type=str, default="", help="Path to checkpoint (.pt) to resume/fine-tune from.")
parser.add_argument("--headless", action="store_true", default=False, help="無頭模式執行（未加此參數則預設開啟 3D GUI 視窗）.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# 若未指定 --headless，於 Isaac Lab 3.1 自動開啟 kit 3D 視窗供即時監看
if args_cli.headless:
    args_cli.visualizer = None
elif not getattr(args_cli, "visualizer", None):
    args_cli.visualizer = ["kit"]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""以下匯入需在 AppLauncher 啟動後執行。"""

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils import to_dict
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# 註冊自訂任務 Dobot-Terminal-Gripper-Direct-v0
import dobot_terminal_rl  # noqa: F401


def _load_entry_point(spec_str: str):
    module_name, attr_name = spec_str.split(":")
    mod = importlib.import_module(module_name)
    return getattr(mod, attr_name)


def main():
    spec = gym.spec(args_cli.task)
    env_cfg_cls = _load_entry_point(spec.kwargs["env_cfg_entry_point"])
    agent_cfg_cls = _load_entry_point(spec.kwargs["rsl_rl_cfg_entry_point"])

    env_cfg = env_cfg_cls()
    agent_cfg = agent_cfg_cls()

    # 套用 CLI 覆寫參數
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device
    agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.run_name:
        agent_cfg.run_name = args_cli.run_name

    # 設定日誌與 Checkpoint 輸出資料夾
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir_name = f"{timestamp}_{agent_cfg.run_name}" if agent_cfg.run_name else timestamp
    log_dir = os.path.join(SCRIPT_DIR, "logs", "rsl_rl", agent_cfg.experiment_name, run_dir_name)
    os.makedirs(log_dir, exist_ok=True)

    # 建立 DirectRLEnv 並包裝成 RSL-RL VecEnv
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    # ===== 多環境隔離、初始狀態與 Pin_1 實際世界座標比對 =====
    unwrapped = env.unwrapped
    init_obs = env.get_observations()["policy"]
    origins = unwrapped.scene.env_origins
    bl_pos = unwrapped._robot.data.body_pos_w.torch[:, 0, :]
    ot_pos = unwrapped._o_terminal.data.root_pos_w.torch
    ot_quat = unwrapped._o_terminal.data.root_quat_w.torch
    base_offset_err = torch.max(torch.abs((bl_pos - origins) - torch.tensor([0.0, 0.0, 0.752], device=bl_pos.device))).item()
    obs_finite = bool(torch.isfinite(init_obs).all().item())

    # 比對 USD 場景中 env_0 的 Pin_1 實際世界座標與 env._pin1_tip_w[0]
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    pin1_prim = stage.GetPrimAtPath("/World/envs/env_0/TerminalBlock/TerminalBlock_Root/Pin_1")
    pin1_usd_tip_str = "N/A"
    pin1_diff_mm = float("nan")
    if pin1_prim and pin1_prim.IsValid():
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bb = bc.ComputeWorldBound(pin1_prim).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        usd_tip = [0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), mx[2]]
        cfg_tip = unwrapped._pin1_tip_w[0].cpu().tolist()
        pin1_diff_mm = (
            ((usd_tip[0] - cfg_tip[0]) ** 2 + (usd_tip[1] - cfg_tip[1]) ** 2 + (usd_tip[2] - cfg_tip[2]) ** 2) ** 0.5
        ) * 1000.0
        pin1_usd_tip_str = f"{[round(v, 5) for v in usd_tip]} (base_z={mn[2]:.5f})"

    # 若開啟 3D GUI 視窗，自動將鏡頭對準 env_0 的手臂、端子台與 O 型端子
    if not args_cli.headless:
        o0 = origins[0].cpu().tolist()
        unwrapped.sim.set_camera_view(
            eye=[o0[0] - 0.68, o0[1] + 0.48, o0[2] + 1.32],
            target=[o0[0] - 0.14, o0[1] + 0.00, o0[2] + 0.88],
        )

    print("\n" + "=" * 72)
    print(f"[SMOKE CHECK] Task: {args_cli.task} | num_envs={unwrapped.num_envs} | device={unwrapped.device} | headless={args_cli.headless}")
    print(f"[SMOKE CHECK] Obs shape: {tuple(init_obs.shape)} | Action dim: {env.num_actions} | Finite obs: {obs_finite}")
    print(f"[SMOKE CHECK] Multi-env base_link max offset error vs env_origins: {base_offset_err:.6f} m")
    print(f"[PIN_1 CHECK] USD actual world tip : {pin1_usd_tip_str}")
    print(f"[PIN_1 CHECK] Env cfg _pin1_tip_w[0]: {[round(v, 5) for v in unwrapped._pin1_tip_w[0].cpu().tolist()]} (base_z={unwrapped.cfg.pin1_base_z:.5f}) | diff={pin1_diff_mm:.3f} mm")
    print(f"[SMOKE CHECK] Env 0  origin={origins[0].cpu().tolist()} | OT_pos={[round(v, 4) for v in ot_pos[0].cpu().tolist()]} | OT_quat_xyzw={[round(v, 3) for v in ot_quat[0].cpu().tolist()]}")
    if unwrapped.num_envs > 1:
        print(f"[SMOKE CHECK] Env -1 origin={origins[-1].cpu().tolist()} | OT_pos={[round(v, 4) for v in ot_pos[-1].cpu().tolist()]} | OT_quat_xyzw={[round(v, 3) for v in ot_quat[-1].cpu().tolist()]}")
    print("=" * 72 + "\n")

    # 低開銷監控（每 24 步檢查一次 NaN/Inf 與物理上限，避免每步 GPU-CPU 同步拖慢多環境 FPS）
    nan_inf_events = 0
    max_joint_vel_seen = 0.0
    max_ot_rel_dist_seen = 0.0
    step_counter = 0
    iter_step_rew_sum = 0.0
    iter_mean_step_rewards: list[float] = []
    steps_per_iter = agent_cfg.num_steps_per_env
    orig_step = env.step

    def monitored_step(actions: torch.Tensor):
        nonlocal nan_inf_events, max_joint_vel_seen, max_ot_rel_dist_seen, step_counter, iter_step_rew_sum
        obs_td, rew, dones, extras = orig_step(actions)
        step_counter += 1
        iter_step_rew_sum += float(rew.mean().item())
        if step_counter % steps_per_iter == 0:
            iter_mean_step_rewards.append(iter_step_rew_sum / steps_per_iter)
            iter_step_rew_sum = 0.0
            pol_obs = obs_td["policy"]
            if not torch.isfinite(pol_obs).all() or not torch.isfinite(rew).all():
                nan_inf_events += 1
            jvel_max = torch.max(torch.abs(unwrapped._robot.data.joint_vel.torch)).item()
            ot_rel = unwrapped._o_terminal.data.root_pos_w.torch - unwrapped.scene.env_origins
            ot_dist_max = torch.max(torch.linalg.norm(ot_rel, dim=-1)).item()
            if jvel_max > max_joint_vel_seen:
                max_joint_vel_seen = jvel_max
            if ot_dist_max > max_ot_rel_dist_seen:
                max_ot_rel_dist_seen = ot_dist_max
        return obs_td, rew, dones, extras

    env.step = monitored_step

    # 建立 RSL-RL OnPolicyRunner（若指定 --resume / --checkpoint 則載入模型權重接續微調）
    runner_cfg_dict = to_dict(agent_cfg)
    runner = OnPolicyRunner(env, runner_cfg_dict, log_dir=log_dir, device=agent_cfg.device)

    if args_cli.checkpoint:
        load_cfg = {**runner.alg.get_default_load_cfg(), "optimizer": False}
        print(f"[RESUME] Fine-tuning from checkpoint (fresh optimizer): {args_cli.checkpoint}")
        runner.load(args_cli.checkpoint, load_cfg=load_cfg)
        runner.current_learning_iteration = 0

    t0 = time.perf_counter()
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    elapsed_s = time.perf_counter() - t0

    total_env_steps = args_cli.num_envs * steps_per_iter * args_cli.max_iterations
    avg_fps = total_env_steps / max(elapsed_s, 1e-6)

    # 找出最新儲存的 checkpoint (.pt)
    pt_files = [
        os.path.join(log_dir, f)
        for f in os.listdir(log_dir)
        if f.startswith("model_") and f.endswith(".pt")
    ]
    pt_files.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[1]))
    latest_ckpt = pt_files[-1] if pt_files else "None"

    iter1_mean_step_rew = iter_mean_step_rewards[0] if iter_mean_step_rewards else float("nan")
    iter_last_mean_step_rew = iter_mean_step_rewards[-1] if iter_mean_step_rewards else float("nan")

    print("\n" + "=" * 72)
    print("[TRAINING SUMMARY]")
    print(f"  Iterations completed      : {args_cli.max_iterations}")
    print(f"  Total env steps           : {total_env_steps} ({args_cli.num_envs} envs x {steps_per_iter} steps x {args_cli.max_iterations} iters)")
    print(f"  Total wall time           : {elapsed_s:.2f} s")
    print(f"  Overall throughput (FPS)  : {avg_fps:.1f} steps/s")
    print(f"  Iter 1 mean step reward   : {iter1_mean_step_rew:+.4f}")
    print(f"  Iter {args_cli.max_iterations} mean step reward  : {iter_last_mean_step_rew:+.4f}")
    print(f"  NaN / Inf events          : {nan_inf_events}")
    print(f"  Max joint vel observed    : {max_joint_vel_seen:.3f} rad/s (or m/s)")
    print(f"  Max OTerminal rel dist    : {max_ot_rel_dist_seen:.3f} m")
    print(f"  Log directory             : {log_dir}")
    print(f"  Latest checkpoint         : {latest_ckpt}")
    print("=" * 72 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
