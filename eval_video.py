r"""Headless 雙鏡頭推論錄影腳本 (eval_video.py)。

功能：
  1. 全程 --headless --enable_cameras 執行（絕不啟動 3D GUI）。
  2. 載入訓練完成的 RSL-RL PPO checkpoint (.pt)，於 num_envs=1 執行推論（預設 2 個完整回合）。
  3. 沿用 render_check.py 驗證正確的雙固定鏡頭（全景 + 夾爪特寫），
     輸出 MP4 影片：
       - eval_overview.mp4
       - eval_gripper.mp4

執行方式 (於 C:\Users\student\IsaacLab 下執行)：
  uv run --no-sync isaaclab -p C:\Users\student\.gemini\antigravity\scratch\terminal_block_6pin\eval_video.py --headless --enable_cameras
  (或指定權重檔：--checkpoint <path_to_model.pt> --num_episodes 3)
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Headless dual-camera evaluation video recorder for Dobot RL policy.")
parser.add_argument("--task", type=str, default="Dobot-Terminal-Gripper-Direct-v0", help="Gym task ID.")
parser.add_argument("--checkpoint", type=str, default="", help="Path to RSL-RL checkpoint (.pt). Empty = auto-find latest.")
parser.add_argument("--num_episodes", type=int, default=2, help="Number of full episodes to record (default: 2).")
parser.add_argument("--fps", type=int, default=30, help="Output MP4 frame rate (matches 30 Hz policy control).")
parser.add_argument("--out_suffix", type=str, default="", help="Filename suffix for output videos (e.g. _v2).")
parser.add_argument("--headless", action="store_true", default=True, help="強制無頭模式執行.")
parser.add_argument("--enable_cameras", action="store_true", default=True, help="啟用離屏相機渲染.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# 嚴格強制無頭模式 + 啟用相機渲染（絕不啟動 3D GUI）
args_cli.headless = True
args_cli.enable_cameras = True
args_cli.visualizer = None

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""以下匯入需在 AppLauncher 啟動後執行。"""

import gymnasium as gym
import numpy as np
import torch
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from PIL import Image
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils import configclass, to_dict
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import dobot_terminal_rl  # noqa: F401
from dobot_terminal_rl.agents.rsl_rl_ppo_cfg import DobotTerminalPPORunnerCfg
from dobot_terminal_rl.dobot_terminal_env_cfg import DobotTerminalEnvCfg, DobotTerminalSceneCfg

# 沿用 render_check.py 驗證正確的雙鏡頭視角
OVERVIEW_EYE = (-0.68, 0.48, 1.32)
OVERVIEW_TARGET = (-0.14, 0.00, 0.88)

GRIPPER_EYE = (-0.50, 0.20, 0.98)
GRIPPER_TARGET = (-0.235, 0.00, 0.855)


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


@configclass
class DobotEvalSceneCfg(DobotTerminalSceneCfg):
    """在訓練場景上附加全景與夾爪特寫兩組固定攝影機（與 render_check.py 相同視角）。"""

    distant_light = AssetBaseCfg(
        prim_path="/World/DistantLight",
        spawn=sim_utils.DistantLightCfg(intensity=1200.0, color=(1.0, 0.98, 0.95)),
    )

    camera_overview = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraOverview",
        update_period=0,
        height=480,
        width=640,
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

    camera_gripper = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraGripper",
        update_period=0,
        height=480,
        width=640,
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


@configclass
class DobotEvalEnvCfg(DobotTerminalEnvCfg):
    """單環境推論錄影用環境配置。"""

    scene: DobotEvalSceneCfg = DobotEvalSceneCfg(
        num_envs=1,
        env_spacing=1.5,
        replicate_physics=True,
    )


def find_latest_checkpoint(experiment_name: str) -> str:
    log_root = os.path.join(SCRIPT_DIR, "logs", "rsl_rl", experiment_name)
    run_dirs = sorted(
        [d for d in glob.glob(os.path.join(log_root, "*")) if os.path.isdir(d)],
        key=os.path.getmtime,
    )
    if not run_dirs:
        raise FileNotFoundError(f"No training run directories found under: {log_root}")
    for run_dir in reversed(run_dirs):
        pts = [
            p for p in glob.glob(os.path.join(run_dir, "model_*.pt"))
        ]
        if pts:
            pts.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("_")[1]))
            return pts[-1]
    raise FileNotFoundError(f"No model_*.pt checkpoint found under: {log_root}")


def write_mp4(frames: list[np.ndarray], out_path: str, fps: int):
    """將 RGB uint8 影格列表寫成 MP4（依序嘗試 imageio / cv2 / moviepy）。"""
    if not frames:
        raise RuntimeError(f"No frames captured for {out_path}")

    # 1. imageio (libx264)
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=None) as writer:
            for f in frames:
                writer.append_data(f)
        print(f"[VIDEO] Saved {out_path} via imageio ({len(frames)} frames @ {fps} fps)")
        return
    except Exception as e_iio:
        print(f"[VIDEO] imageio unavailable ({e_iio}), trying cv2...")

    # 2. OpenCV VideoWriter
    try:
        import cv2

        h, w, _ = frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, float(fps), (w, h))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"[VIDEO] Saved {out_path} via cv2 ({len(frames)} frames @ {fps} fps)")
        return
    except Exception as e_cv2:
        print(f"[VIDEO] cv2 unavailable ({e_cv2}), trying moviepy...")

    # 3. moviepy
    from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

    clip = ImageSequenceClip(frames, fps=fps)
    clip.write_videofile(out_path, codec="libx264", audio=False, logger=None)
    clip.close()
    print(f"[VIDEO] Saved {out_path} via moviepy ({len(frames)} frames @ {fps} fps)")


def extract_rgb_uint8(camera) -> np.ndarray:
    rgb = camera.data.output["rgb"].torch[0]
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    arr = rgb.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def main():
    agent_cfg = DobotTerminalPPORunnerCfg()
    agent_cfg.device = args_cli.device

    ckpt_path = args_cli.checkpoint.strip() or find_latest_checkpoint(agent_cfg.experiment_name)
    print(f"[EVAL] Loading checkpoint: {ckpt_path}")

    env_cfg = DobotEvalEnvCfg()
    env_cfg.sim.device = args_cli.device
    env_cfg.scene.num_envs = 1

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=env.device)

    unwrapped = env.unwrapped
    cam_overview = unwrapped.scene["camera_overview"]
    cam_gripper = unwrapped.scene["camera_gripper"]

    frames_overview: list[np.ndarray] = []
    frames_gripper: list[np.ndarray] = []

    obs = env.get_observations()
    # 先預熱渲染幾幀避免首幀過曝/未收斂
    for _ in range(3):
        unwrapped.sim.render()
    cam_overview.update(dt=unwrapped.step_dt)
    cam_gripper.update(dt=unwrapped.step_dt)

    episodes_done = 0
    success_count = 0
    ep_steps = 0
    ep_rew = 0.0
    ep_min_dist = float("inf")
    ep_max_ot_z = -float("inf")
    ep_min_gap_mm = float("inf")
    ep_min_pin_xy_mm = float("inf")
    last_pin_xy_mm = float("inf")
    last_success = False

    with torch.inference_mode():
        while episodes_done < args_cli.num_episodes:
            actions = policy(obs)
            # 在 step 重置前先保存本步末狀態供紀錄最終 XY 誤差與成功狀態
            ring_w_pre, _ = unwrapped._compute_ot_ring_and_level()
            pin_xy_pre_mm = float(torch.linalg.norm(ring_w_pre[0, :2] - unwrapped._pin1_tip_w[0, :2]).item()) * 1000.0

            obs, rew, dones, extras = env.step(actions)

            cam_overview.update(dt=unwrapped.step_dt)
            cam_gripper.update(dt=unwrapped.step_dt)
            frames_overview.append(extract_rgb_uint8(cam_overview))
            frames_gripper.append(extract_rgb_uint8(cam_gripper))

            ep_steps += 1
            ep_rew += float(rew[0].item())

            grip_c = unwrapped._compute_gripper_tcp_w()[0]
            ot_p = unwrapped._o_terminal.data.root_pos_w.torch[0]
            dist = float(torch.linalg.norm(ot_p - grip_c).item())
            ot_z = float((ot_p[2] - unwrapped.scene.env_origins[0, 2]).item())
            lf_p = unwrapped._robot.data.body_pos_w.torch[0, unwrapped._lf_body_idx]
            rf_p = unwrapped._robot.data.body_pos_w.torch[0, unwrapped._rf_body_idx]
            gap_mm = (float(torch.linalg.norm(lf_p - rf_p).item()) - 0.006) * 1000.0

            if not bool(dones[0].item()):
                ring_w, _ = unwrapped._compute_ot_ring_and_level()
                pin_xy_mm = float(torch.linalg.norm(ring_w[0, :2] - unwrapped._pin1_tip_w[0, :2]).item()) * 1000.0
                last_pin_xy_mm = pin_xy_mm
                if pin_xy_mm < ep_min_pin_xy_mm:
                    ep_min_pin_xy_mm = pin_xy_mm
            else:
                last_pin_xy_mm = pin_xy_pre_mm
                if pin_xy_pre_mm < ep_min_pin_xy_mm:
                    ep_min_pin_xy_mm = pin_xy_pre_mm

            if dist < ep_min_dist:
                ep_min_dist = dist
            if ot_z > ep_max_ot_z:
                ep_max_ot_z = ot_z
            if gap_mm < ep_min_gap_mm:
                ep_min_gap_mm = gap_mm

            if bool(dones[0].item()):
                episodes_done += 1
                ep_log = extras.get("log", {}) if isinstance(extras, dict) else {}
                ep_succeeded = float(ep_log.get("Episode_Termination/success", 0.0)) > 0.0
                if ep_succeeded:
                    success_count += 1
                print(
                    f"[EVAL EP {episodes_done}/{args_cli.num_episodes}] "
                    f"steps={ep_steps:3d} | total_rew={ep_rew:+8.2f} | "
                    f"min_tcp_to_OT={ep_min_dist*100:.2f} cm | max_OT_z={ep_max_ot_z:.4f} m | "
                    f"min_gap={ep_min_gap_mm:.2f} mm | min_pin_xy={ep_min_pin_xy_mm:.2f} mm | "
                    f"final_pin_xy={last_pin_xy_mm:.2f} mm | success={ep_succeeded}"
                )
                ep_steps = 0
                ep_rew = 0.0
                ep_min_dist = float("inf")
                ep_max_ot_z = -float("inf")
                ep_min_gap_mm = float("inf")
                ep_min_pin_xy_mm = float("inf")
                last_pin_xy_mm = float("inf")

    print(f"[EVAL SUMMARY] Success rate: {success_count}/{args_cli.num_episodes} ({100.0 * success_count / max(args_cli.num_episodes, 1):.1f}%)")

    suffix = args_cli.out_suffix
    overview_mp4 = os.path.join(SCRIPT_DIR, f"eval_overview{suffix}.mp4")
    gripper_mp4 = os.path.join(SCRIPT_DIR, f"eval_gripper{suffix}.mp4")
    write_mp4(frames_overview, overview_mp4, fps=args_cli.fps)
    write_mp4(frames_gripper, gripper_mp4, fps=args_cli.fps)

    # 另存一張第 1 回合中段 (約 1/4 總影格處) 的代表影格方便快速預覽
    snap_idx = len(frames_overview) // 4
    Image.fromarray(frames_overview[snap_idx]).save(os.path.join(SCRIPT_DIR, f"eval_mid_overview{suffix}.png"))
    Image.fromarray(frames_gripper[snap_idx]).save(os.path.join(SCRIPT_DIR, f"eval_mid_gripper{suffix}.png"))
    print(f"[EVAL] Saved mid-rollout snapshots (frame {snap_idx}/{len(frames_overview)})")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
