"""RSL-RL PPO 訓練設定檔 (Isaac Lab 3.1 RslRlOnPolicyRunnerCfg)。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class DobotTerminalPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Dobot 平行夾爪插接 O 型端子任務的 PPO 預設超參數。"""

    seed: int = 42
    num_steps_per_env: int = 24
    max_iterations: int = 500
    save_interval: int = 100
    experiment_name: str = "dobot_terminal_gripper_direct"
    obs_groups: dict[str, list[str]] = {
        "actor": ["policy"],
        "critic": ["policy"],
    }
    clip_actions: float = 1.0
    check_for_nan: bool = True

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
