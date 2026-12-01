"""Dobot Magician 平行夾爪 O 型端子插接強化學習環境註冊。"""

import gymnasium as gym

from . import agents

gym.register(
    id="Dobot-Terminal-Gripper-Direct-v0",
    entry_point=f"{__name__}.dobot_terminal_env:DobotTerminalEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dobot_terminal_env_cfg:DobotTerminalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DobotTerminalPPORunnerCfg",
    },
)
