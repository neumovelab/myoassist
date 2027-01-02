from rl_train.envs.myoassist_leg_imitation import MyoAssistLegImitation
from rl_train.train.train_configs.config_imiatation_exo import ExoImitationTrainSessionConfig


class MyoAssistLegImitationExo(MyoAssistLegImitation):
    SESSION_CONFIG_TYPE = ExoImitationTrainSessionConfig
    DRIVES_DEVICE = True

    # override
    def step(self, a, **kwargs):
        next_obs, reward, terminated, truncated, info = super().step(a, **kwargs)

        return (next_obs, reward, terminated, truncated, info)
