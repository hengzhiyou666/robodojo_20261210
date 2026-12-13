"""Single-environment XPolicyLab client using public actions and observations."""
from XPolicyLab.utils.action_chunks import validate_action_chunk

from .observation import public_observation


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        obs = public_observation(TASK_ENV.get_obs())
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)
        for index, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or index + 1 == len(actions):
                break
            # Keep official rendering and camera video cadence at every step.
            # The agent needs only the latest frame before its next decision.
            TASK_ENV.get_obs()
