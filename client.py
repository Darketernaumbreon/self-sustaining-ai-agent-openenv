from typing import Any, Dict

from openenv.core.env_client import EnvClient
from openenv.core.env_server.types import State
from openenv.core.client_types import StepResult
from models import SurvivalAction, SurvivalObservation


class SurvivalEnv(EnvClient[SurvivalAction, SurvivalObservation, State]):
    """Typed client for the Survival RL environment."""

    def _step_payload(self, action: SurvivalAction) -> Dict[str, Any]:
        return action.model_dump()

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[SurvivalObservation]:
        obs_data = payload.get("observation", {})
        return StepResult(
            observation=SurvivalObservation(**obs_data),
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> State:
        return State(**payload)


# Quick smoke test
if __name__ == "__main__":
    import os
    url = os.getenv("SURVIVAL_ENV_URL", "http://localhost:7860")

    with SurvivalEnv(base_url=url).sync() as env:
        result = env.reset()
        obs = result.observation
        print(f"Start | money={obs.money} opp={obs.opportunity_type}")

        for _ in range(5):
            action = SurvivalAction(choice="take_safe")
            result = env.step(action)
            obs = result.observation
            print(f"Step {obs.step} | money={obs.money} reward={result.reward} | {obs.message}")
            if result.done:
                break
