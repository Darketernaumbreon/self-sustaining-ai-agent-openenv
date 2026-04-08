from typing import Literal
from openenv.core.env_server.types import Action, Observation


class SurvivalAction(Action):
    choice: Literal["skip", "accept"]


class SurvivalObservation(Observation):
    money: float
    money_level: Literal["low", "mid", "high"]
    task_type: Literal["standard", "premium", "none"]
    potential_revenue: float
    token_cost: float
    step: int
    message: str
