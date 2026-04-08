import random
from typing import Any, Optional

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State
from models import SurvivalAction, SurvivalObservation


# ── Constants ──
COST_PER_STEP = 5.0
STANDARD_REVENUE = 8.0
PREMIUM_WIN = 20.0
PREMIUM_LOSS = -15.0
START_MONEY = 100.0
MAX_STEPS = 30


class SurvivalEnvironment(Environment[SurvivalAction, SurvivalObservation, State]):
    """
    Self-Sustaining AI Agent Environment.

    An AI agent must fund its own operation by accepting tasks under
    uncertainty. Every step costs tokens (₹5). The agent observes what
    task is available and decides: skip or accept.

    Regime Lite: task distribution shifts over the episode.
      - Early (steps 0-9):   mostly standard (safe income)
      - Mid   (steps 10-19): mostly premium  (high risk/reward)
      - Late  (steps 20-29): mostly none     (demand dries up)
    """
    
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        super().__init__()
        self.money = START_MONEY
        self.step_count = 0
        self._done = False
        self._task = self._generate_task()

    # ── Task Generation (Regime Lite) ──
    def _generate_task(self):
        """Generate task based on current regime (step-based)."""
        r = random.random()

        if self.step_count < 10:
            # Early: mostly standard
            if r < 0.55:
                return {"type": "standard", "revenue": STANDARD_REVENUE}
            elif r < 0.80:
                return {"type": "premium", "revenue": PREMIUM_WIN}
            else:
                return {"type": "none", "revenue": 0.0}

        elif self.step_count < 20:
            # Mid: mostly premium
            if r < 0.25:
                return {"type": "standard", "revenue": STANDARD_REVENUE}
            elif r < 0.70:
                return {"type": "premium", "revenue": PREMIUM_WIN}
            else:
                return {"type": "none", "revenue": 0.0}

        else:
            # Late: demand dries up
            if r < 0.20:
                return {"type": "standard", "revenue": STANDARD_REVENUE}
            elif r < 0.35:
                return {"type": "premium", "revenue": PREMIUM_WIN}
            else:
                return {"type": "none", "revenue": 0.0}

    def _money_level(self) -> str:
        if self.money < 30:
            return "low"
        elif self.money < 70:
            return "mid"
        else:
            return "high"

    def _get_obs(self, message: str, reward: float = 0.0) -> SurvivalObservation:
        return SurvivalObservation(
            money=round(self.money, 2),
            money_level=self._money_level(),
            task_type=self._task["type"],
            potential_revenue=self._task["revenue"],
            token_cost=COST_PER_STEP,
            step=self.step_count,
            message=message,
            reward=round(reward, 2),
            done=self._done,
        )

    # ── Gym API ──
    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> SurvivalObservation:
        if seed is not None:
            random.seed(seed)
        self.money = START_MONEY
        self.step_count = 0
        self._done = False
        self._task = self._generate_task()
        return self._get_obs("New episode. Fund your operation.")

    def step(
        self,
        action: SurvivalAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> SurvivalObservation:
        if self._done:
            return self._get_obs("Episode already ended.")

        reward = 0.0
        msg = ""

        if action.choice == "accept":
            if self._task["type"] == "standard":
                self.money += STANDARD_REVENUE
                reward += STANDARD_REVENUE
                msg = f"Accepted standard task: +₹{STANDARD_REVENUE}"
            elif self._task["type"] == "premium":
                outcome = random.choice([PREMIUM_WIN, PREMIUM_LOSS])
                self.money += outcome
                reward += outcome
                if outcome > 0:
                    msg = f"Premium task succeeded: +₹{PREMIUM_WIN}"
                else:
                    msg = f"Premium task failed: ₹{PREMIUM_LOSS}"
            else:
                msg = "No task available. Nothing to accept."
        else:
            msg = "Skipped task."

        # Deduct operating cost
        self.money -= COST_PER_STEP
        reward -= COST_PER_STEP

        self.step_count += 1

        # Check termination
        if self.money <= 0:
            self._done = True
            msg += " | Out of funds. Agent shut down."
        elif self.step_count >= MAX_STEPS:
            self._done = True
            msg += " | Max steps reached. Agent survived!"

        self._task = self._generate_task()
        return self._get_obs(msg, reward)

    @property
    def state(self) -> State:
        return State(
            episode_id="survival-episode",
            step_count=self.step_count,
        )
