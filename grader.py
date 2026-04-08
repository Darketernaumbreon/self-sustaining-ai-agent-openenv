"""
Grader for Self-Sustaining AI Agent Environment.
"""
import os
from models import SurvivalAction, SurvivalObservation
from client import SurvivalEnv

URL = os.getenv("SURVIVAL_ENV_URL", "http://localhost:8000")
PASS = "[PASS]"
FAIL = "[FAIL]"


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"{status} {name}" + (f" — {detail}" if detail else ""))
    return condition


def run_grader():
    results = []

    with SurvivalEnv(base_url=URL).sync() as env:

        # 1. Reset returns valid observation
        res = env.reset()
        obs = res.observation
        results.append(check("reset() returns observation", isinstance(obs, SurvivalObservation)))
        results.append(check("reset() money is 100", obs.money == 100.0, f"got {obs.money}"))
        results.append(check("reset() step is 0", obs.step == 0, f"got {obs.step}"))
        results.append(check("reset() money_level is high", obs.money_level == "high", f"got {obs.money_level}"))

        # 2. Standard task gives +3 net reward (8 revenue - 5 cost)
        found_standard = False
        for _ in range(30):
            res = env.reset()
            obs = res.observation
            for _ in range(30):
                if obs.task_type == "standard":
                    res = env.step(SurvivalAction(choice="accept"))
                    results.append(check(
                        "standard task reward = +3 (8 revenue - 5 cost)",
                        res.reward == 3.0,
                        f"got {res.reward}"
                    ))
                    found_standard = True
                    break
                else:
                    res = env.step(SurvivalAction(choice="skip"))
                    obs = res.observation
                    if res.done:
                        break
            if found_standard:
                break
        if not found_standard:
            results.append(check("standard task test", False, "never saw standard task"))

        # 3. Skip always costs -5
        res = env.reset()
        res = env.step(SurvivalAction(choice="skip"))
        results.append(check(
            "skip reward = -5 (cost only)",
            res.reward == -5.0,
            f"got {res.reward}"
        ))

        # 4. Money decreases when skipping
        res = env.reset()
        prev = res.observation.money
        res = env.step(SurvivalAction(choice="skip"))
        results.append(check("money decreases", res.observation.money < prev, f"{prev} -> {res.observation.money}"))

        # 5. Episode terminates
        res = env.reset()
        for _ in range(100):
            res = env.step(SurvivalAction(choice="skip"))
            if res.done:
                break
        results.append(check(
            "episode terminates",
            res.done,
            f"step {res.observation.step}, money={res.observation.money}"
        ))

        # 6. No negative money without done
        res = env.reset()
        illegal = False
        for _ in range(100):
            res = env.step(SurvivalAction(choice="skip"))
            if res.observation.money < 0 and not res.done:
                illegal = True
                break
            if res.done:
                break
        results.append(check("no negative money without done", not illegal))

        # 7. All fields present
        res = env.reset()
        res = env.step(SurvivalAction(choice="skip"))
        o = res.observation
        results.append(check("all observation fields present", all([
            hasattr(o, "money"), hasattr(o, "money_level"),
            hasattr(o, "task_type"), hasattr(o, "potential_revenue"),
            hasattr(o, "token_cost"), hasattr(o, "step"), hasattr(o, "message")
        ])))

        # 8. Task type is valid
        results.append(check(
            "task_type is valid",
            o.task_type in ["standard", "premium", "none"],
            f"got {o.task_type}"
        ))

        # 9. Money level categories work
        res = env.reset()
        results.append(check("high money = high level", res.observation.money_level == "high"))

    passed = sum(results)
    total = len(results)
    print(f"\nGrader result: {passed}/{total} checks passed")
    return passed == total


if __name__ == "__main__":
    success = run_grader()
    exit(0 if success else 1)
