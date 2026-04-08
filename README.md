---
title: Self-Sustaining AI Agent
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
---

# Self-Sustaining AI Agent

An OpenEnv reinforcement learning environment where an AI agent must **fund its own operation** by accepting tasks under uncertainty.

## Concept

The agent is deployed as an AI service with real operational costs. Every step it consumes compute tokens (₹5). It must earn revenue by strategically choosing which tasks to accept — balancing safe income against risky opportunities across changing market conditions. This environment models cost-aware AI systems, where intelligence must justify its own operational expense—mirroring real-world LLM deployment economics.

A random policy agent fails within ~5–10 steps, while the trained agent consistently survives the full 30-step horizon.

## Environment Details

| Parameter | Value |
|---|---|
| Starting balance | ₹100 |
| Cost per step | ₹5 (token cost) |
| Standard task revenue | +₹8 (reliable) |
| Premium task outcome | +₹20 or −₹15 (50/50) |
| Max steps | 30 |

### Regime Lite (Dynamic Difficulty)

Task availability shifts across the episode:

| Phase | Steps | Standard % | Premium % | None % |
|---|---|---|---|---|
| Early (high demand) | 0-9 | 55% | 25% | 20% |
| Mid (premium surge) | 10-19 | 25% | 45% | 30% |
| Late (demand dries) | 20-29 | 20% | 15% | 65% |

## Action Space

| Action | Effect |
|---|---|
| `skip` | Pay cost only, reject task |
| `accept` | Take the available task |

## Observation Space

```json
{
  "money": 95.0,
  "money_level": "high",
  "task_type": "standard",
  "potential_revenue": 8.0,
  "token_cost": 5.0,
  "step": 1,
  "message": "Accepted standard task: +₹8"
}
```

## Quick Start

```python
from client import SurvivalEnv
from models import SurvivalAction

with SurvivalEnv(base_url="https://YOUR-SPACE.hf.space").sync() as env:
    result = env.reset()
    result = env.step(SurvivalAction(choice="accept"))
    print(result.observation.money, result.reward)
```

## Run Grader

```bash
SURVIVAL_ENV_URL=https://YOUR-SPACE.hf.space python grader.py
```

## Train Q-Learning Agent

```bash
python agent.py
```

## Built With

- [OpenEnv](https://github.com/meta-pytorch/OpenEnv) by Meta × Hugging Face
- FastAPI + Uvicorn
- Python 3.11
