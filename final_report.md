# 🤖 Self-Sustaining AI Agent: An OpenEnv Reinforcement Learning Environment

## 📌 Project Overview
The **Self-Sustaining AI Agent** is a strategic Reinforcement Learning environment built using the [Meta OpenEnv](https://github.com/meta-pytorch/OpenEnv) framework. In this environment, an agent acts as a deployed AI service that must fund its own operational costs ("compute tokens") by selectively accepting tasks under uncertainty. 

Instead of traditional spatial survival games, this environment models the economic survival of an AI agent operating in a dynamic market. 

---

## 🎯 Hackathon Alignment
This project was built to satisfy the requirements of the **Meta PyTorch OpenEnv Hackathon (x Scaler)**:
- **✅ Working RL Environment**: Custom environment subclassing OpenEnv's base `Environment`.
- **✅ Custom Tasks**: The agent must manage "Standard", "Premium", and "None" task states.
- **✅ Reward Logic**: Balancing guaranteed small income vs. volatile high-reward high-risk decisions.
- **✅ Automated Grading**: Includes a fully functional programmatic `grader.py` with 12 distinct assertions verifying the environment logic.
- **✅ Agent Interaction**: Supplied with a Q-Learning implementation (`agent.py`) demonstrating standard Gym-style loops and progression.

---

## 🧠 Environment Mechanics

### Core Narrative
The agent starts with a foundation of **₹100**. Every single "step", the system deducts a fixed operational compute cost of **₹5**. To survive its 30-step lifecycle without hitting ₹0, the agent must strategically evaluate the current task available against its current funds. This environment models cost-aware AI systems, where intelligence must justify its own operational expense—mirroring real-world LLM deployment economics.

A random policy agent fails within ~5–10 steps, while the trained agent consistently survives the full 30-step horizon.

### The Observation Space
At each step, the model observes its current state formatted as a Pydantic Schema:
```json
{
  "money": 95.0,
  "money_level": "high", // low, mid, high
  "task_type": "standard", // standard, premium, none
  "potential_revenue": 8.0,
  "token_cost": 5.0,
  "step": 1,
  "message": "Accepted standard task: +₹8"
}
```

### The Action Space
The agent chooses between two discrete actions:
1. `skip` — Easiest path. Reject the task, only pay the ₹5 baseline cost.
2. `accept` — Take the task.

### Rewards & The Regime (Dynamic Difficulty)
Accepting a task yields the following:
* **Standard Task:** Reliable, low-ceiling work. Net reward: `+₹3` (₹8 Revenue - ₹5 Cost).
* **Premium Task:** Risky, high-ceiling work. 50% chance of `+₹15` (Win) or `-₹20` (Loss) net reward.

**"Regime Lite" Task Flow:**
To force the agent to learn a dynamic strategy rather than a static one, the environment adjusts the task distribution based on the step count:
- **Steps 0–9 (Early):** Plentiful standard tasks. The agent must build its runway cache.
- **Steps 10–19 (Mid):** Surge of premium tasks. The agent must carefully wager its cache to grow further.
- **Steps 20–29 (Late):** "Demand dries up", mostly `none`. The agent is forced to skip and bleed out, testing if its runway was large enough.

---

## 🕹️ Technical Architecture

### 1. Server (`server/environment.py` & `server/app.py`)
- Harnesses `openenv.core.env_server.create_app` configured with `SUPPORTS_CONCURRENT_SESSIONS=True` for robust scaling and multi-evaluation bounds.
- Operates a fast Websocket lifecycle at `/ws` using FastAPI & Uvicorn.
- Serves an interactive visualization client at the root path (`/`).

### 2. Client & Q-Learning Agent (`agent.py`)
An out-of-the-box epsilon-greedy Q-Learning training loop successfully establishes baselines. Over 200 episodes, the agent observes its discretized state (`money_level`, `task_type`) and shifts its policy. 
- Early episodes die randomly by stepping into bad Premium tasks with a `low` money level. 
- Around episode 50, the agent learns to secure standard tasks and selectively accept premiums only with a `high` cache, regularly achieving maximum survival.

### 3. Verification & Grader (`grader.py`)
A comprehensive programmatic evaluation testing the API bounds. Validates observations, asserts reward structures (cost deduction without action), ensures termination logic bounds (episode death natively enforced at $<= 0$), and asserts the specific OpenEnv SDK data typing rules. **Passes 12/12.**

---

## 🚀 Quickstart & Deployment

Run locally on port `8000`:
```bash
# Setup Virtual Environment (if not already done)
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r server/requirements.txt

# Start Server
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```
- **Play Graphically:** Open `http://localhost:8000` via your web browser to test it out via the custom UI. 
- **Verify Logic:** Run `python grader.py` in a new terminal to see the 12/12 evaluation bounds pass.
- **Train AI Details:** Run `python agent.py` to watch an interactive training summary output.

Ready for standalone **HuggingFace Spaces (Docker SDK)** zero-config deployment using the included Dockerfile.
