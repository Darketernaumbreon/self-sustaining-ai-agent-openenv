"""
Q-Learning Agent Demo for Self-Sustaining AI Agent.
Shows the agent learning to survive over episodes.

Usage:
    python agent.py
"""
import os
import random
import matplotlib.pyplot as plt
from collections import defaultdict
from models import SurvivalAction
from client import SurvivalEnv

URL = os.getenv("SURVIVAL_ENV_URL", "http://localhost:8000")

# Q-table: state -> action -> value
Q = defaultdict(lambda: {"skip": 0.0, "accept": 0.0})

# Hyperparameters
ALPHA = 0.1       # learning rate
GAMMA = 0.95      # discount factor
EPSILON_START = 1.0
EPSILON_END = 0.05
EPISODES = 200
DECAY = (EPSILON_START - EPSILON_END) / EPISODES


def get_state(obs):
    """Discretize observation into a simple state tuple."""
    return (obs.money_level, obs.task_type)


def choose_action(state, epsilon):
    """Epsilon-greedy action selection."""
    if random.random() < epsilon:
        return random.choice(["skip", "accept"])
    q_vals = Q[state]
    return max(q_vals, key=q_vals.get)


def train():
    print("=" * 60)
    print("  Self-Sustaining AI Agent — Q-Learning Training")
    print("=" * 60)
    print()

    epsilon = EPSILON_START
    survival_history = []
    steps_history = []

    with SurvivalEnv(base_url=URL).sync() as env:
        for ep in range(1, EPISODES + 1):
            res = env.reset()
            obs = res.observation
            state = get_state(obs)

            total_reward = 0
            steps = 0

            while True:
                action = choose_action(state, epsilon)
                res = env.step(SurvivalAction(choice=action))
                obs = res.observation
                reward = res.reward or 0.0

                next_state = get_state(obs)

                # Q-learning update
                best_next = max(Q[next_state].values())
                Q[state][action] += ALPHA * (reward + GAMMA * best_next - Q[state][action])

                state = next_state
                total_reward += reward
                steps += 1

                if res.done:
                    break

            epsilon = max(EPSILON_END, epsilon - DECAY)
            survived = obs.money > 0
            survival_history.append(survived)
            steps_history.append(steps)

            # Print progress
            print(f"Episode {ep}: Survived {steps} steps, Final Money: {obs.money}")

    # Summary
    print()
    print("=" * 60)
    print("  Training Complete — Learning Progression")
    print("=" * 60)

    chunks = [survival_history[i:i+25] for i in range(0, len(survival_history), 25)]
    for i, chunk in enumerate(chunks):
        rate = sum(chunk) / len(chunk) * 100
        bar = "█" * int(rate / 5) + "░" * (20 - int(rate / 5))
        label = f"Ep {i*25+1:>3d}-{i*25+len(chunk):>3d}"
        print(f"  {label} | {bar} | {rate:.0f}% survival")

    overall = sum(survival_history) / len(survival_history) * 100
    print(f"\n  Overall survival rate: {overall:.1f}%")

    # Show learned policy
    print()
    print("=" * 60)
    print("  Learned Policy (Q-table highlights)")
    print("=" * 60)
    for state in sorted(Q.keys()):
        vals = Q[state]
        best = max(vals, key=vals.get)
        print(f"  {str(state):<28s} → {best:<8s} (skip={vals['skip']:>+6.1f}, accept={vals['accept']:>+6.1f})")

    # Plot progression
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, EPISODES + 1), steps_history, marker='o', alpha=0.6, color='#3b82f6')
    plt.xlabel("Episode")
    plt.ylabel("Survival Steps")
    plt.title("Agent Survival Progression over 200 Episodes")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig("survival_plot.png")
    print("\n[INFO] Saved learning progression plot to 'survival_plot.png'")


if __name__ == "__main__":
    train()
