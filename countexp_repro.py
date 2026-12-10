# #Exploration: A Study of Count-Based Exploration for Deep RL
# (Tang, Houthooft, Foote, Stooke, Chen, Duan, Schulman, De Turck, Abbeel; rejected ICLR 2017, later NIPS 2017)
# arXiv:1611.04717
#
# Core claim tested at toy scale: a count-based exploration bonus (reward bonus ~ beta/sqrt(N(s)))
# makes exploration in a sparse-reward MDP substantially more sample-efficient than plain
# epsilon-greedy Q-learning.
#
# Environment: 30x30 two-room gridworld. A wall at column 15 with a single corridor cell at row 15
# separates start (0,0) from goal (29,29). Reward +1 on reaching the goal, 0 otherwise, 400 steps max.
# Agent: tabular Q-learning (alpha 0.1, gamma 0.99, epsilon 0.05) with an optional count bonus.
import json, math
import numpy as np

W = 15
WALL_COL = 7
CORRIDOR_ROW = 7
START = (0, 0)
GOAL = (W - 1, W - 1)
MAX_STEPS = 300
EPISODES = 400
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def is_wall(r, c):
    return c == WALL_COL and r != CORRIDOR_ROW


def step(s, a):
    dr, dc = ACTIONS[a]
    nr, nc = s[0] + dr, s[1] + dc
    if nr < 0 or nr >= W or nc < 0 or nc >= W or is_wall(nr, nc):
        nr, nc = s
    return (nr, nc)


def sidx(s):
    return s[0] * W + s[1]


def run(beta, seed, eps=0.10, mode="count"):
    rng = np.random.default_rng(seed)
    Q = np.zeros((W * W, 4))
    N = np.zeros(W * W)
    first_goal = None
    rets = []
    for ep in range(EPISODES):
        s = START
        ret = 0.0
        for _ in range(MAX_STEPS):
            i = sidx(s)
            if rng.random() < eps:
                a = int(rng.integers(4))
            else:
                row = Q[i]
                best = np.flatnonzero(row == row.max())
                a = int(best[rng.integers(len(best))])
            ns = step(s, a)
            j = sidx(ns)
            N[j] += 1.0
            r = 1.0 if ns == GOAL else 0.0
            if beta <= 0:
                bonus = 0.0
            elif mode == "count":
                bonus = beta / math.sqrt(N[j])
            else:  # novelty: one-time bonus on the first visit to a state
                bonus = beta if N[j] == 1.0 else 0.0
            Q[i, a] += 0.1 * (r + bonus + 0.99 * np.max(Q[j]) - Q[i, a])
            ret += r
            s = ns
            if ns == GOAL:
                if first_goal is None:
                    first_goal = ep
                break
        rets.append(ret)
    last = rets[-50:]
    return {
        "first_goal_episode": first_goal,
        "success_last50": float(np.mean([1.0 if x > 0 else 0.0 for x in last])),
        "mean_return_last50": float(np.mean(last)),
        "states_visited": int((N > 0).sum()),
    }


def main():
    seeds = [0, 1, 2, 3, 4]
    conditions = {
        "baseline_eps_greedy": (0.0, "count"),
        "count_bonus_beta_0.001": (0.001, "count"),
        "count_bonus_beta_0.005": (0.005, "count"),
        "count_bonus_beta_0.02": (0.02, "count"),
        "count_bonus_beta_0.10": (0.10, "count"),
        "first_visit_novelty_beta_0.02": (0.02, "novelty"),
    }
    out = {"paper": "#Exploration (Tang et al.), arXiv:1611.04717, rejected ICLR 2017",
           "env": "15x15 two-room gridworld, single-cell corridor at (7,7), sparse +1 goal, 300 step cap",
           "agent": "tabular Q-learning alpha=0.1 gamma=0.99 epsilon=0.10, random tie-breaking",
           "episodes": EPISODES, "seeds": seeds, "runs": {}}
    for name, (beta, mode) in conditions.items():
        rows = [run(beta, s, mode=mode) for s in seeds]
        out["runs"][name] = {
            "beta": beta, "mode": mode,
            "per_seed": rows,
            "first_goal_episode_mean": float(np.mean([r["first_goal_episode"] if r["first_goal_episode"] is not None else EPISODES for r in rows])),
            "success_last50_mean": float(np.mean([r["success_last50"] for r in rows])),
            "states_visited_mean": float(np.mean([r["states_visited"] for r in rows])),
        }
        print(name, json.dumps(out["runs"][name]["first_goal_episode_mean"]), out["runs"][name]["success_last50_mean"], out["runs"][name]["states_visited_mean"])
    with open("/tmp/revival/countexp_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
