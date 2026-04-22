"""Evaluate a trained GeeseNet agent in kaggle_environments.

Runs N episodes of Hungry Geese with one seat controlled by the trained model
and the remaining seats filled with the chosen opponent (random or greedy).
Reports average placement, win rate, and reward distribution.

Usage:
    python evaluate.py models/latest.pth --episodes 40 --opponent greedy
"""
from __future__ import annotations

import argparse
import collections
import random

import numpy as np
import torch

from kaggle_environments import make
from kaggle_environments.envs.hungry_geese.hungry_geese import (
    Action, Configuration, GreedyAgent, Observation,
)

from handyrl.envs.kaggle.hungry_geese import Environment, GeeseNet

ACTIONS = ['NORTH', 'SOUTH', 'WEST', 'EAST']


def make_input(obses):
    b = np.zeros((17, 7 * 11), dtype=np.float32)
    obs = obses[-1]
    idx = obs['index']
    for p, pos_list in enumerate(obs['geese']):
        for pos in pos_list[:1]:
            b[0 + (p - idx) % 4, pos] = 1
        for pos in pos_list[-1:]:
            b[4 + (p - idx) % 4, pos] = 1
        for pos in pos_list:
            b[8 + (p - idx) % 4, pos] = 1
    if len(obses) > 1:
        for p, pos_list in enumerate(obses[-2]['geese']):
            for pos in pos_list[:1]:
                b[12 + (p - idx) % 4, pos] = 1
    for pos in obs['food']:
        b[16, pos] = 1
    return b.reshape(-1, 7, 11)


class ModelAgent:
    """Kaggle-style agent that uses a trained GeeseNet."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.obses: list[dict] = []

    def __call__(self, obs_dict, _config_dict=None):
        self.obses.append(dict(obs_dict))
        x = torch.from_numpy(make_input(self.obses)).unsqueeze(0)
        with torch.no_grad():
            out = self.model(x)
        p = out['policy'].squeeze(0).cpu().numpy()
        return ACTIONS[int(np.argmax(p))]


def greedy_agent_factory():
    agent = GreedyAgent(Configuration({'rows': 7, 'columns': 11}))

    def call(obs_dict, config_dict):
        return agent(Observation(obs_dict))

    return call


def random_agent(obs_dict, _config_dict=None):
    return random.choice(ACTIONS)


def load_model(path: str) -> torch.nn.Module:
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = GeeseNet()
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def run_episode(env, agents):
    steps = env.run(agents)
    final = steps[-1]
    rewards = [s['reward'] if s['reward'] is not None else -1 for s in final]
    return rewards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_path')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--opponent', choices=['random', 'greedy'], default='greedy')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = load_model(args.model_path)
    opp_factory = greedy_agent_factory if args.opponent == 'greedy' else (lambda: random_agent)

    placements = []
    wins = 0
    rewards_self = []
    for ep in range(args.episodes):
        env = make('hungry_geese', debug=False)
        # Seat 0 is the trained agent; rest use the chosen opponent (fresh instance per seat).
        agents = [ModelAgent(model), opp_factory(), opp_factory(), opp_factory()]
        rewards = run_episode(env, agents)
        # Rank higher reward = better placement. Tie => shared rank.
        order = sorted(range(4), key=lambda i: -rewards[i])
        my_rank = order.index(0) + 1
        placements.append(my_rank)
        rewards_self.append(rewards[0])
        if my_rank == 1:
            wins += 1
        print(f'ep {ep:02d}  rank={my_rank}  rewards={rewards}')

    counts = collections.Counter(placements)
    avg = sum(placements) / len(placements)
    print()
    print(f'episodes:      {args.episodes}')
    print(f'opponent:      {args.opponent}')
    print(f'win rate:      {wins / args.episodes:.3f}')
    print(f'avg placement: {avg:.3f}  (1=best, 4=worst)')
    print(f'placements:    1st={counts[1]}  2nd={counts[2]}  3rd={counts[3]}  4th={counts[4]}')
    print(f'avg reward:    {sum(rewards_self) / len(rewards_self):.1f}')


if __name__ == '__main__':
    main()
