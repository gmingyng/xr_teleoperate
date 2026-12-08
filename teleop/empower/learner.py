"""Continuous SAC with RLPD replay sampling and optional PVP supervision."""
import copy
import random
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.LayerNorm(128), nn.ReLU(),
                         nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(),
                         nn.Linear(128, outputs))


class Policy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor = mlp(state_dim, 2 * action_dim)
        self.critics = nn.ModuleList(mlp(state_dim + action_dim, 1) for _ in range(5))

    def action(self, state, sample=False):
        mean, log_std = self.actor(state).chunk(2, -1)
        if not sample:
            return mean.tanh()
        dist = torch.distributions.Normal(mean, log_std.clamp(-5, 1).exp())
        raw = dist.rsample()
        log_det = 2 * (np.log(2.) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (dist.log_prob(raw) - log_det).sum(-1, keepdim=True)

    def values(self, state, action):
        sa = torch.cat((state, action), -1)
        return torch.stack([q(sa) for q in self.critics])


class Replay:
    def __init__(self, capacity=50000):
        self.prior = deque(maxlen=capacity)
        self.online = deque(maxlen=capacity)

    def batch(self, size):
        n = size // 2 if self.prior and self.online else size if self.prior else 0
        rows = random.choices(self.prior, k=n) + random.choices(self.online, k=size-n)
        return [torch.as_tensor(np.stack(field), dtype=torch.float32) for field in zip(*rows)]


class SAC:
    def __init__(self, states, actions):
        self.policy = Policy(states, actions)
        self.targets = copy.deepcopy(self.policy.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.policy.actor.parameters(), lr=3e-4)
        self.q_opt = torch.optim.Adam(self.policy.critics.parameters(), lr=3e-4)
        self.log_alpha = torch.tensor(-2.3, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.target_entropy = -actions

    def update(self, batch, damping=False):
        s, ns, assist, damp, success, vibration, done, human, rejected, veto = batch
        a, reward = (damp, vibration) if damping else (assist, success)
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            na, lp = self.policy.action(ns, sample=True)
            sa = torch.cat((ns, na), -1)
            q1, q2 = random.sample(list(self.targets), 2)
            target = reward + .99 * (1 - done) * (torch.minimum(q1(sa), q2(sa)) - alpha * lp)
        q = self.policy.values(s, a)
        loss = (q - target).square().mean()
        if not damping:
            # Anchors supervise Q directly; a vetoed action never generates a fictitious transition.
            bad = self.policy.values(s, rejected)
            loss = loss + (human * (q - 1).square()).mean() + (veto * (bad + 1).square()).mean()
        self.q_opt.zero_grad()
        loss.backward()
        self.q_opt.step()
        self.policy.critics.requires_grad_(False)
        action, lp = self.policy.action(s, sample=True)
        actor_loss = (alpha * lp - self.policy.values(s, action).mean(0)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        self.policy.critics.requires_grad_(True)
        self.alpha_opt.zero_grad()
        (-(self.log_alpha * (lp.detach() + self.target_entropy)).mean()).backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for t, p in zip(self.targets.parameters(), self.policy.critics.parameters()):
                t.lerp_(p, .005)
