"""Batched LFIRL data access. Episode ends are inclusive terminal transitions."""
import json
import tempfile
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from utils.utils import canonicalize_obs, make_env


def _map(fn, data):
    return {k: fn(v) for k, v in data.items()} if isinstance(data, Mapping) else fn(data)


def _cat(items):
    if isinstance(items[0], Mapping):
        return {k: np.concatenate([x[k] for x in items]) for k in items[0]}
    return np.concatenate(items)


def _stack(items):
    if isinstance(items[0], Mapping):
        return {k: np.stack([x[k] for x in items]) for k in items[0]}
    return np.stack(items)


def collect_uniform(env_id, episodes, seed):
    """Collect independent reference data. Neither rewards nor success labels are used."""
    if episodes < 1:
        raise ValueError("reference.num_trajectories must be positive")
    env = make_env(env_id, seed=seed)
    rng = np.random.default_rng(seed)
    obs, actions, next_obs, ends = [], [], [], []
    try:
        low, high = env.action_space.low, env.action_space.high
        if not (np.isfinite(low).all() and np.isfinite(high).all() and (high > low).all()):
            raise ValueError("Uniform reference requires finite Box action bounds")
        for i in range(episodes):
            state, _ = env.reset(seed=seed + i)
            done = False
            while not done:
                obs.append(canonicalize_obs(state))
                action = rng.uniform(low, high).astype(env.action_space.dtype)
                state, _, terminal, timeout, _ = env.step(action)
                done = bool(terminal or timeout)
                next_obs.append(canonicalize_obs(state))
                actions.append(action.reshape(-1))
                ends.append(done)
    finally:
        env.close()
    return dict(states=_stack(obs), next_states=_stack(next_obs),
                actions=np.asarray(actions, np.float32), dones=np.asarray(ends, bool))


def reference_data(env_id, episodes, seed, directory, *, offline_only=False):
    """Reuse the exact training reference trajectories, separately from test rollouts."""
    directory = Path(directory)
    tag = env_id.replace("/", "_").replace(":", "_")
    path = directory / f"{tag}_uniform_{episodes}_seed{seed}_v1.npz"
    spec = dict(env_id=env_id, episodes=episodes, seed=seed, policy="uniform", version=1)
    if not path.exists():
        if offline_only:
            raise FileNotFoundError(f"Missing reference archive: {path}. Run --prepare-reference first.")
        data = collect_uniform(env_id, episodes, seed)
        if isinstance(data["states"], dict):
            raise ValueError("Reference caching supports flat observations (Push-T and Pen)")
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".npz", dir=directory, delete=False) as f:
            tmp = Path(f.name)
        try:
            np.savez_compressed(tmp, metadata=json.dumps(spec), **data)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(str(archive["metadata"].item())) != spec:
            raise ValueError(f"Reference protocol mismatch: {path}")
        data = {k: archive[k] for k in ("states", "next_states", "actions", "dones")}
    n = len(data["actions"])
    if (not n or any(len(a) != n or not np.isfinite(a).all() for a in data.values())
            or data["dones"].sum() != episodes or not data["dones"][-1]
            or data["states"].shape != data["next_states"].shape):
        raise ValueError(f"Invalid reference data: {path}")
    return data, path


def expert_source(offline):
    states = offline.states_dict if offline.states_dict is not None else offline.states
    nxt = offline.next_states
    if isinstance(states, dict):
        # Some older dict archives only stored raw flat next_states. Reconstruct
        # nonterminal successors without ever reaching into a different episode.
        if offline.obs_slices and sum(x.stop - x.start for x in offline.obs_slices.values()) == nxt.shape[1]:
            nxt = {k: nxt[:, offline.obs_slices[k]] for k in states}
        else:
            j = np.arange(len(offline.actions))
            j = np.minimum(j + (~np.asarray(offline.dones, bool)).astype(int), len(j) - 1)
            nxt = _map(lambda x: x[j], states)
    return dict(states=states, next_states=nxt, actions=offline.actions, dones=offline.dones)


def combine(*sources):
    return {k: _cat([s[k] for s in sources]) for k in sources[0]}


class TransitionBuffer:
    """One row per action. History is padded on the left, action chunks on the right."""
    def __init__(self, source, history, device):
        n = len(source["actions"])
        if not n or history < 1:
            raise ValueError("Empty buffer or invalid observation horizon")
        self.device = device
        done = np.asarray(source["dones"], bool).reshape(-1).copy()
        if len(done) != n:
            raise ValueError("One episode-end flag required per transition")
        done[-1] = True
        ends = np.flatnonzero(done)
        starts = np.r_[0, ends[:-1] + 1]
        lengths = ends - starts + 1
        start = np.repeat(starts, lengths)
        self.end = torch.as_tensor(np.repeat(ends, lengths), dtype=torch.long, device=device)
        idx = np.arange(n)[:, None] + np.arange(1-history, 1)
        idx = np.maximum(idx, start[:, None])
        def as_float(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)
        self.obs = _map(lambda x: as_float(x[idx]), source["states"])
        nxt = _map(as_float, source["next_states"])
        def shift(x, y):
            return torch.cat((x[:, 1:], y[:, None, :]), dim=1)
        self.next_obs = ({k: shift(x, nxt[k]) for k, x in self.obs.items()}
                         if isinstance(self.obs, dict) else shift(self.obs, nxt))
        self.actions = as_float(source["actions"]).reshape(n, -1)
        self.dones = as_float(done)

    def batch(self, ids, horizon=0):
        take = lambda x: x.index_select(0, ids)
        chunk = None
        if horizon:
            steps = torch.arange(horizon, device=self.device)
            idx = torch.minimum(ids[:, None] + steps, self.end[ids, None])
            chunk = self.actions[idx]
        return _map(take, self.obs), _map(take, self.next_obs), take(self.actions), take(self.dones), chunk
