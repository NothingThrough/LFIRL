from __future__ import annotations

import os
import argparse
import yaml
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.gym_compat import gym
from tqdm import tqdm
from typing import Optional, Dict, Any, Tuple, Union, List

from utils.utils import (
    make_env,
    evaluate_policy_receding,
    compute_obs_stats_flat,
    compute_obs_stats_dict,
    seed_everything,
)
from utils.transitions import TransitionBuffer, reference_data, combine, expert_source
from utils.expert_identity import expert_digest, load_expert_arrays
from utils.logger import Logger
from utils.cuda_step import CudaStep, DeviceMoments, terminal_mean_square

from policy_training.train_diffusion_policy import (
    train_diffusion_policy,
    build_diffusion_policy_model,
    get_policy_checkpoint_candidates,
    policy_fingerprint,
    resolve_policy_backend,
)
from models.diffusion_model import DiffusionPolicyTimeseries
from models.q_network import QNetwork
from models.v_network import VNetwork
from models.r_network import RewardNetwork

from datasets.dataset import OfflineDataset

Tensor = torch.Tensor
ObsType = Union[Tensor, Dict[str, Tensor]]


def sanitize_env_id(env_id: str) -> str:
    return env_id.replace("/", "_").replace(":", "_")


def ensure_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class RunningMeanStd:
    """Track mean/std online to standardize target_r during training."""

    def __init__(self, eps: float = 1e-4):
        self.count = eps
        self.mean = 0.0
        self.var = 1.0

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.detach()
        batch_mean = x.mean().item()
        batch_var = x.var(unbiased=False).item()
        batch_count = float(x.numel())

        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta * delta * (self.count * batch_count / tot)
        new_var = M2 / tot

        self.mean = new_mean
        self.var = max(new_var, 1e-6)
        self.count = tot

    @property
    def std(self):
        return math.sqrt(self.var)


def _build_flat_obs_for_policy(
    obs: ObsType,
    policy_obs_keys: Optional[List[str]],
    device: torch.device,
) -> torch.Tensor:
    """
    Convert dict-obs {k:[B,To,Sk]} to flat obs [B,To,S] using policy_obs_keys order.
    If obs is already Tensor -> return [B,To,S] tensor.
    """
    if isinstance(obs, torch.Tensor):
        x = obs.to(device=device, dtype=torch.float32)
        if x.dim() == 2:
            # [To,S] -> [1,To,S]
            x = x.unsqueeze(0)
        return x

    assert policy_obs_keys is not None and len(policy_obs_keys) > 0, \
        "policy_obs_keys must be provided for dict-obs flattening."

    parts = []
    for k in policy_obs_keys:
        v = obs[k]
        if not isinstance(v, torch.Tensor):
            v = torch.as_tensor(v, dtype=torch.float32)
        if v.dim() == 2:
            v = v.unsqueeze(0)  # [1,To,Sk]
        parts.append(v.to(device=device, dtype=torch.float32))
    return torch.cat(parts, dim=-1)  # [B,To,S]


def _sample_indices(indices: np.ndarray, max_samples: int) -> np.ndarray:
    if max_samples is None or max_samples <= 0 or len(indices) <= max_samples:
        return indices
    return np.random.choice(indices, size=max_samples, replace=False)


@torch.no_grad()
def warmup_fit_dp_normalizer(
    dp_model: DiffusionPolicyTimeseries,
    offline: OfflineDataset,
    policy_obs_keys: Optional[List[str]],
    device: torch.device,
    mode: str = "gaussian",          # MUST be "gaussian" or "limits"
    max_samples: int = 200000,
):
    """
    Warm-up fit to create normalizer internal params/buffers (structure).
    Immediately after this, we will load ckpt again to overwrite with true stats.
    """
    if not hasattr(dp_model, "normalizer") or dp_model.normalizer is None:
        print("[DP-Norm] No normalizer on dp_model; skip warmup fit.")
        return

    if mode not in ["gaussian", "limits"]:
        mode = "gaussian"

    if hasattr(offline, "train_indices") and offline.train_indices is not None:
        idx = np.asarray(offline.train_indices, dtype=np.int64)
    else:
        idx = np.arange(len(offline.actions), dtype=np.int64)
    idx = _sample_indices(idx, max_samples)

    if getattr(offline, "states_dict", None) is not None:
        assert policy_obs_keys is not None and len(policy_obs_keys) > 0
        obs_arr = np.concatenate([offline.states_dict[k][idx] for k in policy_obs_keys], axis=-1).astype(np.float32)
    else:
        obs_arr = np.asarray(offline.states[idx], dtype=np.float32)

    act_arr = np.asarray(offline.actions[idx], dtype=np.float32)

    if obs_arr.ndim == 1:
        obs_arr = obs_arr.reshape(-1, 1)
    if act_arr.ndim == 1:
        act_arr = act_arr.reshape(-1, 1)

    payload = {
        "obs": torch.as_tensor(obs_arr, dtype=torch.float32, device=device),
        "action": torch.as_tensor(act_arr, dtype=torch.float32, device=device),
    }

    # Some implementations want seq input; we try flat first, then seq.
    try:
        dp_model.normalizer.fit(payload, mode=mode)
        print(f"[DP-Norm] Warmup fit OK (flat). mode={mode}, N={len(idx)}")
        return
    except Exception as e1:
        payload2 = {
            "obs": payload["obs"].unsqueeze(1),      # [N,1,S]
            "action": payload["action"].unsqueeze(1) # [N,1,A]
        }
        dp_model.normalizer.fit(payload2, mode=mode)
        print(f"[DP-Norm] Warmup fit OK (seq). mode={mode}, N={len(idx)}")
        return


def load_dp_with_normalizer_preload(
    *,
    dp_model: DiffusionPolicyTimeseries,
    ckpt_path: str,
    offline: OfflineDataset,
    policy_obs_keys: Optional[List[str]],
    device: torch.device,
    expected_fingerprint: Optional[str] = None,
    mode: str = "gaussian",
    max_samples: int = 200000,
) -> Tuple[List[str], List[str]]:
    raw_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    fingerprint = getattr(raw_state, "_metadata", {}).get("", {}).get("lfirl_fingerprint")
    if expected_fingerprint is not None and fingerprint is not None and fingerprint != expected_fingerprint:
        raise ValueError(f"Policy data or configuration changed. Move {ckpt_path} before pretraining again.")
    if fingerprint is None:
        print("[Policy] Existing weights have no embedded data/config fingerprint.")
    missing, unexpected = dp_model.load_state_dict(raw_state, strict=False)

    # If normalizer params appear in ckpt but are unexpected, it means normalizer structure not created yet.
    has_norm_unexpected = any(k.startswith("normalizer.") for k in unexpected)
    if has_norm_unexpected:
        print(f"[DP-Norm] Found {sum(k.startswith('normalizer.') for k in unexpected)} unexpected normalizer keys. "
              f"Warmup-fit to create structure, then reload ckpt to preload.")
        warmup_fit_dp_normalizer(
            dp_model=dp_model,
            offline=offline,
            policy_obs_keys=policy_obs_keys,
            device=device,
            mode=mode,
            max_samples=max_samples,
        )
        # Reload again: now normalizer keys should be loadable
        missing, unexpected = dp_model.load_state_dict(raw_state, strict=False)

    return missing, unexpected


@torch.no_grad()
def dp_action_score_from_policy(
    dp_model: DiffusionPolicyTimeseries,
    obs_t: ObsType,
    action_seq: torch.Tensor,  # [B,Tp,A] in environment coordinates
    device: torch.device,
    policy_obs_keys: Optional[List[str]],
    t_eval: Optional[int] = None,
) -> torch.Tensor:
    """
    Use pretrained diffusion policy to get score at (s,a):
      g*(s,a) ~= d/da log p(a|s) in original action space.

    IMPORTANT:
      - If env obs is dict, dp policy was trained on flattened obs_dim. We must flatten here too.
    """
    dp_model.eval()

    # obs -> [B,To,S]
    obs_batch = _build_flat_obs_for_policy(obs_t, policy_obs_keys, device=device)

    if action_seq.ndim != 3 or action_seq.shape[1] != dp_model.n_action_steps:
        raise ValueError("Provide an episode-bounded action chunk starting at t")
    g_star = dp_model.score_first_action(
        obs=obs_batch,
        action_seq=action_seq,
        t_eval=t_eval,
    )  # [B,A]

    return g_star.contiguous()


def _qhat_value(q_hat: QNetwork, obs: ObsType, action: torch.Tensor) -> torch.Tensor:
    """Return the action-dependent Qhat term, avoiding any internal state-bias head."""
    if hasattr(q_hat, "q_hat_value"):
        return q_hat.q_hat_value(obs, action)
    return q_hat(obs, action)


def _select_obs_by_mask(obs: ObsType, mask: torch.Tensor) -> ObsType:
    if isinstance(obs, dict):
        return {k: v[mask] for k, v in obs.items()}
    return obs[mask]


def _repeat_obs_for_samples(obs: ObsType, repeats: int) -> ObsType:
    if repeats <= 1:
        return obs
    if isinstance(obs, dict):
        return {
            k: v.repeat(repeats, *([1] * (v.dim() - 1)))
            for k, v in obs.items()
        }
    return obs.repeat(repeats, *([1] * (obs.dim() - 1)))


def _sample_uniform_actions(
    *,
    num_actions: int,
    action_dim: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    low = torch.as_tensor(action_low, dtype=torch.float32, device=device).view(1, action_dim)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device).view(1, action_dim)
    return low + (high - low) * torch.rand((num_actions, action_dim), device=device)


def train_qhat_LFIRL_step(
    *,
    q_hat: QNetwork,
    q_optim: torch.optim.Optimizer,
    dp_model: DiffusionPolicyTimeseries,
    obs: ObsType,
    action: torch.Tensor,
    device: torch.device,
    policy_obs_keys: Optional[List[str]],
    q_loss_cfg: dict,
    action_seq: torch.Tensor,
    action_scale: torch.Tensor,
    action_center: torch.Tensor,
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> torch.Tensor:
    """
    Stage1:
      - LFIRL gradient matching: || dQhat/da - score_dp ||^2
      - Ranking loss: encourage Qhat(s,a_expert) > Qhat(s,a_rand) + margin
    """
    q_hat.train()

    beta_scale = float(q_loss_cfg.get("beta_scale", 1.0))
    use_huber = bool(q_loss_cfg.get("use_huber", False))
    huber_delta = float(q_loss_cfg.get("huber_delta", 1.0))
    clip_grad_norm = float(q_loss_cfg.get("clip_grad_norm", 1.0))
    q_l2_reg = float(q_loss_cfg.get("q_l2_reg", 0.0))

    rank_weight = float(q_loss_cfg.get("rank_weight", 0.0))
    rank_margin = float(q_loss_cfg.get("rank_margin", 1.0))
    rank_samples = int(q_loss_cfg.get("rank_samples", 4))
    dp_t_eval_cfg = q_loss_cfg.get("dp_t_eval", None)
    dp_t_eval = None if dp_t_eval_cfg is None else int(dp_t_eval_cfg)
    if dp_t_eval is not None and dp_t_eval < 0:
        dp_t_eval = None

    match_noisy = bool(q_loss_cfg.get("match_noisy_action", False))
    with torch.no_grad():
        if match_noisy:
            g_star, noisy = dp_model.score_first_action(
                obs=_build_flat_obs_for_policy(obs, policy_obs_keys, device=device),
                action_seq=action_seq, t_eval=dp_t_eval, return_noisy_action=True)
            gradient_action = (noisy - action_center) / action_scale
        else:
            g_star = dp_action_score_from_policy(
                dp_model=dp_model, obs_t=obs, action_seq=action_seq, device=device,
                policy_obs_keys=policy_obs_keys, t_eval=dp_t_eval)
            gradient_action = action
        g_star = beta_scale * g_star

    g_hat = q_hat.q_grad_wrt_action(
        obs=obs,
        action=gradient_action,
        retain_graph=True,
        create_graph=True,
    )
    if g_hat.dim() > 2:
        g_hat = g_hat.view(g_hat.size(0), -1)
    # u = (a - center) / scale. Match both derivatives in the original
    # environment units, preserving the relative weight of the margin loss.
    # Computing the MSE in u instead multiplies it by 256**2 on Push-T.
    g_hat = g_hat / action_scale

    if use_huber:
        grad_loss = F.smooth_l1_loss(g_hat, g_star, beta=huber_delta)
    elif match_noisy:
        grad_loss = (g_hat - g_star).square().sum(dim=-1).mean()
    else:
        grad_loss = F.mse_loss(g_hat, g_star)

    loss = grad_loss

    if rank_weight > 0.0 and rank_samples > 0:
        B = action.size(0)
        A = action.size(1)
        low = torch.as_tensor(action_low, dtype=torch.float32, device=device).view(1, A)
        high = torch.as_tensor(action_high, dtype=torch.float32, device=device).view(1, A)

        radius = q_loss_cfg.get("rank_radius_fraction")
        if radius is not None:
            if not 0 < float(radius) <= 1:
                raise ValueError("rank_radius_fraction must lie in (0, 1]")
            # Uniform in the local box intersected with the action bounds.
            extent = (high - low) * float(radius)
            anchor = action.clamp(min=low, max=high)
            low = torch.maximum(low, anchor - extent)
            high = torch.minimum(high, anchor + extent)
        u = torch.rand((rank_samples, B, A), device=device)
        rand_actions = (low + (high - low) * u).reshape(-1, A)
        if isinstance(obs, dict):
            obs_rep = {k: v.repeat(rank_samples, 1, 1) for k, v in obs.items()}
        else:
            obs_rep = obs.repeat(rank_samples, 1, 1)

        q_expert = _qhat_value(q_hat, obs, action).view(-1)                         # [B]
        q_rand = _qhat_value(q_hat, obs_rep, rand_actions).view(rank_samples, B).t() # [B,K]

        # hinge: margin - (q_e - q_r)
        hinge = F.relu(rank_margin - (q_expert.unsqueeze(1) - q_rand))
        rank_loss = hinge.mean()
        loss = loss + rank_weight * rank_loss

    if q_l2_reg > 0.0:
        q_vals = _qhat_value(q_hat, obs, action).view(-1)
        loss = loss + q_l2_reg * (q_vals ** 2).mean()

    q_optim.zero_grad(set_to_none=True)
    loss.backward()
    if clip_grad_norm and clip_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(q_hat.parameters(), clip_grad_norm)
    q_optim.step()

    return loss.detach()


def _backup_value_from_qhat(
    *,
    q_hat: QNetwork,
    b_net: VNetwork,
    next_obs: ObsType,
    action_dim: int,
    device: torch.device,
    action_low: np.ndarray,
    action_high: np.ndarray,
    num_samples: int,
    backup_type: str = "max",
    lse_beta: float = 1.0,
) -> torch.Tensor:
    """
      V(next_s) ~= b(next_s) + max_a Qhat(next_s,a)
      V(next_s) ~= b(next_s) + max_a Qhat(next_s,a)
      or b(next_s) + beta * logsumexp(Qhat/beta)
    """
    if num_samples <= 0:
        # degenerate: just b(s')
        return b_net(next_obs).view(-1)

    B = next_obs["observation"].size(0) if isinstance(next_obs, dict) else next_obs.size(0)
    A = action_dim

    low = torch.as_tensor(action_low, dtype=torch.float32, device=device).view(1, A)
    high = torch.as_tensor(action_high, dtype=torch.float32, device=device).view(1, A)
    a_rand = low + (high - low) * torch.rand((B * num_samples, A), device=device)

    if isinstance(next_obs, dict):
        obs_rep = {k: v.repeat(num_samples, 1, 1) for k, v in next_obs.items()}
    else:
        obs_rep = next_obs.repeat(num_samples, 1, 1)

    with torch.no_grad():
        qn = q_hat(obs_rep, a_rand).view(num_samples, B).t()  # [B,K]

    b_next = b_net(next_obs).view(-1)  # [B]

    if backup_type.lower() == "logsumexp":
        beta = max(float(lse_beta), 1e-6)
        v = beta * torch.logsumexp(qn / beta, dim=1) - beta * math.log(float(num_samples))
        return b_next + v
    else:
        return b_next + torch.max(qn, dim=1).values


def train_b_scale_step(
    *,
    q_hat: QNetwork,
    b_net: VNetwork,
    b_optim: torch.optim.Optimizer,
    r_net: Optional[RewardNetwork],
    r_optim: Optional[torch.optim.Optimizer],
    obs: ObsType,
    action: torch.Tensor,
    next_obs: ObsType,
    done_t: torch.Tensor,
    gamma: float,
    device: torch.device,
    action_dim: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    cfg: dict,
) -> float:
    """
    Legacy helper (not used by the LFIRL main loop):
      Freeze Qhat.
      Learn b(s) using Bellman residual on Qfull = Qhat + b(s).
      Optionally also update r_net here (fit_reward=true).
    """
    b_net.train()
    if r_net is not None:
        r_net.train()

    loss_cfg = cfg.get("loss", {}) if isinstance(cfg, dict) else {}
    fit_reward = bool(loss_cfg.get("fit_reward", False))
    num_next_samples = int(loss_cfg.get("num_next_action_samples", 16))
    backup_type = str(loss_cfg.get("backup_type", "max")).lower()
    lse_beta = float(loss_cfg.get("lse_beta", 1.0))

    use_huber = bool(loss_cfg.get("use_huber", True))
    huber_delta = float(loss_cfg.get("huber_delta", 1.0))
    clip_grad_norm = float(loss_cfg.get("clip_grad_norm", 1.0))

    with torch.no_grad():
        q_sa = q_hat(obs, action).view(-1)

    b_s = b_net(obs).view(-1)
    q_full_sa = q_sa + b_s

    if fit_reward and (r_net is not None):
        r_pred = r_net(obs, action).view(-1)
    else:
        r_pred = torch.zeros_like(q_full_sa)

    v_next = _backup_value_from_qhat(
        q_hat=q_hat,
        b_net=b_net,
        next_obs=next_obs,
        action_dim=action_dim,
        device=device,
        action_low=action_low,
        action_high=action_high,
        num_samples=num_next_samples,
        backup_type=backup_type,
        lse_beta=lse_beta,
    )

    target = r_pred + float(gamma) * (1.0 - done_t) * v_next
    td = q_full_sa - target

    if use_huber:
        loss = F.smooth_l1_loss(td, torch.zeros_like(td), beta=huber_delta)
    else:
        loss = (td ** 2).mean()

    b_optim.zero_grad(set_to_none=True)
    if fit_reward and (r_optim is not None):
        r_optim.zero_grad(set_to_none=True)

    loss.backward()

    if clip_grad_norm and clip_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(b_net.parameters(), clip_grad_norm)
        if fit_reward and (r_net is not None):
            torch.nn.utils.clip_grad_norm_(r_net.parameters(), clip_grad_norm)

    b_optim.step()
    if fit_reward and (r_optim is not None):
        r_optim.step()

    return float(loss.item())


def train_b_offset_step(
    *,
    q_hat: QNetwork,
    v_net: VNetwork,
    b_net: VNetwork,
    b_optim: torch.optim.Optimizer,
    obs: ObsType,
    action: torch.Tensor,
    next_obs: ObsType,
    done_t: torch.Tensor,
    gamma: float,
    device: torch.device,
    action_dim: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    cfg: dict,
    static_anchors: bool = False,
) -> torch.Tensor:
    """
    Stage II in LFIRL:
      freeze Qhat and the initial V, then learn the state-only offset b(s)
      with the Bellman-style calibration and terminal anchor from Eq. (11).
    """
    q_hat.eval()
    v_net.eval()
    b_net.train()

    loss_cfg = cfg.get("loss", {}) if isinstance(cfg, dict) else {}
    use_huber = bool(loss_cfg.get("use_huber", True))
    huber_delta = float(loss_cfg.get("huber_delta", 1.0))
    clip_grad_norm = float(loss_cfg.get("clip_grad_norm", 1.0))

    offset_l2_reg = float(
        loss_cfg.get(
            "offset_l2_reg",
            loss_cfg.get("b_l2_reg", loss_cfg.get("lambda_b", 0.0)),
        )
    )
    terminal_anchor_weight = float(loss_cfg.get("terminal_anchor_weight", 1.0))
    terminal_action_samples = max(int(loss_cfg.get("terminal_action_samples", 1)), 1)

    done_f = done_t.to(device=device, dtype=torch.float32).view(-1)

    with torch.no_grad():
        q_sa = _qhat_value(q_hat, obs, action).view(-1)
        v_next = v_net(next_obs).view(-1)

    b_s = b_net(obs).view(-1)
    b_next = b_net(next_obs).view(-1)

    next_value = (v_next + b_next) * (1.0 - done_f)
    delta = q_sa + b_s - float(gamma) * next_value

    if use_huber:
        transition_loss = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=huber_delta)
    else:
        transition_loss = delta.pow(2).mean()

    loss = transition_loss

    if offset_l2_reg > 0.0:
        loss = loss + offset_l2_reg * b_s.pow(2).mean()

    terminal_mask = done_f > 0.5
    if terminal_anchor_weight > 0.0 and static_anchors:
        # Avoid a host round trip and a variable-length index on each batch.
        # Draw from the same uniform distribution, retaining terminal rows only.
        term_actions = _sample_uniform_actions(
            num_actions=len(action) * terminal_action_samples, action_dim=action_dim,
            action_low=action_low, action_high=action_high, device=device,
        )
        with torch.no_grad():
            repeated = _repeat_obs_for_samples(next_obs, terminal_action_samples)
            q_term = _qhat_value(q_hat, repeated, term_actions).view(terminal_action_samples, -1)
        terminal_loss = terminal_mean_square(q_term + b_next.unsqueeze(0), terminal_mask)
        loss = loss + terminal_anchor_weight * terminal_loss
    elif terminal_anchor_weight > 0.0 and bool(terminal_mask.any().item()):
        term_obs = _select_obs_by_mask(next_obs, terminal_mask)
        term_count = int(terminal_mask.sum().item())
        term_obs_rep = _repeat_obs_for_samples(term_obs, terminal_action_samples)
        term_actions = _sample_uniform_actions(
            num_actions=term_count * terminal_action_samples,
            action_dim=action_dim,
            action_low=action_low,
            action_high=action_high,
            device=device,
        )
        with torch.no_grad():
            q_term = _qhat_value(q_hat, term_obs_rep, term_actions).view(-1)
        b_term = b_net(term_obs_rep).view(-1)
        terminal_loss = (q_term + b_term).pow(2).mean()
        loss = loss + terminal_anchor_weight * terminal_loss

    b_optim.zero_grad(set_to_none=True)
    loss.backward()
    if clip_grad_norm and clip_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(b_net.parameters(), clip_grad_norm)
    b_optim.step()

    return loss.detach()


class QHatOnlyWrapper(nn.Module):
    """Frozen view of the uncalibrated Qhat used for initial Gumbel value fitting."""
    def __init__(self, q_hat: QNetwork):
        super().__init__()
        self.q_hat = q_hat

    def forward(self, obs: ObsType, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return _qhat_value(self.q_hat, obs, action).view(-1)

    def q_value(self, obs: ObsType, action: torch.Tensor) -> torch.Tensor:
        return self.forward(obs, action)


class QFullWrapper(nn.Module):
    """
    Q_full(s,a) = Q_hat(s,a) + b(s)
    Used for Stage2/Stage3.
    """
    def __init__(self, q_hat: QNetwork, b_net: VNetwork):
        super().__init__()
        self.q_hat = q_hat
        self.b_net = b_net

    def forward(self, obs: ObsType, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            q = _qhat_value(self.q_hat, obs, action).view(-1)
        b = self.b_net(obs).view(-1)
        return q + b

    def q_value(self, obs: ObsType, action: torch.Tensor) -> torch.Tensor:
        return self.forward(obs, action)


def _stable_gumbel(diff: torch.Tensor, beta: float) -> torch.Tensor:
    """Gumbel objective times a detached, positive scalar per batch.

    Keep the largest exponent at most 10 without clipping any residual.
    The gradient direction is unchanged, even when exp(z) would overflow.
    """
    z = diff / beta
    shift = (z.detach().amax() - 10.).clamp_min(0.)
    return torch.expm1(z - shift) - torch.expm1(-shift) - z * torch.exp(-shift)


def _gumbel_rescale_loss(diff: torch.Tensor, alpha: float, max_clip: Optional[float] = None) -> torch.Tensor:
    z = diff / float(alpha)
    if max_clip is not None:
        z = z.clamp_max(float(max_clip))

    max_z = torch.max(z)
    max_z = torch.where(max_z < -1.0, torch.full_like(max_z, -1.0), max_z)
    max_z = max_z.detach()
    loss = torch.exp(z - max_z) - z * torch.exp(-max_z) - torch.exp(-max_z)
    return loss


def _expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    w_pos = float(expectile)
    w_neg = 1.0 - w_pos
    weight = torch.where(diff > 0, w_pos, w_neg)
    return weight * diff.pow(2)


def _grad_gumbel(x: torch.Tensor, alpha: float, clip_max: float = 7.0) -> torch.Tensor:
    if clip_max is not None:
        x = x.clamp_max(float(clip_max))

    x_max = torch.max(x)
    x_max = torch.where(x_max < -1.0, torch.full_like(x_max, -1.0), x_max)

    x1 = x - x_max
    num = torch.exp(x1) - torch.exp(-x_max)
    den = torch.mean(torch.exp(x1) - x * torch.exp(-x_max), dim=0, keepdim=True)
    grad = num / (den + 1e-8)
    return grad


def _gumbel_log_loss(diff: torch.Tensor, alpha: float, clip_max: float = 7.0) -> torch.Tensor:
    x = diff / float(alpha)
    grad = _grad_gumbel(x, alpha=alpha, clip_max=clip_max)
    grad_detached = grad.detach()
    loss = grad_detached * x
    return loss


def _augment_obs_and_actions_for_v(
    obs: ObsType,
    action: torch.Tensor,
    loss_cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[ObsType, torch.Tensor]:
    sample_random_times = int(loss_cfg.get("sample_random_times", 0))
    use_noise = bool(loss_cfg.get("noise", False))
    noise_std = float(loss_cfg.get("noise_std", 0.0))
    noise_clip = float(loss_cfg.get("noise_clip", 0.5))
    action_low = float(loss_cfg.get("action_low", -1.0))
    action_high = float(loss_cfg.get("action_high", 1.0))

    acts = action.to(device=device, dtype=torch.float32)
    if acts.dim() == 1:
        acts = acts.view(1, -1)
    B, A = acts.shape

    if isinstance(obs, dict):
        obs_t = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in obs.items()}
    else:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)

    obs_aug = obs_t
    acts_aug = acts

    if sample_random_times > 0:
        times = sample_random_times
        rand_acts = torch.empty(times * B, A, device=device).uniform_(action_low, action_high)

        if isinstance(obs_t, dict):
            obs_rand = {}
            for k, v in obs_t.items():
                reps = (times,) + (1,) * (v.dim() - 1)
                obs_rand[k] = v.repeat(reps)
            obs_cat = {k: torch.cat([obs_t[k], obs_rand[k]], dim=0) for k in obs_t.keys()}
        else:
            reps = (times,) + (1,) * (obs_t.dim() - 1)
            obs_rand = obs_t.repeat(reps)
            obs_cat = torch.cat([obs_t, obs_rand], dim=0)

        obs_aug = obs_cat
        acts_aug = torch.cat([acts, rand_acts], dim=0)

    if use_noise and noise_std > 0.0:
        noise = torch.randn_like(acts_aug, device=device) * noise_std
        if noise_clip is not None and noise_clip > 0:
            noise = torch.clamp(noise, -noise_clip, noise_clip)
        acts_aug = acts_aug + noise
        acts_aug = torch.clamp(acts_aug, action_low, action_high)

    return obs_aug, acts_aug


def train_v_function_step(
    *,
    v_net: VNetwork,
    v_optim: torch.optim.Optimizer,
    q_full: nn.Module,
    obs: ObsType,
    action: torch.Tensor,
    cfg: dict,
) -> torch.Tensor:
    v_net.train()
    loss_cfg = cfg.get("loss", {}) if isinstance(cfg, dict) else {}
    loss_type = str(loss_cfg.get("type", "gumbel")).lower()
    beta = float(loss_cfg.get("beta", 1.0))
    expectile = float(loss_cfg.get("expectile", 0.8))
    max_clip = loss_cfg.get("max_clip", None)
    log_loss = bool(loss_cfg.get("log_loss", False))
    clip_max = float(loss_cfg.get("clip_max", 7.0))

    device = next(v_net.parameters()).device

    obs_aug, acts_aug = _augment_obs_and_actions_for_v(
        obs=obs,
        action=action,
        loss_cfg=loss_cfg,
        device=device,
    )

    with torch.no_grad():
        q_hat = q_full(obs_aug, acts_aug).view(-1).detach()

    v_values = v_net(obs_aug).view(-1)
    diff = q_hat - v_values

    if loss_type == "expectile":
        loss_vec = _expectile_loss(diff, expectile=expectile)
    elif loss_type == "gumbel_stable":
        loss_vec = _stable_gumbel(diff, beta)
    elif loss_type == "gumbel_exact":
        z = diff / beta
        loss_vec = torch.expm1(z) - z
    else:
        if log_loss:
            loss_vec = _gumbel_log_loss(diff, alpha=beta, clip_max=clip_max)
        else:
            loss_vec = _gumbel_rescale_loss(diff, alpha=beta, max_clip=max_clip)

    loss_v = loss_vec.mean()

    v_optim.zero_grad(set_to_none=True)
    loss_v.backward()
    # The exact exponential objective can otherwise leave Adam's second
    # moments dominated by a few early outliers for the entire V fit.
    clip_grad = float(loss_cfg.get("clip_grad_norm", 0.0))
    if clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(v_net.parameters(), clip_grad)
    v_optim.step()

    return loss_v.detach()


@torch.no_grad()
def _condition_reward_actions(net, obs, actions, gain):
    """Fit an affine change of coordinates on training demonstrations only."""
    if not net.include_action or not math.isfinite(gain) or gain <= 0:
        raise ValueError("expert_residual_gain requires actions and a finite positive gain")
    # Keep the features fixed so the training-only regression stays valid.
    net.obs_encoder.requires_grad_(False)
    h = net.obs_encoder(net._norm_obs(obs)).double()
    a = actions.double()
    x, y = h - h.mean(0), a - a.mean(0)
    gram = x.T @ x
    gram.diagonal().add_(1e-3 * len(x))
    coef = torch.linalg.solve(gram, x.T @ y)
    shift = (a.mean(0) - h.mean(0) @ coef).float()
    coef = coef.float()
    residual = actions - (h.float() @ coef + shift)
    scale = gain / residual.std(0).clamp_min(1e-2)
    layer, dim = net.mlp[0], h.shape[1]

    def transform(module, inputs):
        features, act = inputs[0].split((dim, actions.shape[1]), dim=1)
        return torch.cat((features, (act - (features @ coef + shift)) * scale), dim=1)

    handle = layer.register_forward_pre_hook(transform)

    @torch.no_grad()
    def fold():
        # Express the same predictor in raw action coordinates for r_net.pt.
        sample = torch.cat((h[:256].float(), actions[:256]), dim=1)
        expected = net.mlp(sample)
        handle.remove()
        wa = layer.weight[:, dim:]
        wa.mul_(scale)
        layer.weight[:, :dim].sub_(wa @ coef.T)
        layer.bias.sub_(wa @ shift)
        torch.testing.assert_close(net.mlp(sample), expected, rtol=1e-4, atol=1e-4)

    return fold


def train_reward_function_step(
    *,
    r_net: RewardNetwork,
    r_optim: torch.optim.Optimizer,
    q_targ: nn.Module,    # <-- QFullWrapper
    v_targ: VNetwork,
    obs: ObsType,
    action: torch.Tensor,
    next_obs: ObsType,
    done_t: torch.Tensor,
    gamma: float,
    r_loss_cfg: dict,
    r_rms: RunningMeanStd,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r_loss_cfg = r_loss_cfg or {}
    r_clip = float(r_loss_cfg.get("target_clip", 1e6))
    huber_delta = float(r_loss_cfg.get("huber_delta", 1.0))
    clip_grad = float(r_loss_cfg.get("clip_grad_norm", 1.0))
    use_huber = bool(r_loss_cfg.get("use_huber", True))
    standardize = bool(r_loss_cfg.get("standardize_target", True))

    r_net.train()
    device = next(r_net.parameters()).device
    done_f = done_t.to(device=device, dtype=torch.float32).view(-1)

    with torch.no_grad():
        q_sa = q_targ(obs, action).view(-1)
        v_sp = v_targ(next_obs).view(-1)
        target_r = q_sa - float(gamma) * (1.0 - done_f) * v_sp
        if math.isfinite(r_clip):
            target_r = torch.clamp(target_r, -r_clip, r_clip)

    target_r_raw = target_r.detach()

    if standardize and (r_rms is not None):
        r_rms.update(target_r)
        mean, std = r_rms.mean, r_rms.std
        target_r = (target_r - mean) / (std + 1e-6)

    r_pred = r_net(obs, action).view(-1)
    if standardize and (r_rms is not None):
        mean, std = r_rms.mean, r_rms.std
        r_pred_std = (r_pred - mean) / (std + 1e-6)
        pred_for_loss = r_pred_std
    else:
        pred_for_loss = r_pred

    if use_huber:
        train_loss = F.smooth_l1_loss(pred_for_loss, target_r.view(-1), beta=huber_delta)
    else:
        train_loss = F.mse_loss(pred_for_loss, target_r.view(-1))

    unnorm_mse = F.mse_loss(r_pred, target_r_raw.view(-1))

    r_optim.zero_grad(set_to_none=True)
    train_loss.backward()
    if clip_grad and clip_grad > 0:
        torch.nn.utils.clip_grad_norm_(r_net.parameters(), clip_grad)
    r_optim.step()

    return train_loss.detach(), unnorm_mse.detach()


def main():
    parser = argparse.ArgumentParser("LFIRL pipeline (Qhat, initial V, b-offset, calibrated V, reward)")
    parser.add_argument(
        "--cfg",
        type=str,
        default=os.path.join("environments", "AdroitHandPen-v1.yml"),
        help="Path to environment YAML",
    )
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="Override both policy and IRL seeds")
    seeds.add_argument("--irl-seed", type=int, help="Change only the reward recovery seed, keeping policy.seed")
    parser.add_argument("--cuda-graphs", action="store_true",
                        help="Replay fixed-shape optimizer steps on CUDA, with eager partial batches")
    parser.add_argument("--quick", action="store_true",
                        help="Reduced training budget for a single-GPU diagnostic, keeping all demonstrations")
    parser.add_argument("--reference", choices=["uniform", "expert_only"],
                        help="Select reference rollouts or the released expert-only training sources")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--prepare-reference", action="store_true", help="Cache reference data and stop")
    how.add_argument("--offline-only", action="store_true", help="Require cached expert and reference archives")
    parser.add_argument("--sac", action="store_true", help="Run downstream SAC after saving (optional for classification)")
    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    if args.cuda_graphs:
        cfg.setdefault("irl", {})["cuda_graphs"] = True
    if args.quick:
        cfg["policy"].update(epochs=12, eval_interval=3, eval_episodes=0,
                             down_dims=[64, 128, 256], diffusion_step_embed_dim=128)
        cfg["irl"].update(batch_size=512, qhat_passes=12, b_passes=8,
                          initial_v_passes=12, calibrated_v_passes=12, v_passes=12, r_passes=16)
        cfg["evaluate_sac"] = False
        cfg["run_type"] = "quick_diagnostic"
        print("[Quick] Reduced policy width, epochs and IRL passes.")
    if args.seed is not None:
        cfg["policy"]["seed"] = args.seed
        cfg.setdefault("irl", {})["seed"] = args.seed
    elif args.irl_seed is not None:
        cfg.setdefault("irl", {})["seed"] = args.irl_seed
    if args.reference is not None:
        cfg.setdefault("reference", {}).update(enabled=args.reference == "uniform", algorithm="uniform")
    env_id = cfg["env_id"]
    p = cfg["policy"]
    paths = cfg["paths"]

    q_cfg = cfg.get("q_net", {})
    b_cfg = cfg.get("b_net", {})
    v_cfg = cfg.get("v_net", {})
    r_cfg = cfg.get("r_net", {})
    irl_cfg = cfg.get("irl", {})
    reference = cfg.get("reference", {})
    policy_seed = int(p["seed"])
    irl_seed = int(irl_cfg.get("seed", policy_seed))
    seed_everything(policy_seed)

    q_loss_cfg = q_cfg.get("loss", {}) if isinstance(q_cfg, dict) else {}
    b_loss_cfg = b_cfg.get("loss", {}) if isinstance(b_cfg, dict) else {}
    r_loss_cfg = r_cfg.get("loss", {}) if isinstance(r_cfg, dict) else {}

    gamma = float(irl_cfg.get("gamma", 0.99))
    ema_tau = float(irl_cfg.get("ema_tau", 1.0))
    if not 0 < ema_tau <= 1:
        raise ValueError("irl.ema_tau must be in (0, 1]")
    batch_size = int(irl_cfg.get("batch_size", p.get("batch_size", 256)))

    # stage passes (new names + backward compatible)
    qhat_passes = int(irl_cfg.get("qhat_passes", irl_cfg.get("q_passes", 1)))
    b_passes = int(irl_cfg.get("b_passes", irl_cfg.get("stage15_passes", 1)))
    v_passes = int(irl_cfg.get("v_passes", 1))
    initial_v_passes = int(irl_cfg.get("initial_v_passes", irl_cfg.get("v_init_passes", v_passes)))
    calibrated_v_passes = int(
        irl_cfg.get("calibrated_v_passes", irl_cfg.get("v_recalib_passes", v_passes))
    )
    r_passes = int(irl_cfg.get("r_passes", 1))
    enable_b_training_for_flow_matching = bool(
        irl_cfg.get("enable_b_training_for_flow_matching", True)
    )

    dp_norm_mode = str(irl_cfg.get("dp_norm_mode", "gaussian"))
    dp_norm_max = int(irl_cfg.get("dp_norm_max_samples", 200000))

    ensure_dirs(paths["pretrained_dir"], paths["expert_dir"], paths["results_dir"])

    ref_enabled = bool(reference.get("enabled", False))
    ref_seed = int(reference.get("seed", irl_seed + int(reference.get("seed_offset", 100000))))
    ref_count = int(reference.get("num_trajectories") or p["num_expert"])
    ref_path = None
    if ref_enabled:
        if reference.get("algorithm", "uniform") != "uniform":
            raise ValueError("Only the bounded uniform reference is implemented")
        print(f"[Reference] Uniform, seed={ref_seed}, episodes={ref_count}")
        ref, ref_path = reference_data(env_id, ref_count, ref_seed,
                                       os.path.join(paths["expert_dir"], "reference"),
                                       offline_only=args.offline_only)
        print(f"[Reference] {ref_path}")
    elif args.prepare_reference:
        parser.error("Reference disabled. Use --reference uniform to generate rollouts.")
    if args.prepare_reference:
        return
    if args.offline_only:
        from datasets.dataset import _safe_id_for_filename
        archive = os.path.join(paths["expert_dir"], _safe_id_for_filename(env_id) + "_trajectories.npz")
        if not os.path.isfile(archive):
            raise FileNotFoundError(f"Missing expert archive: {archive}")

    env = make_env(env_id, seed=p["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_str = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    print(f"[Setup] Env: {env_id} | Device: {dev_str}")

    start_time = time.time()

    offline = OfflineDataset(env_id, env=env, num_expert=p["num_expert"], seed=policy_seed,
                             expert_dir=paths["expert_dir"])
    if not offline.selected_episode_ids:
        raise ValueError("No expert trajectories found")
    # OfflineDataset has already narrowed its arrays to the selected training
    # episodes. Identify the complete evaluation archive before pretraining.
    expert_sha256 = expert_digest(load_expert_arrays(offline.traj_path))
    logger = Logger(env_id=env_id, results_root=paths["results_dir"])
    print(f"[Run] {logger.run_dir}")
    action_dim = offline.action_dim

    # policy obs flatten keys (for dict-obs env)
    policy_obs_keys: Optional[List[str]] = None
    if getattr(offline, "states_dict", None) is not None:
        policy_obs_keys = sorted(list(offline.states_dict.keys()))
        print(f"[Offline] dict-obs keys for policy flatten: {policy_obs_keys}")

    if hasattr(env.action_space, "low"):
        action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
        action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    else:
        # fallback for discrete (not your case)
        action_low = -np.ones((action_dim,), dtype=np.float32)
        action_high = np.ones((action_dim,), dtype=np.float32)

    policy_backend = resolve_policy_backend(p)
    skip_b_training_for_flow_matching = (
        policy_backend == "flow_matching"
        and not enable_b_training_for_flow_matching
    )
    effective_b_passes = 0 if skip_b_training_for_flow_matching else b_passes
    b_is_calibrated = effective_b_passes > 0

    if skip_b_training_for_flow_matching:
        print(
            "[Ablation] Flow Matching with b(s) alignment disabled: "
            "skip Stage2-b and fall back to Qhat-only value/reward targets."
        )
    else:
        print(
            f"[Config] b(s) alignment enabled for backend={policy_backend} "
            f"(passes={effective_b_passes})."
        )

    policy_ckpt, policy_ckpt_candidates = get_policy_checkpoint_candidates(
        env_id=env_id,
        pretrained_dir=paths["pretrained_dir"],
        policy_cfg=p,
    )
    existing_policy_ckpt = next((path for path in policy_ckpt_candidates if os.path.isfile(path)), None)
    fingerprint = policy_fingerprint(env_id, p, offline)
    if existing_policy_ckpt is not None:
        if getattr(offline, "states_dict", None) is not None:
            obs_arr = np.concatenate([offline.states_dict[k] for k in policy_obs_keys], axis=-1)
            obs_dim = int(obs_arr.shape[-1])
        else:
            obs_dim = int(offline.states.shape[-1])

        print(
            f"[Policy] backend={policy_backend} | obs_dim={obs_dim} (dict-obs concatenated)"
            if policy_obs_keys
            else f"[Policy] backend={policy_backend} | obs_dim={obs_dim}"
        )

        model = build_diffusion_policy_model(
            obs_dim=obs_dim,
            action_dim=action_dim,
            backend=policy_backend,
            device=device,
            cfg=cfg,
        )

        missing, unexpected = load_dp_with_normalizer_preload(
            dp_model=model,
            ckpt_path=existing_policy_ckpt,
            expected_fingerprint=fingerprint,
            offline=offline,
            policy_obs_keys=policy_obs_keys,
            device=device,
            mode=dp_norm_mode,
            max_samples=dp_norm_max,
        )
        print(f"[Policy] Loaded pretrained {policy_backend} policy from {existing_policy_ckpt}")
        if missing or unexpected:
            raise RuntimeError(f"Incompatible policy cache: missing={missing}, unexpected={unexpected}")
        model.eval()
    else:
        print(f"[Policy] No pretrained {policy_backend} policy found. Start pretraining...")
        model = train_diffusion_policy(env, cfg, device=device, offline=offline)
        state = model.state_dict()
        state._metadata[""]["lfirl_fingerprint"] = fingerprint
        torch.save(state, policy_ckpt + ".partial")
        os.replace(policy_ckpt + ".partial", policy_ckpt)
        print(f"[Policy] Saved pretrained {policy_backend} policy to {policy_ckpt}")
        model.eval()

    if int(p.get("eval_episodes", 0)) > 0:
        policy_eval = evaluate_policy_receding(
            model=model,
            env=env,
            episodes=p["eval_episodes"],
            obs_horizon=p["obs_horizon"],
            pred_horizon=p["pred_horizon"],
            action_horizon=p["action_horizon"],
            device=device,
            base_seed=p["seed"],
        )
        print(f"[Eval] Diffusion Policy metric={policy_eval:.3f}")

    # A cached versus freshly trained diffusion policy must not change IRL initialization.
    seed_everything(irl_seed)
    model.eval().requires_grad_(False)
    q_hat = QNetwork.build_q_from_cfg_with_env(
        cfg=q_cfg,
        env=env,
        obs_horizon=p["obs_horizon"],
        device=device,
        warmup_forward=True,
    )
    print("[Qhat] Built Qhat network.")

    b_net = VNetwork.build_v_from_cfg_with_env(
        cfg=b_cfg,
        env=env,
        obs_horizon=p["obs_horizon"],
        device=device,
        warmup_forward=True,
    )
    print("[b(s)] Built b network.")

    v_net = VNetwork.build_v_from_cfg_with_env(
        cfg=v_cfg,
        env=env,
        obs_horizon=p["obs_horizon"],
        device=device,
        warmup_forward=True,
    )
    print("[V] Built V network.")

    r_net = RewardNetwork.build_reward_from_cfg_with_env(
        cfg=r_cfg,
        env=env,
        obs_horizon=p["obs_horizon"],
        device=device,
        warmup_forward=True,
    )
    print("[R] Built reward network.")

    if getattr(offline, "states_dict", None) is not None:
        mean_d, std_d = compute_obs_stats_dict(offline.states_dict, indices=offline.train_indices)
        mean_d = {k: v.to(device) for k, v in mean_d.items()}
        std_d = {k: v.to(device) for k, v in std_d.items()}
        obs_stats = dict(mean_dict={k: v.cpu() for k, v in mean_d.items()},
                         std_dict={k: v.cpu() for k, v in std_d.items()})
        q_hat.set_obs_normalizer(mean_dict=mean_d, std_dict=std_d)
        b_net.set_obs_normalizer(mean_dict=mean_d, std_dict=std_d)
        v_net.set_obs_normalizer(mean_dict=mean_d, std_dict=std_d)
        r_net.set_obs_normalizer(mean_dict=mean_d, std_dict=std_d)
        print(f"[Norm] Dict-obs keys: {list(mean_d.keys())}")
    else:
        mean, std = compute_obs_stats_flat(offline.states, indices=offline.train_indices)
        mean, std = mean.to(device), std.to(device)
        obs_stats = dict(mean=mean.cpu(), std=std.cpu())
        q_hat.set_obs_normalizer(mean=mean, std=std)
        b_net.set_obs_normalizer(mean=mean, std=std)
        v_net.set_obs_normalizer(mean=mean, std=std)
        r_net.set_obs_normalizer(mean=mean, std=std)
        print(f"[Norm] Flat-obs: state_dim={offline.states.shape[1]}")

    q_lr = float(q_cfg.get("lr", 3e-4))
    q_wd = float(q_cfg.get("weight_decay", 0.0))
    b_lr = float(b_cfg.get("lr", 3e-4))
    b_wd = float(b_cfg.get("weight_decay", 0.0))
    v_lr = float(v_cfg.get("lr", 3e-4))
    v_wd = float(v_cfg.get("weight_decay", 0.0))
    r_lr = float(r_cfg.get("lr", 1e-4))
    r_wd = float(r_cfg.get("weight_decay", 0.0))

    fused = device.type == "cuda"
    graphs = fused and bool(irl_cfg.get("cuda_graphs", False))
    print(f"[Opt] CUDA graphs: {graphs}")
    q_optim = torch.optim.AdamW(q_hat.parameters(), lr=q_lr, weight_decay=q_wd, fused=fused, capturable=graphs)
    b_optim = torch.optim.AdamW(b_net.parameters(), lr=b_lr, weight_decay=b_wd, fused=fused, capturable=graphs)
    v_optim = torch.optim.AdamW(v_net.parameters(), lr=v_lr, weight_decay=v_wd, fused=fused, capturable=graphs)
    r_optim = torch.optim.AdamW(r_net.parameters(), lr=r_lr, weight_decay=r_wd, fused=fused, capturable=graphs)
    print("[Opt] Optimizers ready (Qhat/b/V/R).")

    # Use one contiguous buffer and disjoint index ranges for DE and DS.
    # A frozen network retains its observation statistics, unlike copying only state_dict().
    expert = expert_source(offline)
    n_expert = len(expert["actions"])
    if ref_enabled:
        source = combine(expert, ref)
    else:
        source = expert
        print("[Reference] Expert-only training sources")
    data = TransitionBuffer(source, int(p["obs_horizon"]), device)
    n_total = len(data.actions)
    use_scaling = bool(irl_cfg.get("normalize_actions", False))
    center = torch.zeros(action_dim, device=device)
    scale = torch.ones(action_dim, device=device)
    if use_scaling:
        if not (np.isfinite(action_low).all() and np.isfinite(action_high).all() and (action_high > action_low).all()):
            raise ValueError("Action normalization requires finite, non-degenerate bounds")
        center = torch.as_tensor((action_high + action_low) / 2, device=device)
        scale = torch.as_tensor((action_high - action_low) / 2, device=device)
        action_low, action_high = -np.ones_like(action_low), np.ones_like(action_high)
        v_cfg = dict(v_cfg, loss=dict(v_cfg["loss"], action_low=-1., action_high=1.))
    metadata = dict(env_id=env_id, policy_seed=policy_seed, irl_seed=irl_seed,
                    expert_archive=os.path.basename(offline.traj_path), expert_ids=list(map(int, offline.selected_episode_ids)),
                    expert_sha256=expert_sha256,
                    policy_checkpoint=os.path.basename(existing_policy_ckpt or policy_ckpt), expert_steps=n_expert,
                    reference_policy="uniform" if ref_enabled else "expert_only",
                    reference_seed=ref_seed if ref_enabled else None,
                    reference_archive=os.path.basename(ref_path) if ref_enabled else None,
                    reference_episodes=ref_count if ref_enabled else 0, reference_steps=n_total - n_expert,
                    normalize_actions=use_scaling, torch_version=str(torch.__version__),
                    numpy_version=np.__version__, gymnasium_version=gym.__version__)

    v_start = n_expert if ref_enabled else 0
    stages = [
        ("Q", qhat_passes, 0, n_expert, q_hat),
        ("V_init", initial_v_passes, v_start, n_total, v_net),
        ("b", effective_b_passes, 0, n_total, b_net),
        ("V_calibrated", calibrated_v_passes, v_start, n_total, v_net),
        ("R", r_passes, 0, n_total, r_net),
    ]
    if any(count < 0 for _, count, *_ in stages) or batch_size <= 0 or r_passes == 0:
        raise ValueError("Use nonnegative passes, at least one reward pass, and positive batch_size")
    r_rms = DeviceMoments(device) if graphs else RunningMeanStd()
    action_low = torch.as_tensor(action_low, device=device, dtype=torch.float32)
    action_high = torch.as_tensor(action_high, device=device, dtype=torch.float32)
    q_plain = QHatOnlyWrapper(q_hat)
    q_full = QFullWrapper(q_hat, b_net) if b_is_calibrated else q_plain
    losses = dict.fromkeys(("Q", "V", "b", "R"), float("nan"))
    updates = 0
    for stage, passes, start, stop, active in stages:
        if not passes:
            continue
        print(f"[Stage] {stage}: {passes} passes, {stop-start} steps per pass")
        for net in (q_hat, b_net, v_net, r_net):
            net.train(net is active).requires_grad_(net is active)
        fold_actions = None
        if stage == "R" and "expert_residual_gain" in r_cfg:
            expert_obs = (data.obs[:n_expert] if torch.is_tensor(data.obs)
                          else {k: v[:n_expert] for k, v in data.obs.items()})
            fold_actions = _condition_reward_actions(
                r_net, expert_obs, (data.actions[:n_expert] - center) / scale,
                float(r_cfg["expert_residual_gain"]))
        # Average the upstream weights used by the next stage. Copy into the
        # existing module so normalization and all non-parameter state survive.
        params = [p.detach() for p in active.parameters()]
        ema = [p.clone() for p in params] if ema_tau < 1 and stage != "R" else None

        def update_batch(ids):
            obs, nxt, raw, done, chunk = data.batch(ids, int(p["pred_horizon"]) if stage == "Q" else 0)
            act = (raw - center) / scale
            if stage == "Q":
                loss = train_qhat_LFIRL_step(
                    q_hat=q_hat, q_optim=q_optim, dp_model=model, obs=obs, action=act,
                    action_seq=chunk, action_scale=scale, action_center=center,
                    device=device, policy_obs_keys=policy_obs_keys,
                    q_loss_cfg=q_loss_cfg, action_low=action_low, action_high=action_high)
            elif stage == "b":
                loss = train_b_offset_step(
                    q_hat=q_hat, v_net=v_net, b_net=b_net, b_optim=b_optim,
                    obs=obs, action=act, next_obs=nxt, done_t=done, gamma=gamma,
                    device=device, action_dim=action_dim, action_low=action_low,
                    action_high=action_high, cfg=b_cfg, static_anchors=graphs)
            elif stage.startswith("V"):
                loss = train_v_function_step(
                    v_net=v_net, v_optim=v_optim, q_full=q_plain if stage == "V_init" else q_full,
                    obs=obs, action=act, cfg=v_cfg)
            else:
                loss, _ = train_reward_function_step(
                    r_net=r_net, r_optim=r_optim, q_targ=q_full, v_targ=v_net, obs=obs, action=act,
                    next_obs=nxt, done_t=done, gamma=gamma, r_loss_cfg=r_loss_cfg, r_rms=r_rms)
            if ema is not None:
                torch._foreach_lerp_(ema, params, ema_tau)
            return loss

        update = CudaStep(update_batch, batch_size, device) if graphs else update_batch
        for epoch in tqdm(range(passes), desc=stage, mininterval=5, disable=passes < 2):
            permutation = torch.randperm(stop - start, device=device) + start
            total_loss = torch.zeros((), dtype=torch.float64, device=device)
            for ids in permutation.split(batch_size):
                total_loss.add_(update(ids).double(), alpha=len(ids))
                updates += len(ids)
            mean_loss = total_loss.item() / (stop - start)
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f"Non-finite {stage} loss at pass {epoch+1}")
            losses[stage[0]] = mean_loss
            logger.log(updates, losses["Q"], losses["V"], losses["R"])
        del update
        if fold_actions is not None:
            fold_actions()
            print("[R] Expert action residual transform folded and verified.")
        if ema is not None:
            for param, average in zip(params, ema):
                param.copy_(average)
            if stage == "V_init":
                # Refit from the frozen initial estimate with fresh moments.
                v_optim.state.clear()
        print(f"[Stage] {stage} final loss: {losses[stage[0]]:.6g}")

    elapsed = time.time() - start_time
    action_stats = dict(center=center.cpu(), scale=scale.cpu()) if use_scaling else None
    logger.save_models(q_net=q_hat, v_net=v_net, b_net=b_net, r_net=r_net,
                       obs_stats=obs_stats, action_stats=action_stats, config=cfg, training=metadata)
    logger.finalize(elapsed)
    env.close()
    print(f"[Done] Reward: {os.path.join(logger.run_dir, 'r_net.pt')} ({elapsed:.2f}s)")
    if args.sac or cfg.get("evaluate_sac", "pusht" not in env_id.lower() and "adroithandpen" not in env_id.lower()):
        from utils.evaluation import evaluate_reward_via_sac
        if use_scaling:
            def scale_sac_action(module, inputs):
                state, action = inputs
                return state, (action - center) / scale
            r_net.register_forward_pre_hook(scale_sac_action)
        value = evaluate_reward_via_sac(
            env_id=env_id, make_env_fn=make_env, reward_net=r_net, total_timesteps=250_000,
            eval_episodes=100, seed=irl_seed, device=device.type,
            sb3_kwargs=dict(batch_size=256, learning_rate=3e-4))
        logger.log_reward(value)
    if env_id in ("gym_pusht/PushT-v0", "AdroitHandPen-v1"):
        from evaluate import main as evaluate_reward
        evaluate_reward(["--reward_path", os.path.join(logger.run_dir, "r_net.pt"),
                         "--seed", "52", "--num_traj", "200"])


if __name__ == "__main__":
    main()
