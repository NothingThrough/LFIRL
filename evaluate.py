from __future__ import annotations

import argparse
import json
import random
import re
import sys
import warnings
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml

# Project imports

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.expert_identity import expert_digest, load_expert_arrays
from utils.logger import Logger
from utils.utils import make_env
from models.r_network import RewardNetwork
from models.q_network import ObsEncoder


# Constants

TIMESTAMP_DIR_RE = re.compile(r"^\d{8}_\d{6}(?:_\d{6})?$")

# Default replay cache and noise standard deviation as a fraction of the action half-range.
REPLAY_DEFAULTS = {
    "AdroitHandPen-v1": ("pen_eval52.npz", 0.25),
    "gym_pusht/PushT-v0": ("push_eval52.npz", 0.125),
}


# Path / env helpers

def _safe_id_for_filename(s: str) -> str:
    s = str(s)
    s = re.sub(r'[<>:"/\\|?*]+', "__", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s if s else "env"


def _infer_env_tag_from_reward_path(reward_path: Union[str, Path]) -> str:
    p = Path(reward_path)
    parts = p.parts

    if len(parts) >= 3 and TIMESTAMP_DIR_RE.match(parts[-2]):
        return parts[-3]

    parent = p.parent
    if TIMESTAMP_DIR_RE.match(parent.name) and parent.parent.name:
        return parent.parent.name

    for part in reversed(parts[:-1]):
        if re.search(r"-v\d+$", part):
            return part

    if parent.name:
        return parent.name

    raise RuntimeError(f"Could not infer environment tag from reward path: {reward_path}")


def _recover_env_id_from_env_tag(env_tag: str) -> Optional[str]:
    """
    Recover a real gym env id from a run-folder tag.

    Supported:
      1) tags already using safe replacement:
         "gym_pusht__PushT-v0" -> "gym_pusht/PushT-v0"

      2) tags flattened by replacing '/' with '_' for gym_* style packages:
         "gym_pusht_PushT-v0" -> "gym_pusht/PushT-v0"
         "gym_xarm_XarmLift-v0" -> "gym_xarm/XarmLift-v0"

    Important:
      - We only apply the "_" -> "/" recovery for tags that start with "gym_"
        and match the pattern "<package>_<task-vN>".
      - This avoids breaking ids like "PointMaze_UMaze-v3".
    """
    env_tag = str(env_tag)

    if "__" in env_tag:
        return env_tag.replace("__", "/")

    m = re.match(r"^(gym_[^_]+)_(.+-v\d+)$", env_tag)
    if m is not None:
        pkg = m.group(1)
        task = m.group(2)
        return f"{pkg}/{task}"

    return None


def _find_expert_npz(reward_path, env_id, cfg):
    """Resolve the dataset from the run layout and the saved training configuration."""
    paths = cfg.get("paths", {})
    expert_dir = Path(paths.get("expert_dir", "expert_data"))
    results_dir = Path(paths.get("results_dir", "results"))
    # A copied experiment can have its own expert_data/ alongside results/.
    roots = [folder.parent for folder in reward_path.parents if folder.name == results_dir.name]
    roots.extend([Path.cwd(), PROJECT_ROOT])
    tags = (_safe_id_for_filename(env_id), env_id.replace("/", "_"))
    candidates = dict.fromkeys(root / expert_dir / f"{tag}_trajectories.npz"
                               for root in roots for tag in tags)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Missing expert archive. Tried:\n" + "\n".join(map(str, candidates)))


# Observation helpers

def _slice_obs_seq(
    obs_seq: Union[np.ndarray, Dict[str, np.ndarray]],
    lo: int,
    hi: int,
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
    if isinstance(obs_seq, dict):
        return {k: v[lo:hi] for k, v in obs_seq.items()}
    return obs_seq[lo:hi]


def _obs_to_torch(
    obs: Union[np.ndarray, Dict[str, np.ndarray]],
    device: torch.device,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    if isinstance(obs, dict):
        return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in obs.items()}
    return torch.as_tensor(obs, dtype=torch.float32, device=device)


def _window_array_repeat_first(arr: np.ndarray, horizon: int) -> np.ndarray:
    """
    Convert [T, ...] -> [T, H, ...] by using a left-padded sliding window.
    Padding repeats the first frame.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if horizon <= 1:
        return arr

    if arr.shape[0] <= 0:
        shape = (0, horizon) + arr.shape[1:]
        return np.zeros(shape, dtype=np.float32)

    T = int(arr.shape[0])
    out_shape = (T, horizon) + tuple(arr.shape[1:])
    out = np.empty(out_shape, dtype=np.float32)

    first = arr[0]
    for t in range(T):
        start = max(0, t - horizon + 1)
        chunk = arr[start:t + 1]
        pad = horizon - chunk.shape[0]
        if pad > 0:
            out[t, :pad] = first
            out[t, pad:] = chunk
        else:
            out[t] = chunk
    return out


def _window_obs_seq(
    obs_seq: Union[np.ndarray, Dict[str, np.ndarray]],
    input_mode: str,
    obs_horizon: int,
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
    if obs_horizon <= 1:
        return obs_seq

    if input_mode == "flat":
        assert isinstance(obs_seq, np.ndarray)
        return _window_array_repeat_first(obs_seq, obs_horizon)

    if input_mode == "dict":
        assert isinstance(obs_seq, dict)
        return {k: _window_array_repeat_first(v, obs_horizon) for k, v in obs_seq.items()}

    raise ValueError(f"Unknown input_mode: {input_mode}")


# Expert buffer loading

def _compute_episode_ranges(dones: np.ndarray) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    start = 0
    n = int(dones.shape[0])

    for i in range(n):
        if bool(dones[i]):
            ranges.append((start, i))
            start = i + 1

    if start < n:
        ranges.append((start, n - 1))

    return ranges


def _load_expert_buffer(npz_path: Union[str, Path]) -> Dict[str, Any]:
    data = load_expert_arrays(npz_path)
    data["episodes"] = _compute_episode_ranges(data["dones"])
    return data


def _sample_episode_ids(num_episodes: int, num_to_sample: int, rng: np.random.Generator) -> np.ndarray:
    if num_to_sample > num_episodes:
        raise ValueError(
            f"Paired evaluation needs {num_to_sample} distinct expert trajectories, "
            f"but the archive has {num_episodes}. Reduce --num_traj or use a larger archive."
        )
    return rng.choice(num_episodes, size=num_to_sample, replace=False)


# Config helpers

def _find_reward_cfg_file(reward_path: Union[str, Path]) -> Optional[Path]:
    run_dir = Path(reward_path).parent
    candidates = [
        run_dir / ".hydra" / "config.yaml",
        run_dir / ".hydra" / "config.yml",
        run_dir / "config.yaml",
        run_dir / "config.yml",
        run_dir / "cfg.yaml",
        run_dir / "cfg.yml",
        run_dir / "hparams.yaml",
        run_dir / "hparams.yml",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _load_yaml_dict(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"YAML file is not a dict: {path}")
    return data


def _find_reward_cfg_node(d: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(d, dict):
        return None

    if "r_net" in d and isinstance(d["r_net"], dict):
        return d

    direct_keys = {"state_embed_dim", "include_action", "hidden", "layers", "obs_encoder"}
    if any(k in d for k in direct_keys):
        return d

    for v in d.values():
        found = _find_reward_cfg_node(v)
        if found is not None:
            return found

    return None


def _load_cfg_hints(raw_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Load optional non-shape hints from YAML.
    Shapes are still inferred from the checkpoint.
    """
    hints: Dict[str, Any] = {
        "reward_act": "silu",
        "encoder_act": "silu",
        "reward_layernorm": None,
        "encoder_layernorm": None,
        "encoder_agg": None,
        "encoder_concat_proj_dim": None,
        "encoder_use_goal_delta": None,
    }

    cfg_node = _find_reward_cfg_node(raw_cfg)
    if cfg_node is None:
        return hints

    rcfg = cfg_node["r_net"] if ("r_net" in cfg_node and isinstance(cfg_node["r_net"], dict)) else cfg_node
    enc_cfg = rcfg.get("obs_encoder", {}) if isinstance(rcfg.get("obs_encoder", {}), dict) else {}

    if "act" in rcfg:
        hints["reward_act"] = str(rcfg["act"])
    if "layernorm" in rcfg:
        hints["reward_layernorm"] = bool(rcfg["layernorm"])

    if "act" in enc_cfg:
        hints["encoder_act"] = str(enc_cfg["act"])
    if "layernorm" in enc_cfg:
        hints["encoder_layernorm"] = bool(enc_cfg["layernorm"])
    if "agg" in enc_cfg:
        hints["encoder_agg"] = str(enc_cfg["agg"]).lower()
    if "concat_proj_dim" in enc_cfg:
        hints["encoder_concat_proj_dim"] = int(enc_cfg["concat_proj_dim"])
    if "use_goal_delta" in enc_cfg:
        hints["encoder_use_goal_delta"] = bool(enc_cfg["use_goal_delta"])

    return hints


# State_dict parsing / reconstruction

def _load_torch_object(path: Union[str, Path], device: torch.device):
    path = str(path)
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _strip_common_prefix_from_state_dict(sd: Mapping[str, torch.Tensor]) -> "OrderedDict[str, torch.Tensor]":
    sd = OrderedDict(sd)

    candidate_prefixes = [
        "",
        "module.",
        "model.",
        "r_net.",
        "reward_network.",
        "net.",
    ]

    best_sd = sd
    best_score = -1

    for prefix in candidate_prefixes:
        if prefix == "":
            trial = sd
        else:
            if not any(k.startswith(prefix) for k in sd.keys()):
                continue
            trial = OrderedDict()
            for k, v in sd.items():
                if k.startswith(prefix):
                    trial[k[len(prefix):]] = v
                else:
                    trial[k] = v

        score = sum(
            1
            for k in trial.keys()
            if k.startswith("mlp.") or k.startswith("obs_encoder.")
        )
        if score > best_score:
            best_score = score
            best_sd = trial

    return best_sd


def _extract_state_dict_from_checkpoint_obj(obj: Any) -> Optional["OrderedDict[str, torch.Tensor]"]:
    if isinstance(obj, nn.Module):
        return None

    if isinstance(obj, Mapping):
        tensor_values = sum(isinstance(v, torch.Tensor) for v in obj.values())
        if len(obj) > 0 and tensor_values > 0:
            return _strip_common_prefix_from_state_dict(obj)

        for key in ("state_dict", "model_state_dict", "r_net_state_dict"):
            if key in obj and isinstance(obj[key], Mapping):
                return _strip_common_prefix_from_state_dict(obj[key])

    return None


def _parse_top_level_reward_head(sd: Mapping[str, torch.Tensor], action_dim_from_data: int) -> List[Dict[str, Any]]:
    """
    Infer RewardNetwork MLP structure from mlp.* weights.
    Returns candidate constructor configs, trying include_action=True first.
    """
    linear_items: List[Tuple[int, torch.Tensor]] = []
    layernorm_found = False

    for k, v in sd.items():
        m = re.match(r"^mlp\.(\d+)\.weight$", k)
        if m is None:
            continue
        idx = int(m.group(1))
        if v.ndim == 2:
            linear_items.append((idx, v))
        elif v.ndim == 1:
            layernorm_found = True

    linear_items.sort(key=lambda x: x[0])

    if len(linear_items) == 0:
        raise RuntimeError("Could not infer reward head: no mlp.*.weight found.")

    linear_weights = [w for _, w in linear_items]
    first_linear = linear_weights[0]

    mlp_input_dim = int(first_linear.shape[1])
    hidden_dim = int(first_linear.shape[0]) if len(linear_weights) > 1 else 256
    num_linear_layers = int(len(linear_weights))

    candidates: List[Dict[str, Any]] = []

    if mlp_input_dim > action_dim_from_data:
        candidates.append(
            dict(
                include_action=True,
                action_dim=action_dim_from_data,
                state_embed_dim=mlp_input_dim - action_dim_from_data,
                hidden=hidden_dim,
                layers=num_linear_layers,
                layernorm=layernorm_found,
            )
        )

    candidates.append(
        dict(
            include_action=False,
            action_dim=0,
            state_embed_dim=mlp_input_dim,
            hidden=hidden_dim,
            layers=num_linear_layers,
            layernorm=layernorm_found,
        )
    )

    return candidates


def _collect_smallest_linear_weight_dims(sd: Mapping[str, torch.Tensor], prefix_regex: str) -> Optional[Tuple[int, int]]:
    """
    Return (out_dim, in_dim) for the smallest-index 2D weight matched by prefix_regex.
    """
    best_idx: Optional[int] = None
    best_shape: Optional[Tuple[int, int]] = None

    for k, v in sd.items():
        m = re.match(prefix_regex, k)
        if m is None:
            continue
        idx = int(m.group(1))
        if v.ndim != 2:
            continue
        if best_idx is None or idx < best_idx:
            best_idx = idx
            best_shape = (int(v.shape[0]), int(v.shape[1]))

    return best_shape


def _count_linear_layers_under(sd: Mapping[str, torch.Tensor], prefix_regex: str) -> int:
    count = 0
    for k, v in sd.items():
        m = re.match(prefix_regex, k)
        if m is None:
            continue
        if v.ndim == 2:
            count += 1
    return count


def _has_layernorm_weights_under(sd: Mapping[str, torch.Tensor], prefix_regex: str) -> bool:
    for k, v in sd.items():
        m = re.match(prefix_regex, k)
        if m is None:
            continue
        if v.ndim == 1 and k.endswith(".weight"):
            return True
    return False


def _infer_obs_encoder_meta(sd: Mapping[str, torch.Tensor], expert_buf: Dict[str, Any]) -> Dict[str, Any]:
    """
    Infer:
      - input_mode: "dict" or "flat"
      - obs_horizon
      - per-key / flat encoder layer widths
      - use_goal_delta
      - agg mode (best-effort)
    """
    states = expert_buf["states"]
    states_dict = expert_buf.get("states_dict", None)

    per_key_first_dims: Dict[str, Tuple[int, int]] = {}
    per_key_linear_counts: Dict[str, int] = {}
    per_key_layernorm: Dict[str, bool] = {}

    key_set = set()
    for k in sd.keys():
        m = re.match(r"^obs_encoder\._per_key_mlps\.([^\.]+)\.net\.(\d+)\.weight$", k)
        if m is not None:
            key_set.add(str(m.group(1)))

    for key_name in sorted(key_set):
        shape = _collect_smallest_linear_weight_dims(
            sd, rf"^obs_encoder\._per_key_mlps\.{re.escape(key_name)}\.net\.(\d+)\.weight$"
        )
        if shape is not None:
            per_key_first_dims[key_name] = shape

        per_key_linear_counts[key_name] = _count_linear_layers_under(
            sd, rf"^obs_encoder\._per_key_mlps\.{re.escape(key_name)}\.net\.(\d+)\.weight$"
        )
        per_key_layernorm[key_name] = _has_layernorm_weights_under(
            sd, rf"^obs_encoder\._per_key_mlps\.{re.escape(key_name)}\.net\.(\d+)\.weight$"
        )

    if len(per_key_first_dims) > 0:
        raw_states_dict = states_dict
        if raw_states_dict is None:
            raise RuntimeError(
                "Checkpoint indicates a dict/per-key obs encoder, but expert npz has no states_dict."
            )

        horizon_candidates: List[int] = []
        for key_name, (_out_dim, in_dim_total) in per_key_first_dims.items():
            if key_name not in raw_states_dict:
                continue
            raw_dim = int(raw_states_dict[key_name].shape[1])
            if raw_dim <= 0:
                continue
            if in_dim_total % raw_dim != 0:
                raise RuntimeError(
                    f"Cannot infer obs_horizon for key '{key_name}': "
                    f"checkpoint expects input dim {in_dim_total}, raw expert dim is {raw_dim}."
                )
            horizon_candidates.append(in_dim_total // raw_dim)

        if len(horizon_candidates) == 0:
            obs_horizon = 1
        else:
            first_h = int(horizon_candidates[0])
            if any(int(h) != first_h for h in horizon_candidates):
                raise RuntimeError(
                    f"Inconsistent inferred obs_horizon from per-key encoder: {horizon_candidates}"
                )
            obs_horizon = first_h

        sample_key = sorted(per_key_first_dims.keys())[0]
        per_key_hidden = int(per_key_first_dims[sample_key][0])
        per_key_layers = int(per_key_linear_counts[sample_key])
        encoder_layernorm = bool(per_key_layernorm[sample_key])

        use_goal_delta = "goal_delta" in per_key_first_dims

        agg = "sum"
        concat_proj_dim = None
        for k, v in sd.items():
            if "concat_proj" in k and k.endswith(".weight") and v.ndim == 2:
                agg = "concat"
                concat_proj_dim = int(v.shape[0])
                break

        return {
            "input_mode": "dict",
            "obs_horizon": int(obs_horizon),
            "encoder_kind": "dict",
            "per_key_hidden": per_key_hidden,
            "per_key_layers": per_key_layers,
            "encoder_layernorm": encoder_layernorm,
            "use_goal_delta": use_goal_delta,
            "agg": agg,
            "concat_proj_dim": concat_proj_dim,
        }

    flat_shape = _collect_smallest_linear_weight_dims(
        sd, r"^obs_encoder\._flat_mlp\.net\.(\d+)\.weight$"
    )
    if flat_shape is not None:
        flat_hidden, flat_in_total = flat_shape
        raw_dim = int(states.shape[1])
        if raw_dim <= 0:
            obs_horizon = 1
        else:
            if flat_in_total % raw_dim != 0:
                raise RuntimeError(
                    f"Cannot infer obs_horizon for flat encoder: "
                    f"checkpoint expects input dim {flat_in_total}, raw expert dim is {raw_dim}."
                )
            obs_horizon = flat_in_total // raw_dim

        flat_layers = _count_linear_layers_under(sd, r"^obs_encoder\._flat_mlp\.net\.(\d+)\.weight$")
        encoder_layernorm = _has_layernorm_weights_under(sd, r"^obs_encoder\._flat_mlp\.net\.(\d+)\.weight$")

        return {
            "input_mode": "flat",
            "obs_horizon": int(obs_horizon),
            "encoder_kind": "flat",
            "per_key_hidden": int(flat_hidden),
            "per_key_layers": int(flat_layers),
            "encoder_layernorm": bool(encoder_layernorm),
            "use_goal_delta": False,
            "agg": "sum",
            "concat_proj_dim": None,
        }

    return {
        "input_mode": "flat",
        "obs_horizon": 1,
        "encoder_kind": "flat",
        "per_key_hidden": 256,
        "per_key_layers": 2,
        "encoder_layernorm": False,
        "use_goal_delta": False,
        "agg": "sum",
        "concat_proj_dim": None,
    }


def _build_example_obs_from_expert_buf(
    expert_buf: Dict[str, Any],
    input_mode: str,
    obs_horizon: int,
    device: torch.device,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Build a shape-correct example obs so lazy encoder modules are materialized correctly.
    """
    if input_mode == "dict":
        states_dict = expert_buf.get("states_dict", None)
        if states_dict is None:
            raise RuntimeError("Need dict expert data to build dict example obs.")

        out: Dict[str, torch.Tensor] = {}
        for k, v in states_dict.items():
            base = np.asarray(v[:1], dtype=np.float32)
            if obs_horizon > 1:
                rep = np.repeat(base[:, None, :], repeats=obs_horizon, axis=1)
                out[k] = torch.as_tensor(rep, dtype=torch.float32, device=device)
            else:
                out[k] = torch.as_tensor(base, dtype=torch.float32, device=device)
        return out

    if input_mode == "flat":
        base = np.asarray(expert_buf["states"][:1], dtype=np.float32)
        if obs_horizon > 1:
            rep = np.repeat(base[:, None, :], repeats=obs_horizon, axis=1)
            return torch.as_tensor(rep, dtype=torch.float32, device=device)
        return torch.as_tensor(base, dtype=torch.float32, device=device)

    raise ValueError(f"Unknown input_mode: {input_mode}")


def _warmup_reward_model(
    model: nn.Module,
    example_obs: Union[torch.Tensor, Dict[str, torch.Tensor]],
    action_dim: int,
    device: torch.device,
) -> None:
    include_action = bool(getattr(model, "include_action", True))
    model.eval()
    with torch.no_grad():
        if isinstance(example_obs, dict):
            batch_size = next(iter(example_obs.values())).shape[0]
            dummy_obs = {k: torch.zeros_like(v, device=device) for k, v in example_obs.items()}
        else:
            batch_size = example_obs.shape[0]
            dummy_obs = torch.zeros_like(example_obs, device=device)

        if include_action:
            dummy_act = torch.zeros((batch_size, action_dim), dtype=torch.float32, device=device)
        else:
            dummy_act = None

        _ = model(dummy_obs, dummy_act)


def _try_build_reward_from_state_dict(
    sd: Mapping[str, torch.Tensor],
    expert_buf: Dict[str, Any],
    device: torch.device,
    cfg_hints: Dict[str, Any],
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Reconstruct the reward network directly from state_dict shapes.
    """
    action_dim_from_data = int(expert_buf["actions"].shape[1])

    reward_head_candidates = _parse_top_level_reward_head(sd, action_dim_from_data=action_dim_from_data)
    encoder_meta = _infer_obs_encoder_meta(sd, expert_buf=expert_buf)

    build_errors: List[str] = []

    for cand in reward_head_candidates:
        try:
            state_embed_dim = int(cand["state_embed_dim"])
            include_action = bool(cand["include_action"])
            action_dim = int(cand["action_dim"])

            reward_act = str(cfg_hints.get("reward_act", "silu"))
            reward_layernorm = (
                bool(cfg_hints["reward_layernorm"])
                if cfg_hints.get("reward_layernorm", None) is not None
                else bool(cand["layernorm"])
            )

            encoder_act = str(cfg_hints.get("encoder_act", "silu"))
            encoder_layernorm = (
                bool(cfg_hints["encoder_layernorm"])
                if cfg_hints.get("encoder_layernorm", None) is not None
                else bool(encoder_meta["encoder_layernorm"])
            )
            encoder_agg = (
                str(cfg_hints["encoder_agg"]).lower()
                if cfg_hints.get("encoder_agg", None) is not None
                else str(encoder_meta["agg"])
            )
            encoder_use_goal_delta = (
                bool(cfg_hints["encoder_use_goal_delta"])
                if cfg_hints.get("encoder_use_goal_delta", None) is not None
                else bool(encoder_meta["use_goal_delta"])
            )
            encoder_concat_proj_dim = (
                int(cfg_hints["encoder_concat_proj_dim"])
                if cfg_hints.get("encoder_concat_proj_dim", None) is not None
                else (
                    int(encoder_meta["concat_proj_dim"])
                    if encoder_meta["concat_proj_dim"] is not None
                    else state_embed_dim
                )
            )

            obs_encoder = ObsEncoder(
                out_dim=state_embed_dim,
                per_key_hidden=int(encoder_meta["per_key_hidden"]),
                per_key_layers=int(encoder_meta["per_key_layers"]),
                agg=encoder_agg,
                concat_proj_dim=encoder_concat_proj_dim,
                act=encoder_act,
                layernorm=encoder_layernorm,
                use_goal_delta=encoder_use_goal_delta,
            )

            model = RewardNetwork(
                state_embed_dim=state_embed_dim,
                include_action=include_action,
                action_dim=action_dim,
                hidden=int(cand["hidden"]),
                layers=int(cand["layers"]),
                act=reward_act,
                layernorm=reward_layernorm,
                obs_encoder=obs_encoder,
            ).to(device)

            example_obs = _build_example_obs_from_expert_buf(
                expert_buf=expert_buf,
                input_mode=str(encoder_meta["input_mode"]),
                obs_horizon=int(encoder_meta["obs_horizon"]),
                device=device,
            )
            _warmup_reward_model(model, example_obs=example_obs, action_dim=action_dim_from_data, device=device)

            model.load_state_dict(sd, strict=True)
            model.eval()

            runtime_meta = {
                "input_mode": str(encoder_meta["input_mode"]),
                "obs_horizon": int(encoder_meta["obs_horizon"]),
            }
            return model, runtime_meta

        except Exception as e:
            build_errors.append(
                f"[candidate={cand} | encoder_meta={encoder_meta}] {type(e).__name__}: {e}"
            )

    raise RuntimeError(
        "Failed to reconstruct RewardNetwork from state_dict.\n"
        "Collected errors:\n  - " + "\n  - ".join(build_errors)
    )


def _load_reward_model(obj, device, expert_buf, cfg):
    """Restore the reward network from a module or a state dictionary."""
    cfg_hints = _load_cfg_hints(cfg)

    if isinstance(obj, nn.Module):
        model = obj.to(device)
        model.eval()

        sd = _strip_common_prefix_from_state_dict(model.state_dict())
        encoder_meta = _infer_obs_encoder_meta(sd, expert_buf=expert_buf)
        runtime_meta = {
            "input_mode": str(encoder_meta["input_mode"]),
            "obs_horizon": int(encoder_meta["obs_horizon"]),
        }
        return model, runtime_meta

    sd = _extract_state_dict_from_checkpoint_obj(obj)
    if sd is None:
        raise RuntimeError(
            "Unsupported checkpoint format. Expected either:\n"
            "  1) a full nn.Module saved by torch.save(model, ...), or\n"
            "  2) a state_dict (possibly wrapped in a checkpoint dict)."
        )

    model, runtime_meta = _try_build_reward_from_state_dict(
        sd=sd,
        expert_buf=expert_buf,
        device=device,
        cfg_hints=cfg_hints,
    )
    return model, runtime_meta


# Scoring

def _restore_preprocessing(model, reward_path, expert_buf, input_mode, device, cfg, embedded):
    """Restore the training transforms once. Never estimate them from test data."""
    folder = Path(reward_path).parent
    obs_path = folder / "obs_normalizer.pt"
    act_path = folder / "action_normalizer.pt"
    meta_path = folder / "training.json"
    if embedded:
        stats = embedded["obs"]
        action = embedded["action"]
        use_actions = embedded["training"]["normalize_actions"]
        source = "r_net.pt"
    else:
        meta = json.loads(meta_path.read_text(encoding="utf8")) if meta_path.is_file() else {}
        use_actions = meta.get("normalize_actions", cfg.get("irl", {}).get("normalize_actions", act_path.is_file()))
        stats = torch.load(obs_path, map_location=device, weights_only=True) if obs_path.is_file() else None
        action = torch.load(act_path, map_location=device, weights_only=True) if use_actions and act_path.is_file() else None
        source = obs_path.name

    def check_pair(mean, std, dim, label):
        if (mean.shape != std.shape or mean.numel() != dim or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or not (std > 0).all()):
            raise ValueError(f"Invalid {label} statistics, expected {dim} finite values and positive scales")

    if stats is not None:
        if input_mode == "flat":
            check_pair(stats["mean"], stats["std"], expert_buf["states"].shape[-1], "observation")
        else:
            for key, values in expert_buf["states_dict"].items():
                check_pair(stats["mean_dict"][key], stats["std_dict"][key], values.shape[-1], key)
        model.set_obs_normalizer(**stats)
    elif getattr(model, "_flat_mean", None) is not None or getattr(model, "_mean_dict", None):
        source = "embedded in model"
    elif not embedded and not meta_path.is_file() and not use_actions:
        # The original release saved only the weights and scored raw inputs.
        warnings.warn("Legacy checkpoint has no observation statistics. Using raw observations "
                      "as in the original evaluator.", RuntimeWarning)
        source = "raw observations (legacy checkpoint)"
    else:
        raise FileNotFoundError(f"Missing training statistics. Keep {obs_path.name} next to r_net.pt.")

    if not use_actions:
        return source, None
    if action is None:
        raise FileNotFoundError("Missing action normalization statistics for this reward network.")
    center, scale = action["center"], action["scale"]
    check_pair(center, scale, expert_buf["actions"].shape[-1], "action")
    return source, (center.reshape(-1), scale.reshape(-1))


def _score_trajectory(
    model: nn.Module,
    raw_obs_seq: Union[np.ndarray, Dict[str, np.ndarray]],
    act_seq: np.ndarray,
    device: torch.device,
    input_mode: str,
    obs_horizon: int,
    batch_size: int = 4096,
    action_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> float:
    """
    Sum learned rewards over one trajectory.
    Handles sliding-window obs if obs_horizon > 1.
    """
    num_steps = int(act_seq.shape[0])
    if num_steps <= 0:
        return 0.0

    obs_seq = _window_obs_seq(raw_obs_seq, input_mode=input_mode, obs_horizon=obs_horizon)
    include_action = bool(getattr(model, "include_action", True))
    total = 0.0

    with torch.no_grad():
        for lo in range(0, num_steps, batch_size):
            hi = min(lo + batch_size, num_steps)

            obs_b = _slice_obs_seq(obs_seq, lo, hi)
            obs_t = _obs_to_torch(obs_b, device)

            if include_action:
                act_t = torch.as_tensor(act_seq[lo:hi], dtype=torch.float32, device=device)
                if action_stats is not None:
                    center, scale = action_stats
                    act_t = (act_t - center) / scale
            else:
                act_t = None

            r = model(obs_t, act_t)
            total += float(r.sum().item())

    if not np.isfinite(total):
        raise ValueError("Non-finite trajectory reward")
    return total


# Paired action perturbations for Push-T and Pen

def _reset_expert(env, episode_id, h5, states, actions):
    i = int(episode_id)
    if h5 is None:
        # The original Push-T collection used RandomState(i). Its recorded block
        # position already includes Pymunk's center-of-gravity rotation offset.
        # Recreate the *pre-rotation* double-precision pose, then check frame 0.
        rng = np.random.RandomState(i)
        pose = np.r_[rng.randint(50, 450, 2), rng.randint(100, 400, 2),
                     rng.randn() * 2 * np.pi - np.pi]
        obs, _ = env.reset(seed=i, options={"reset_to_state": pose})
    else:
        group = h5[f"episode_{i}"]
        if not np.array_equal(group["actions"][:].astype(np.float32), actions):
            raise ValueError(f"Pen HDF5 action order mismatch at episode {i}")
        state = {key: np.asarray(group.attrs["options/initial_state_dict/" + key], np.float64)
                 for key in ("qpos", "qvel", "desired_orien")}
        obs, _ = env.reset(seed=int(group.attrs["seed"]), options={"initial_state_dict": state})
    if not np.allclose(obs, states[0], atol=5e-5, rtol=0):
        raise ValueError(f"Cannot reproduce initial state of episode {i}. Check data order and environment.")
    return obs


def _replay_expert(env, h5, i, states, actions, fraction, seed):
    obs = _reset_expert(env, i, h5, states, actions)
    # Preserve the released per-episode noise sequence.
    rng = np.random.default_rng([seed, int(i), 0, 719])
    low, high = env.action_space.low, env.action_space.high
    noise = rng.standard_normal(actions.shape) * (fraction * (high - low) / 2)
    controls = np.clip(actions + noise, low, high).astype(np.float32)
    observations = np.empty_like(states)
    for t, action in enumerate(controls):
        observations[t] = obs
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return observations[:t + 1], controls[:t + 1]
    return observations, controls


def _noisy_pairs(env, data, ids, seed, expert_dir):
    """Match each expert trajectory with one noisy replay from its initial state."""
    env_id = env.spec.id
    cache_name, fraction = REPLAY_DEFAULTS[env_id]
    cache = expert_dir / cache_name
    if not data["dones"][-1]:
        raise ValueError("Paired evaluation requires complete expert episodes.")
    if seed == 52 and len(ids) == 200 and cache.is_file():
        pairs, meta = _load_pairs(cache, env, data, ids, seed)
        if meta["noise_fraction"] != fraction:
            raise ValueError(f"Noise fraction in {cache} does not match the evaluation protocol.")
        return pairs

    with ExitStack() as stack:
        h5 = None
        if env_id == "AdroitHandPen-v1":
            import h5py
            hdf5 = next((d / "main_data.hdf5" for d in (expert_dir, expert_dir.parent)
                         if (d / "main_data.hdf5").is_file()), None)
            if hdf5 is None:
                raise FileNotFoundError(
                    f"Place the original Pen main_data.hdf5 in {expert_dir} to replay expert actions. "
                    f"For seed 52 and 200 pairs, a matching {cache_name} also works."
                )
            h5 = stack.enter_context(h5py.File(hdf5, "r"))

        pairs = []
        for j, i in enumerate(ids, 1):
            start, end = data["episodes"][int(i)]
            sl = slice(start, end + 1)
            pairs.append(_replay_expert(env, h5, i, data["states"][sl], data["actions"][sl], fraction, seed))
            if j % 25 == 0:
                print(f"{env_id} {j}/{len(ids)}", flush=True)
    return pairs


def _load_pairs(path, env, data, ids, seed):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        ends, states, actions = f["ends"], f["states"], f["actions"]
        if (meta["version"] != 1 or meta["env_id"] != env.spec.id or meta["seed"] != seed
                or meta["num_traj"] != len(ids) or not np.array_equal(ids, f["ids"])
                or meta["expert_sha256"] != expert_digest(data)
                or set(meta["calibration_ids"]).intersection(ids)):
            raise ValueError("Noisy rollouts do not match the expert archive, split, seed, or environment")
    lens = np.diff(np.r_[0, ends])
    if (ends.shape != (len(ids),) or ends.dtype.kind not in "iu" or (lens <= 0).any()
            or states.shape != (ends[-1], data["states"].shape[-1])
            or actions.shape != (ends[-1], data["actions"].shape[-1])
            or not np.isfinite(states).all() or not np.isfinite(actions).all()
            or (actions < env.action_space.low).any() or (actions > env.action_space.high).any()):
        raise ValueError("Invalid noisy rollout arrays")
    pairs = []
    for i, start, end in zip(ids, np.r_[0, ends[:-1]], ends):
        s, e = data["episodes"][int(i)]
        if end - start > e - s + 1 or not np.allclose(states[start], data["states"][s], atol=5e-5, rtol=0):
            raise ValueError(f"Invalid horizon or initial state for episode {i}")
        pairs.append((states[start:end], actions[start:end]))
    return pairs, meta


# Main

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Rank expert trajectories and their noisy replays using a learned reward network.",
        allow_abbrev=False,
    )
    parser.add_argument("--reward_path", type=Path, required=True, help="Path to the trained r_net.pt.")
    parser.add_argument("--seed", type=int, default=52, help="Evaluation seed (default: 52).")
    parser.add_argument("--num_traj", type=int, default=200, help="Number of trajectory pairs (default: 200).")
    args = parser.parse_args(argv)
    if args.num_traj < 1:
        parser.error("--num_traj must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reward_path = args.reward_path
    if not reward_path.is_file():
        raise FileNotFoundError(f"Reward checkpoint not found: {reward_path}")

    obj = _load_torch_object(reward_path, device=device)
    embedded = getattr(obj, "_metadata", {}).get("", {}).get("lfirl", {})
    cfg = embedded.get("config", {})
    if not cfg:
        cfg_file = _find_reward_cfg_file(reward_path)
        cfg = _load_yaml_dict(cfg_file) if cfg_file else {}
    env_tag = _infer_env_tag_from_reward_path(Path.cwd() / reward_path)
    env_id = (embedded.get("training", {}).get("env_id") or cfg.get("env_id")
              or _recover_env_id_from_env_tag(env_tag) or env_tag)
    if env_id not in REPLAY_DEFAULTS:
        parser.error("Trajectory classification supports Push-T and Adroit Hand Pen. "
                     "PointMaze and Franka Kitchen use SAC evaluation in train_lfirl.py.")
    expert_npz = _find_expert_npz(reward_path, env_id, cfg)
    expert_buf = _load_expert_buffer(expert_npz)

    episodes: List[Tuple[int, int]] = expert_buf["episodes"]
    num_expert_available = len(episodes)
    if num_expert_available <= 0:
        raise RuntimeError("The expert trajectory archive contains no episodes.")

    model, runtime_meta = _load_reward_model(obj, device, expert_buf, cfg)
    input_mode = str(runtime_meta["input_mode"])
    obs_horizon = int(runtime_meta["obs_horizon"])
    if input_mode != "flat":
        raise ValueError("Noisy expert replay requires flat observations.")
    obs_source, action_stats = _restore_preprocessing(
        model, reward_path, expert_buf, input_mode, device, cfg, embedded
    )

    rng = np.random.default_rng(args.seed)
    chosen_ep_ids = _sample_episode_ids(num_expert_available, args.num_traj, rng=rng)
    env = make_env(env_id)
    try:
        pairs = _noisy_pairs(env, expert_buf, chosen_ep_ids, args.seed, expert_npz.parent)
    finally:
        env.close()

    def score(states, actions):
        return _score_trajectory(
            model, states, actions, device, input_mode, obs_horizon,
            action_stats=action_stats,
        )

    expert_scores, expert_lengths = [], []
    generated_scores, generated_lengths = [], []
    for ep_id, (noisy_states, noisy_actions) in zip(chosen_ep_ids, pairs):
        start, end = episodes[int(ep_id)]
        sl = slice(start, end + 1)
        expert_scores.append(score(expert_buf["states"][sl], expert_buf["actions"][sl]))
        expert_lengths.append(end - start + 1)
        generated_scores.append(score(noisy_states, noisy_actions))
        generated_lengths.append(len(noisy_actions))

    shortened = sum(a != b for a, b in zip(expert_lengths, generated_lengths))
    if shortened:
        print(f"Noisy trajectories ending before the full expert horizon: {shortened}")

    k = int(args.num_traj)
    scores = np.asarray(expert_scores + generated_scores, dtype=np.float64)
    gt = np.asarray([1] * k + [0] * k, dtype=np.int64)

    order = np.argsort(-scores, kind="mergesort")
    cutoff_gap = scores[order[k - 1]] - scores[order[k]]
    if cutoff_gap == 0:
        # Experts are listed first. Resolve ties without using that label order.
        tied = np.flatnonzero(scores[order] == scores[order[k]])
        order[tied] = np.random.default_rng(args.seed).permutation(order[tied])
        print(f"Cutoff tie among {len(tied)} trajectories, resolved using seed {args.seed}.")
    pred = np.zeros_like(gt)
    pred[order[:k]] = 1

    overlap_rate = float((pred == gt).mean())

    tp = int(((pred == 1) & (gt == 1)).sum())
    tn = int(((pred == 0) & (gt == 0)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())

    print("=" * 80)
    print("Reward ranking evaluation")
    print("=" * 80)
    print(f"Reward checkpoint : {reward_path}")
    print(f"Inferred env tag  : {env_tag}")
    print(f"Resolved env id   : {env_id}")
    print(f"Expert npz        : {expert_npz}")
    print(f"Device            : {device}")
    print(f"Model input mode  : {input_mode}")
    print(f"Obs horizon       : {obs_horizon}")
    print(f"Obs normalization : {obs_source}")
    print(f"Action normalized : {action_stats is not None}")
    print("Comparison        : noisy_expert")
    print(f"Expert available  : {num_expert_available}")
    print(f"Expert sampled    : {k}")
    print(f"Generated sampled : {k}")
    print("-" * 80)
    print(f"Expert length mean: {np.mean(expert_lengths):.6f}")
    print(f"Gen length mean   : {np.mean(generated_lengths):.6f}")
    print(f"Length aligned    : {not shortened}")
    print("-" * 80)
    print(f"Expert score mean : {np.mean(expert_scores):.6f}")
    print(f"Expert score std  : {np.std(expert_scores):.6f}")
    print(f"Gen score mean    : {np.mean(generated_scores):.6f}")
    print(f"Gen score std     : {np.std(generated_scores):.6f}")
    print(f"Expert min - generated max: {min(expert_scores) - max(generated_scores):.9g}")
    print(f"Cutoff gap        : {cutoff_gap:.9g}")
    print("-" * 80)
    print(f"TP                : {tp}")
    print(f"TN                : {tn}")
    print(f"FP                : {fp}")
    print(f"FN                : {fn}")
    print(f"Overlap rate      : {overlap_rate:.6f}  ({overlap_rate * 100.0:.2f}%)")
    print("=" * 80)
    Logger.record_accuracy(reward_path.parent / "results.csv", overlap_rate * 100.0)


if __name__ == "__main__":
    main()
