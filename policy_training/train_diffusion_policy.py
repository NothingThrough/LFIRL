import os
import hashlib
import json

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from models.diffusion_model import DiffusionPolicyTimeseries, FlowMatchingPolicyTimeseries
from datasets.dataset import OfflineDataset
from datasets.dataset_seq import SequenceDataset
from utils.cuda_step import CudaStep
from utils.utils import (
    to_device_obs,
    evaluate_policy_receding,
)


def sanitize_env_id(env_id: str) -> str:
    return env_id.replace("/", "_").replace(":", "_")


def resolve_policy_backend(policy_cfg):
    backend = str(policy_cfg.get("diffusion_model", "ddpm")).strip().lower().replace("-", "_")
    aliases = {
        "ddpm": "ddpm",
        "flow": "flow_matching",
        "flowmatch": "flow_matching",
        "flow_matching": "flow_matching",
    }
    backend = aliases.get(backend, backend)
    if backend not in {"ddpm", "flow_matching"}:
        raise ValueError(
            f"Unsupported policy.diffusion_model='{backend}'. "
            "Expected one of: ddpm, flow_matching."
        )
    return backend


def build_diffusion_policy_model(
    *,
    obs_dim,
    action_dim,
    device,
    cfg=None,
    backend=None,
    **model_kwargs,
):
    common_kwargs = dict(
        obs_dim=obs_dim,
        action_dim=action_dim,
    )

    if cfg is not None:
        p = cfg["policy"]
        if backend is None:
            backend = resolve_policy_backend(p)
        common_kwargs.update(
            dict(
                horizon=int(p["pred_horizon"]),
                n_obs_steps=int(p["obs_horizon"]),
                n_action_steps=int(p["pred_horizon"]),
                num_train_timesteps=int(p["timesteps"]),
                num_inference_steps=int(p["ddim_steps"]),
                down_dims=tuple(int(x) for x in p.get("down_dims", (256, 512, 1024))),
                diffusion_step_embed_dim=int(p.get("diffusion_step_embed_dim", 256)),
                n_groups=int(p.get("n_groups", 8)),
                obs_as_local_cond=False,
                obs_as_global_cond=True,
                pred_action_steps_only=True,
            )
        )

    common_kwargs.update(model_kwargs)

    if backend is None:
        raise ValueError("build_diffusion_policy_model requires either cfg or backend.")

    model_cls = DiffusionPolicyTimeseries if backend == "ddpm" else FlowMatchingPolicyTimeseries
    return model_cls(**common_kwargs).to(device)


def get_policy_checkpoint_candidates(env_id, pretrained_dir, policy_cfg):
    env_tag = sanitize_env_id(env_id)
    backend = resolve_policy_backend(policy_cfg)

    preferred = os.path.join(pretrained_dir, f"{env_tag}_{backend}_policy.pt")
    candidates = [preferred]

    if backend == "ddpm":
        legacy = os.path.join(pretrained_dir, f"{env_tag}_policy.pt")
        if legacy not in candidates:
            candidates.append(legacy)

    return preferred, candidates


def policy_fingerprint(env_id, policy_cfg, offline):
    """Keep training provenance inside new checkpoints, out of filenames."""
    # Hash the selected demonstrations, including their ordering and boundaries.
    # A path or episode count alone cannot distinguish different materializations.
    digest = hashlib.sha256(json.dumps(
        [env_id, "obs_t_action_t_v1", policy_cfg], sort_keys=True, allow_nan=False
    ).encode("utf-8"))

    def add_array(name, value):
        arr = np.ascontiguousarray(value)
        digest.update(json.dumps([name, arr.dtype.str, arr.shape]).encode("utf-8"))
        digest.update(memoryview(arr).cast("B"))

    if getattr(offline, "states_dict", None) is None:
        add_array("states", offline.states)
    else:
        for key, values in sorted(offline.states_dict.items()):
            add_array("states__" + key, values)
    add_array("actions", offline.actions)
    add_array("dones", offline.dones)
    add_array("train_indices", offline.train_indices)
    return digest.hexdigest()


def train_diffusion_policy(env, cfg, device, *, offline=None):
    """Pretrain on exactly the demonstrations used by the reward pipeline."""
    p = cfg["policy"]
    backend = resolve_policy_backend(p)

    if offline is None:
        offline = OfflineDataset(
            cfg["env_id"],
            env=env,
            num_expert=p["num_expert"],
            seed=p.get("seed", None),
            expert_dir=cfg.get("paths", {}).get("expert_dir"),
        )
    action_dim = offline.action_dim

    if getattr(offline, "states_dict", None) is not None:
        state_keys = sorted(offline.states_dict.keys())
        obs_arr = np.concatenate(
            [offline.states_dict[k] for k in state_keys],
            axis=-1,
        )  # [N, Do]
        obs_dim = obs_arr.shape[-1]
        print(f"[Dims] dict-obs keys={state_keys}, obs_dim={obs_dim}")
    else:
        # flat obs
        obs_arr = offline.states  # [N, Do]
        obs_dim = obs_arr.shape[-1]
        print(f"[Dims] flat-obs, obs_dim={obs_dim}")

    To = int(p["obs_horizon"])
    Tp = int(p["pred_horizon"])
    print(
        f"[Dims] action_dim={action_dim} | "
        f"To={To}, Tp={Tp}, Ta={p['action_horizon']}"
    )

    seq_ds = SequenceDataset(
        states=None if getattr(offline, "states_dict", None) is not None else offline.states,
        actions=offline.actions,
        dones=offline.dones,
        obs_horizon=To,
        pred_horizon=Tp,
        indices_subset=offline.train_indices,
        states_dict=getattr(offline, "states_dict", None),
    )
    if not len(seq_ds):
        raise ValueError(f"No expert episode supplies a complete window (To={To}, Tp={Tp}).")
    g = torch.Generator().manual_seed(int(p["seed"]))
    loader = DataLoader(
        seq_ds,
        batch_size=int(p["batch_size"]),
        shuffle=True,
        drop_last=False,
        num_workers=int(p["num_workers"]),
        pin_memory=bool(p["pin_memory"]),
        generator=g,
    )

    model = build_diffusion_policy_model(
        obs_dim=obs_dim,
        action_dim=action_dim,
        backend=backend,
        device=device,
        cfg=cfg,
    )

    data_for_fit = {
        "obs": obs_arr,              # [N, obs_dim]
        "action": offline.actions,   # [N, action_dim]
    }
    model.normalizer.fit(
        data_for_fit,
        last_n_dims=1,
        mode="limits",
        output_min=-1.0,
        output_max=1.0,
    )
    # fit() creates new parameters backed by the CPU arrays.
    model.normalizer.to(device)
    print("[Norm] Fitted LinearNormalizer on offline obs/actions.")

    cuda = torch.device(device).type == "cuda"
    # For the small state-only datasets, index one GPU buffer instead of
    # rebuilding thousands of overlapping windows in Python at every epoch.
    gpu_windows = cuda and p.get("preload_windows", False) and offline.states_dict is None
    graphs = bool(gpu_windows and backend == "ddpm" and cfg.get("irl", {}).get("cuda_graphs", False))
    optimizer = optim.AdamW(model.parameters(), lr=float(p["lr"]), fused=cuda, capturable=graphs)
    print(f"[Policy] CUDA graphs: {graphs} | {len(seq_ds)} windows per epoch")
    if gpu_windows:
        centers = torch.tensor([sample[0] for sample in seq_ds.samples], device=device)
        obs_gpu = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
        act_gpu = torch.as_tensor(offline.actions, dtype=torch.float32, device=device)
        obs_windows = obs_gpu[centers[:, None] + torch.arange(1-To, 1, device=device)]
        act_windows = act_gpu[centers[:, None] + torch.arange(Tp, device=device)]

    def train_batch(obs_seq, act_seq):
        batch = {"obs": model.flatten_obs(obs_seq), "action": act_seq}
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        loss.backward()
        optimizer.step()
        return loss.detach()

    def train_indices(ids):
        return train_batch(obs_windows.index_select(0, ids), act_windows.index_select(0, ids))

    update = CudaStep(train_indices, int(p["batch_size"]), device) if graphs else train_indices

    epochs = int(p["epochs"])
    eval_interval = int(p.get("eval_interval", 0))
    eval_episodes = int(p.get("eval_episodes", 0))

    for epoch in range(1, epochs + 1):
        model.train()
        running = torch.zeros((), device=device)
        if gpu_windows:
            order = torch.randperm(len(seq_ds), generator=g).to(device)
            for ids in order.split(int(p["batch_size"])):
                running.add_(update(ids))
        else:
            for obs_seq, act_seq in loader:
                running.add_(train_batch(to_device_obs(obs_seq, device), act_seq.to(device)))

        report = eval_interval > 0 and epoch % eval_interval == 0
        if report or epoch == epochs:
            avg_loss = running.item() / len(loader)
            if not np.isfinite(avg_loss):
                raise FloatingPointError(f"Non-finite policy training loss at epoch {epoch}")
            print(f"[Epoch {epoch}] TrainLoss: {avg_loss:.4e}")
        if report and eval_episodes > 0:
            model.eval()
            eval_metric = evaluate_policy_receding(
                model=model,
                env=env,
                episodes=eval_episodes,
                obs_horizon=To,
                pred_horizon=Tp,
                action_horizon=int(p["action_horizon"]),
                device=device,
                base_seed=int(p["seed"]),
            )
            print(f"[Epoch {epoch}] Eval metric: {eval_metric:.3f}")

    return model
