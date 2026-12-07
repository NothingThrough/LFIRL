"""Identify the full ordered demonstration archive across training and replay."""
import hashlib

import numpy as np


def load_expert_arrays(path):
    """Use the same canonical arrays as the version 1 rollout protocol."""
    with np.load(path, allow_pickle=True) as data:
        states = np.asarray(data["states"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.float32)
        dones = np.asarray(data["dones"], dtype=np.bool_)
        keys = tuple(data["obs_keys"].tolist()) if "obs_keys" in data.files else ()
        if keys and all(f"states__{k}" in data.files for k in keys):
            fields = {k: np.asarray(data[f"states__{k}"], dtype=np.float32) for k in keys}
        else:
            keys, fields = None, None
    return dict(states=states, actions=actions, dones=dones, obs_keys=keys, states_dict=fields)


def expert_digest(expert_buf):
    """Hash the full ordered states, actions and episode boundaries, independent of ZIP encoding."""
    digest = hashlib.sha256()
    arrays = {k: expert_buf[k] for k in ("states", "actions", "dones")}
    arrays.update({f"states__{k}": v for k, v in (expert_buf["states_dict"] or {}).items()})
    for key, value in sorted(arrays.items()):
        digest.update(f"{key} {value.shape} {value.dtype}".encode())
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    return digest.hexdigest()


def verify_training_archive(training, actual_digest):
    """Old runs have no digest. Their episode IDs alone cannot establish data identity."""
    if "expert_sha256" not in training:
        return False
    if training["expert_sha256"] != actual_digest:
        raise ValueError("Expert archive differs from training.json in content or trajectory order. "
                         "Use the original ordered expert archive for this checkpoint.")
    return True
