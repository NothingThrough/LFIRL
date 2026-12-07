from typing import Optional, Dict, Tuple, List
import numpy as np
import torch

Array = np.ndarray
Tensor = torch.Tensor


class SequenceDataset(torch.utils.data.Dataset):
    """
    Create sliding windows over transitions **without crossing episode boundaries**.
      - flat: states [N, S]            -> obs_seq: Tensor [To, S]
      - dict: states_dict {k: [N, Sk]} -> obs_seq: Dict[str, Tensor [To, Sk]]
    Target: actions[t:t+Tp]. The final observation is s_t, paired with a_t.
    """

    def __init__(self,
                 states: Optional[Array],
                 actions: Array,
                 dones: Array,
                 obs_horizon: int,
                 pred_horizon: int,
                 indices_subset: Optional[Array] = None,
                 states_dict: Optional[Dict[str, Array]] = None):
        assert (states is not None) or (states_dict is not None), \
            "Provide either `states` (flat) or `states_dict` (dict of arrays)."
        if obs_horizon < 1 or pred_horizon < 1:
            raise ValueError("Observation and prediction horizons must be positive.")
        observations = states_dict.values() if states_dict is not None else (states,)
        if len(actions) != len(dones) or any(len(x) != len(dones) for x in observations):
            raise ValueError("Observations, actions and dones must have the same transition count.")

        self.is_dict = states_dict is not None
        self.states = states
        self.states_dict = states_dict
        self.actions = actions
        self.dones = dones.astype(bool)
        self.To = obs_horizon
        self.Tp = pred_horizon

        # episode ranges
        self.ranges: List[Tuple[int, int]] = []
        start = 0
        N = len(dones)
        for i in range(N):
            if self.dones[i]:
                self.ranges.append((start, i))
                start = i + 1
        if start < N:
            self.ranges.append((start, N - 1))

        # valid centers
        self.samples: List[Tuple[int, int, int]] = []
        for (s, e) in self.ranges:
            t_min = s + (self.To - 1)
            t_max = e - self.Tp + 1
            if t_max >= t_min:
                self.samples.extend([(t, s, e) for t in range(t_min, t_max + 1)])

        # optional subset filtering (by transition index)
        if indices_subset is not None:
            mask = set(indices_subset.tolist())
            self.samples = [u for u in self.samples if u[0] in mask]

    def __len__(self):
        return len(self.samples)

    def _get_obs_window_flat(self, t: int) -> Tensor:
        obs_start = t - (self.To - 1)
        obs_end = t
        seq = self.states[obs_start:obs_end + 1]  # [To, S]
        return torch.tensor(seq, dtype=torch.float32)

    def _get_obs_window_dict(self, t: int) -> Dict[str, Tensor]:
        obs_start = t - (self.To - 1)
        obs_end = t
        out: Dict[str, Tensor] = {}
        for k, arr in self.states_dict.items():
            seq = arr[obs_start:obs_end + 1]  # [To, Sk]
            out[k] = torch.tensor(seq, dtype=torch.float32)
        return out

    def __getitem__(self, idx):
        t, _, _ = self.samples[idx]
        act_seq = self.actions[t:t + self.Tp]  # [Tp, A]
        act_t = torch.tensor(act_seq, dtype=torch.float32)

        if self.is_dict:
            obs = self._get_obs_window_dict(t)
        else:
            obs = self._get_obs_window_flat(t)
        return obs, act_t
