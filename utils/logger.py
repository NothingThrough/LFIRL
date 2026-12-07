import os
import csv
import tempfile
import time
from datetime import datetime
from pathlib import Path
import torch


def _sanitize_env_id(env_id: str) -> str:
    """Replace filesystem-hostile chars for folder names."""
    return env_id.replace("/", "_").replace(":", "_")


class Logger:
    """
    Lightweight experiment logger.

    Behavior:
      1) Under results_root, create a folder named by env_id (sanitized).
      2) Inside it, create a subfolder named by the current timestamp (to seconds).
      3) Initialize results.csv with header: ["env steps","q_loss","v_loss","r_loss"].
      4) Append one loss row per training pass.
      5) Append training time, then the evaluation result when available.
      6) Store q/v/b/r state_dicts with the preprocessing used during training.

    Notes about "special rows":
      - For scalar metrics that do not fit the main training schema (e.g., SAC evaluation),
        we write a special row whose first cell is a string label, and the scalar is placed
        into the 'q_loss' column. This keeps backward compatibility with the original CSV
        header while allowing a final evaluation row.
    """

    def __init__(self, env_id: str, results_root: str):
        self.env_id = env_id
        self.results_root = results_root

        env_dir = os.path.join(self.results_root, _sanitize_env_id(self.env_id))
        os.makedirs(env_dir, exist_ok=True)

        self.run_start = datetime.now()
        self.run_dir = os.path.join(env_dir, self.run_start.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.run_dir, exist_ok=False)

        self.csv_path = os.path.join(self.run_dir, "results.csv")
        # Initialize CSV with header row
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["env steps", "q_loss", "v_loss", "r_loss"])

    def _append(self):
        # Some Windows CSV readers briefly deny concurrent opens. Retry only
        # the open, never the write, so a log row cannot be duplicated.
        for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
            try:
                return open(self.csv_path, "a", newline="")
            except PermissionError:
                time.sleep(delay)
        return open(self.csv_path, "a", newline="")

    def log(self, step: int, q_loss: float, v_loss: float, r_loss: float) -> None:
        """Append one result row corresponding to a single training iteration."""
        with self._append() as f:
            writer = csv.writer(f)
            writer.writerow([int(step), float(q_loss), float(v_loss), float(r_loss)])

    def log_scalar(self, name: str, value: float) -> None:
        """
        Append a 'special row' with an arbitrary scalar metric.
        The metric name goes into the first column, and the numeric value goes into the 'q_loss' column.
        This is intentionally consistent with finalize() and keeps the CSV header unchanged.
        """
        with self._append() as f:
            writer = csv.writer(f)
            writer.writerow([str(name), f"{float(value):.6f}", "", ""])

    def log_reward(self, value: float, label: str = "sac_succ_rate") -> None:
        """
        Convenience wrapper to record the SAC evaluation mean return into results.csv
        as a special row after the training time.
        """
        self.log_scalar(label, value)

    def finalize(self, total_time_sec: float) -> None:
        """Append the training wall-clock time (seconds)."""
        with self._append() as f:
            writer = csv.writer(f)
            # Put total time into the 'q_loss' column by convention.
            writer.writerow(["total_time_sec", f"{float(total_time_sec):.4f}", "", ""])

    @staticmethod
    def record_accuracy(csv_path, percent):
        """Keep one final accuracy row, including after repeated evaluation."""
        path = Path(csv_path)
        if not path.is_file():
            return
        label = "classification_accuracy_percent"
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if not rows or rows[0] != ["env steps", "q_loss", "v_loss", "r_loss"]:
            raise ValueError(f"Unexpected training log format: {path}")
        rows = [row for row in rows if not row or row[0] != label]
        rows.append([label, f"{percent:.6f}", "", ""])
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                         newline="", delete=False) as tmp:
            try:
                csv.writer(tmp).writerows(rows)
            except BaseException:
                tmp.close()
                os.unlink(tmp.name)
                raise
        try:
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    @staticmethod
    def save_network(path, state, *, obs_stats, action_stats, config, training):
        """Keep parameter names unchanged for strict state_dict loading."""
        state._metadata[""]["lfirl"] = dict(
            obs=obs_stats, action=action_stats, config=config, training=training
        )
        torch.save(state, path)

    def save_models(self, *, q_net, v_net, b_net, r_net, obs_stats, action_stats, config, training):
        for name, net in (("q", q_net), ("v", v_net), ("b", b_net), ("r", r_net)):
            self.save_network(
                os.path.join(self.run_dir, f"{name}_net.pt"), net.state_dict(),
                obs_stats=obs_stats, action_stats=action_stats if name in ("q", "r") else None,
                config=config, training=training,
            )
