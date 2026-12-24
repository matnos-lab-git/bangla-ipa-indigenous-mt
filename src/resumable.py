"""Power-cut-safe file writing and checkpointing.

Rules every save follows:
  1. Write into a temporary file/folder.
  2. Flush and fsync it to disk.
  3. Write a COMPLETE marker last.
  4. Rename the temp into place (a rename is atomic on NTFS and Linux).
A power cut at any moment leaves either the old checkpoint or the new one, never a broken one.
On start-up, leftovers of an interrupted save (tmp-*) are deleted and ignored.
"""
import json, os, random, shutil, time
from pathlib import Path

import numpy as np
import torch

COMPLETE = "COMPLETE"


from safeio import atomic_write_text, append_line_durable, fsync_dir as _fsync_dir  # noqa: F401


def _save_torch(obj, path: Path):
    with open(path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------- model weights

def model_state(model):
    """All weights, or only the trainable ones for LoRA models (the frozen base is re-loaded from
    Hugging Face; saving it every 30 minutes would cost GBs)."""
    if getattr(model, "_save_trainable_only", False):
        return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    return model.state_dict()


def load_model_state(model, sd):
    if getattr(model, "_save_trainable_only", False):
        params = dict(model.named_parameters())
        missing = [n for n, p in params.items() if p.requires_grad and n not in sd]
        unknown = [n for n in sd if n not in params]
        if missing or unknown:
            raise RuntimeError(f"LoRA checkpoint does not match the model: missing {missing[:3]}, unknown {unknown[:3]}")
        with torch.no_grad():
            for n, v in sd.items():
                params[n].copy_(v)
    else:
        model.load_state_dict(sd)


# ---------------------------------------------------------------- RNG state

def rng_state():
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ---------------------------------------------------------------- checkpoints

class CheckpointManager:
    """Keeps step-<N> checkpoints (last `keep` of them) plus a separate `best` model.

    Layout inside run_dir/checkpoints/:
        step-000500/  model.pt optim.pt state.pt trainer_state.json COMPLETE
        step-001000/  ...
        best/         model.pt best.json COMPLETE
    """

    def __init__(self, run_dir, keep=2):
        self.dir = Path(run_dir) / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self._cleanup_interrupted()

    # -- housekeeping
    def _cleanup_interrupted(self):
        for p in self.dir.glob("tmp-*"):
            shutil.rmtree(p, ignore_errors=True)
        # a 'best' swap that was cut between its two renames
        old, best = self.dir / "best-old", self.dir / "best"
        if old.exists():
            if (best / COMPLETE).exists():
                shutil.rmtree(old, ignore_errors=True)
            else:
                shutil.rmtree(best, ignore_errors=True)
                os.replace(old, best)
        # step folders without COMPLETE are unusable
        for p in self.dir.glob("step-*"):
            if not (p / COMPLETE).exists():
                shutil.rmtree(p, ignore_errors=True)

    def _complete_steps(self):
        steps = []
        for p in self.dir.glob("step-*"):
            if (p / COMPLETE).exists():
                try:
                    steps.append((int(p.name.split("-")[1]), p))
                except ValueError:
                    pass
        return sorted(steps)

    # -- save
    def save(self, step, model, optimizer, scheduler, scaler, trainer_state: dict):
        tmp = self.dir / f"tmp-{step:06d}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        _save_torch(model_state(model), tmp / "model.pt")
        _save_torch({"optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict() if scheduler is not None else None,
                     "scaler": scaler.state_dict() if scaler is not None else None}, tmp / "optim.pt")
        _save_torch({"rng": rng_state()}, tmp / "state.pt")
        atomic_write_text(tmp / "trainer_state.json", json.dumps(trainer_state, indent=2))
        atomic_write_text(tmp / COMPLETE, time.strftime("%Y-%m-%d %H:%M:%S"))
        final = self.dir / f"step-{step:06d}"
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        _fsync_dir(self.dir)
        # prune: keep only the newest `keep` complete checkpoints
        steps = self._complete_steps()
        for _, p in steps[:-self.keep]:
            shutil.rmtree(p, ignore_errors=True)
        return final

    def save_best(self, model, info: dict):
        tmp = self.dir / "tmp-best"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        _save_torch(model_state(model), tmp / "model.pt")
        atomic_write_text(tmp / "best.json", json.dumps(info, indent=2))
        atomic_write_text(tmp / COMPLETE, time.strftime("%Y-%m-%d %H:%M:%S"))
        best, old = self.dir / "best", self.dir / "best-old"
        if best.exists():
            os.replace(best, old)
        os.replace(tmp, best)
        shutil.rmtree(old, ignore_errors=True)

    # -- load
    def latest(self):
        steps = self._complete_steps()
        return steps[-1][1] if steps else None

    def load_latest(self, model, optimizer, scheduler, scaler, map_location="cpu"):
        """Load the newest usable checkpoint. Returns trainer_state dict, or None if none exist.
        If the newest one is damaged, falls back to the one before it."""
        for step, path in reversed(self._complete_steps()):
            try:
                load_model_state(model, torch.load(path / "model.pt", map_location=map_location))
                opt = torch.load(path / "optim.pt", map_location=map_location, weights_only=False)
                optimizer.load_state_dict(opt["optimizer"])
                if scheduler is not None and opt["scheduler"] is not None:
                    scheduler.load_state_dict(opt["scheduler"])
                if scaler is not None and opt["scaler"] is not None:
                    scaler.load_state_dict(opt["scaler"])
                set_rng_state(torch.load(path / "state.pt", map_location="cpu", weights_only=False)["rng"])
                return json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
            except Exception as e:  # damaged checkpoint -> try the previous one
                print(f"[resume] checkpoint {path.name} unusable ({e!r}); trying an older one")
                shutil.rmtree(path, ignore_errors=True)
        return None

    def best_info(self):
        p = self.dir / "best" / "best.json"
        return json.loads(p.read_text(encoding="utf-8")) if (self.dir / "best" / COMPLETE).exists() else None

    def load_best_weights(self, model, map_location="cpu"):
        load_model_state(model, torch.load(self.dir / "best" / "model.pt", map_location=map_location))


class Timer:
    """Fires every `minutes` minutes (for time-based checkpointing)."""

    def __init__(self, minutes):
        self.period = minutes * 60
        self.last = time.time()

    def due(self):
        return time.time() - self.last >= self.period

    def reset(self):
        self.last = time.time()
