"""A fixed-recipe two-point learner for the Forward v1.0.0 runner."""
import json
import math

import torch
from forward import model
from forward.protocol import Learner as Base, Step
from safetensors.torch import load_file, save_file


class Learner(Base):
    items = 8
    rows_per_step = 4

    def __init__(self, info):
        super().__init__(info)
        recipe = json.loads((info.files / "recipe.json").read_text())["recipe"]
        self.direction = recipe["direction"]
        self.update_rule = recipe["update"]
        self.radius = recipe["radius"]
        if self.direction not in ("dense", "rank1") or self.update_rule not in ("best", "mean"):
            raise ValueError("unknown probe family or aggregation rule")
        if type(self.radius) not in (int, float) or not 0 < self.radius <= torch.finfo(torch.float32).max:
            raise ValueError("radius must be positive and representable in float32")
        self.targets = ["lm_head.weight"] + [
            f"transformer.h.{i}.attn.c_proj.weight" for i in range(info.config.layers)
        ]

    def start(self, weights):
        self.state = dict(weights)

    def load(self, directory):
        self.state = load_file(str(directory / "weights.safetensors"), device=self.info.device)

    def save(self, directory):
        save_file({k: v.cpu().contiguous() for k, v in self.state.items()},
                  str(directory / "weights.safetensors"))

    def weights(self):
        return self.state

    def plan(self, progress):
        rows = min(self.rows_per_step, progress.tokens_left // self.info.context)
        if not rows or progress.spent_seconds >= progress.budget_seconds:
            return None
        return Step(tokens=rows * self.info.context, items=self.items)

    def _probe(self, step, item):
        index = step * self.items + item
        name = self.targets[index % len(self.targets)]
        base = self.state[name]
        generator = torch.Generator(device=base.device)
        generator.manual_seed((self.info.seed << 32) + index)

        def signs(shape):
            return torch.empty(shape, device=base.device, dtype=torch.float32).bernoulli_(
                0.5, generator=generator).mul_(2).sub_(1)

        rows, cols = base.shape
        if self.direction == "rank1":
            direction = torch.outer(signs(rows), signs(cols))
        else:
            direction = signs((rows, cols))
        return name, direction.mul_(1 / math.sqrt(rows * cols))

    @torch.no_grad()
    def work(self, step, item, batch):
        name, direction = self._probe(step, item)
        # Replace one entry in a temporary view. Both signs use the same master weights.
        view = self.state.copy()
        base = self.state[name]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda, cache_enabled=False):
            view[name] = base.add(direction, alpha=self.radius)
            plus = model.loss(view, batch, self.info.config)
            view[name] = base.add(direction, alpha=-self.radius)
            minus = model.loss(view, batch, self.info.config)
        return {"loss_pair": torch.stack((plus, minus)).float()}

    @torch.no_grad()
    def combine(self, step, batch, results):
        pairs = torch.stack([result["loss_pair"] for result in results])
        if len(results) != self.items or not torch.isfinite(pairs).all():
            raise ValueError("expected a finite loss pair for every work item")
        gaps = (pairs[:, 1] - pairs[:, 0]).tolist()
        chosen = range(self.items)
        if self.update_rule == "best":
            chosen = [max(chosen, key=lambda i: abs(gaps[i]))]

        changes = {}
        for item in chosen:
            if gaps[item] == 0:
                continue
            name, direction = self._probe(step, item)
            if name not in changes:
                changes[name] = torch.zeros_like(direction)
            changes[name].add_(direction, alpha=math.copysign(1.0, gaps[item]))
        if changes:
            norm = torch.stack([delta.square().sum() for delta in changes.values()]).sum().sqrt().item()
            if norm > 0:
                for name, delta in changes.items():
                    self.state[name] = self.state[name].add(delta, alpha=self.radius / norm)
        return {"mean_probe_loss": pairs.mean().item(), "max_abs_gap": max(map(abs, gaps))}
