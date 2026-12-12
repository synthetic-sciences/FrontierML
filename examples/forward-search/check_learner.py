"""CPU integration checks. Run with the v1.0.0 research image's forward package on PYTHONPATH."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch
from forward import model
from forward.protocol import Progress, RunInfo
from forward.weights import digest
from submission.learner import Learner


class LearnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = model.ModelConfig(vocab=128, width=32, layers=2, heads=2, context=16)
        self.info = RunInfo(budget_seconds=100, tokens=64, seed=7, device="cpu",
                            files=self.root, scratch=self.root, config=self.config)
        self.initial = model.init_weights(self.info.seed, self.config)
        rng = torch.Generator().manual_seed(23)
        self.batch = torch.randint(128, (1, 17), generator=rng)
        self.other_batch = torch.randint(128, (1, 17), generator=rng)

    def learner(self, family, aggregation):
        recipe = {"direction": family, "update": aggregation, "radius": 0.25}
        (self.root / "recipe.json").write_text(json.dumps({"recipe": recipe}))
        learner = Learner(self.info)
        learner.start(self.initial)
        return learner

    def test_plan_charges_whole_new_rows(self):
        learner = self.learner("dense", "best")
        progress = Progress(0, 0, 128, 0, 100)
        self.assertEqual(learner.plan(progress).tokens, 64)
        self.assertEqual(learner.plan(replace(progress, tokens_left=31)).tokens, 16)
        self.assertIsNone(learner.plan(replace(progress, tokens_left=15)))
        self.assertIsNone(learner.plan(replace(progress, spent_seconds=100)))

    def test_work_measures_both_losses_from_unmodified_weights(self):
        for family in ("dense", "rank1"):
            with self.subTest(family=family):
                learner = self.learner(family, "best")
                original = digest(learner.weights(), self.config)
                name, direction = learner._probe(0, 1)
                self.assertAlmostEqual(direction.norm().item(), 1, places=5)
                if family == "rank1":
                    self.assertEqual(torch.linalg.matrix_rank(direction).item(), 1)
                losses = []
                for radius in (0.25, -0.25):
                    probe = dict(self.initial)
                    probe[name] = probe[name] + radius * direction
                    losses.append(model.loss(probe, self.batch, self.config))
                torch.testing.assert_close(learner.work(0, 1, self.batch)["loss_pair"], torch.stack(losses))
                self.assertEqual(digest(learner.weights(), self.config), original)

    def test_aggregation_zero_gaps_and_nonfinite_input(self):
        for aggregation in ("best", "mean"):
            with self.subTest(aggregation=aggregation):
                learner = self.learner("dense", aggregation)
                pairs = [{"loss_pair": torch.tensor([1., 1.])} for _ in range(learner.items)]
                learner.combine(0, self.batch, pairs)
                self.assertEqual(digest(learner.weights(), self.config), digest(self.initial, self.config))
                pairs[0]["loss_pair"][1] = float("nan")
                with self.assertRaises(ValueError):
                    learner.combine(0, self.batch, pairs)
                pairs[0]["loss_pair"][1] = 2.
                pairs[1]["loss_pair"][0] = 3.
                learner.combine(0, self.batch, pairs)
                # The minus probe wins item 1. Item 0 has the smaller gap and the opposite sign.
                for i in (0, 1):
                    name, direction = learner._probe(0, i)
                    delta = learner.weights()[name] - self.initial[name]
                    scale = (0.25 if i == 0 else -0.25) / 2 ** 0.5
                    if aggregation == "best":
                        scale = 0 if i == 0 else -0.25
                    torch.testing.assert_close(delta, direction * scale)

    def test_checkpoint_continues_the_same_recipe_and_replica_state(self):
        learner = self.learner("rank1", "mean")
        for step, batch in enumerate((self.batch, self.other_batch)):
            pairs = [learner.work(step, item, batch) for item in range(learner.items)]
            learner.combine(step, batch, pairs)
            if step == 0:
                learner.save(self.root)
                resumed = Learner(replace(self.info, rank=1, world_size=2))
                resumed.load(self.root)
            else:
                resumed_pairs = [resumed.work(step, item, batch) for item in range(resumed.items)]
                resumed.combine(step, batch, resumed_pairs)
        self.assertEqual(digest(learner.weights(), self.config), digest(resumed.weights(), self.config))
        self.assertNotEqual(digest(learner.weights(), self.config), digest(self.initial, self.config))


if __name__ == "__main__":
    unittest.main()
