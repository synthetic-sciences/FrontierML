"""Propose one forward-only training recipe from a JSON history of development trials."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Recipe:
    direction: str = "dense"
    update: str = "best"
    radius: float = 0.25

    def other_direction(self):
        return replace(self, direction="rank1" if self.direction == "dense" else "dense")


@dataclass(frozen=True)
class Attempt:
    recipe: Recipe
    intent: str
    loss: Optional[float]


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def parse_attempt(row):
    if not isinstance(row, dict) or not isinstance(row.get("recipe"), dict):
        raise ValueError("each attempt needs a recipe object")
    fields = row["recipe"]
    if set(fields) != {"direction", "update", "radius"}:
        raise ValueError("each recipe needs direction, update and radius")
    recipe = Recipe(**fields)
    if recipe.direction not in ("dense", "rank1") or recipe.update not in ("best", "mean"):
        raise ValueError("unknown direction family or update rule")
    if not nonnegative(recipe.radius) or recipe.radius == 0:
        raise ValueError("radius must be finite and positive")
    if row.get("intent") not in ("explore", "exploit"):
        raise ValueError("intent must be explore or exploit")
    if "loss" not in row or not (row["loss"] is None or nonnegative(row["loss"])):
        raise ValueError("loss must be finite and nonnegative, or null for a failed attempt")
    return Attempt(recipe, row["intent"], row["loss"])


def refine(anchor, attempted):
    half = anchor.radius / 2
    edits = (replace(anchor, radius=half),
             replace(anchor, update="mean" if anchor.update == "best" else "best"),
             replace(anchor, radius=anchor.radius * 2))
    for edit in edits:
        if 0 < edit.radius < math.inf and edit not in attempted:
            return edit
    while half > 0:
        rule = replace(anchor, radius=half)
        if rule not in attempted:
            return rule
        half /= 2
    raise ValueError("no representable local edit remains at this radius")


def propose(history, min_gain=0.002, near_tie=0.005, visible=None):
    """Return (recipe, intent, reason) using only the supplied prefix."""
    if not nonnegative(min_gain) or not nonnegative(near_tie):
        raise ValueError("thresholds must be finite and nonnegative")
    if visible is not None and (type(visible) is not int or visible < 0):
        raise ValueError("visible must be a nonnegative count of attempts")
    if not history:
        return Recipe(), "explore", "Measure the common starting recipe."

    attempted = {item.recipe for item in history}
    measured = [(n, item) for n, item in enumerate(history[:visible], 1) if item.loss is not None]
    if not measured:
        return refine(Recipe(), attempted), "explore", "No measured loss is visible."

    ranked = sorted(measured, key=lambda pair: pair[1].loss)
    best_index, best = ranked[0]
    last_index, last = measured[-1]
    previous = measured[:-1]
    if previous and last.intent == "exploit":
        gain = min(item.loss for _, item in previous) - last.loss
        if gain < min_gain:
            for index, anchor in ranked:
                challenger = anchor.recipe.other_direction()
                if anchor.recipe.direction == best.recipe.direction and challenger not in attempted:
                    return challenger, "explore", (
                        f"Trial {last_index} gained {gain:.6g}. Match trial {index} and change direction.")
    if previous and last.intent == "explore":
        counterpart = last.recipe.other_direction()
        anchor = next((item for _, item in previous if item.recipe == counterpart), None)
        if anchor is not None and abs(last.loss - anchor.loss) <= near_tie:
            matches = sum(r.direction == "dense" and r.other_direction() in attempted for r in attempted)
            if matches == 1:
                for index, item in ranked:
                    challenger = item.recipe.other_direction()
                    if challenger not in attempted:
                        return challenger, "explore", f"Close first family comparison. Match trial {index}."
    return refine(best.recipe, attempted), "exploit", f"Try an untested local edit of trial {best_index}."


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history", type=Path, help="chronological JSON array of attempts")
    cli.add_argument("--after", type=int, help="replay the decision after this many attempts")
    cli.add_argument("--visible", type=int, help="show losses only for the first N attempts")
    cli.add_argument("--min-gain", type=float, default=0.002)
    cli.add_argument("--near-tie", type=float, default=0.005)
    args = cli.parse_args()
    try:
        rows = json.loads(args.history.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("expected a JSON array")
        if args.after is not None and not 0 <= args.after <= len(rows):
            raise ValueError("--after must select a prefix of this history")
        history = [parse_attempt(row) for row in rows[:args.after]]
        recipe, intent, reason = propose(history, args.min_gain, args.near_tie, args.visible)
    except (OSError, ValueError, OverflowError) as err:
        cli.error(str(err))
    print(json.dumps({"recipe": asdict(recipe), "intent": intent, "reason": reason}, allow_nan=False))


if __name__ == "__main__":
    main()
