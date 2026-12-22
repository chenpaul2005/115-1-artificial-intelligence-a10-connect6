"""在同一組固定題目上，以 V4 的方向提示詞重新評測 V2 的 10,000 筆版本。"""

from pathlib import Path

from .compare_v4 import LARGE
from .directional import RESULTS
from .eval_v4 import TOKENS, answer, evaluate
from .paths import MODEL_4BIT, TEST_SETS
from .puzzles import TYPES, load_puzzles

OUT = RESULTS / f"control_v4_{LARGE}.jsonl"
BASELINE = Path("models/adapters") / LARGE


def puzzles() -> list:
    """各類題型輪流作答，避免限時中斷時只評到前幾種題型。"""
    all_rows = [d for path in TEST_SETS for d in load_puzzles(path)]
    groups = [[d for d in all_rows if d["type"] == kind] for kind in TYPES]
    return [d for group in zip(*groups, strict=True) for d in group]


def main() -> None:
    from mlx_lm import generate, load

    model, tok = load(MODEL_4BIT, adapter_path=str(BASELINE))

    def predict(d: dict) -> dict:
        return answer(d, lambda prompt: generate(model, tok, prompt, max_tokens=TOKENS))

    rows = evaluate(
        OUT, puzzles(), predict, adapter=BASELINE, test=list(TEST_SETS), fmt="directional"
    )
    print(f"答對 {sum(r['solved'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
