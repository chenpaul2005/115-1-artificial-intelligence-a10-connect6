"""V4 提示詞試驗：標示我方上一手，嚴格對局，第一次違規立即判負。"""

from collections.abc import Callable

from .directional import ADAPTER, RESULTS, build_prompt
from .eval_v4 import TOKENS, evaluate
from .paths import MODEL_4BIT
from .play_llm import OPPONENTS, make_llm_player, one_game
from .prompts import stones
from .rules import Board

OUT = RESULTS / "previous_v4_strict.jsonl"


def previous_prompt(log: list) -> Callable:
    """首個模型回合之前，我方只下過隨機開局的一手。之後取該盤上一筆原始回答。"""

    def prompt(board: Board, p: int, need: int, last: list) -> str:
        own = "、".join(log[-1]["move"]) if log else stones(board, p)
        text = build_prompt(board, p, need, last)
        return text.replace(
            "對手上一手：", f"我方上一手：{own}（已占用，不能再下）。對手上一手：", 1
        )

    return prompt


def main() -> None:
    from mlx_lm import load

    model, tok = load(MODEL_4BIT, adapter_path=str(ADAPTER))
    log = []
    player = make_llm_player(model, tok, log, TOKENS, lenient=False, prompt_fn=previous_prompt(log))
    games = [dict(opp=o, game=g) for g in range(40) for o in OPPONENTS]
    results = evaluate(
        OUT,
        games,
        lambda d: one_game(player, log, d["opp"], d["game"], seed=0),
        games=40,
        seed=0,
        opp=list(OPPONENTS),
        fmt="directional_previous",
        lenient=False,
    )
    for opp in OPPONENTS:
        part = [r for r in results if r["opp"] == opp]
        print(opp, "勝場", sum(r["result"] == "win" for r in part), "/", len(part))


if __name__ == "__main__":
    main()
