"""V4.5：與前兩版共用限制解碼的原始提案，另存全部攻防判斷及棋譜。"""

from . import eval_v44
from .compare_v43 import records
from .play_llm import OPPONENTS

MODE = "V4.5"
OUT = eval_v44.OUT.with_name("v45")


def prior_proposals() -> dict:
    saved = eval_v44.load_proposals()
    games = records(
        "games", root=eval_v44.OUT, modes=(eval_v44.MODE,), games=40, seed=0, opp=list(OPPONENTS)
    )
    for game in games:
        for turn in game["llm"]:
            key = turn["prompt_sha256"]
            answer = eval_v44.proposal(turn)
            if key not in saved:
                saved[key] = answer | {"source": "v44"}
            elif eval_v44.proposal(saved[key]) != answer:
                raise ValueError("相同提示詞的模型提案不同")
    return saved


if __name__ == "__main__":
    eval_v44.main(OUT, MODE, prior_proposals())
