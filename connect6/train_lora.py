"""用 mlx-lm 的訓練迴圈對 Qwen 做 LoRA 微調。

LoRA：原模型的參數全部凍結，只在最後幾層另外訓練一小組參數（約佔 0.1%），
所以單台電腦就能訓練 27B 的模型。訓練時只計算「回答」部分的 loss，
題目部分不算（模型不需要學會出題）。

執行（在 Project/ 內）：
    python -m connect6.train_lora --data data/connect6/sft_list_v2_400 \
        --adapter-path models/adapters/list_v2_400 --iters 400 --eval-every 100

記憶體與時間（實測）：v1 資料（每筆約 340 token）峰值約 23 GB、每步約 5.4 秒；
v2 資料含較長的對局局面（最長約 825 token），峰值約 45 GB、每步約 6.8 秒。

長時間訓練請加 --resume：每次回報 loss 時（--report）會存下續訓用的檔案，
訓練中途被中斷（例如記憶體不足）後，用同一個指令再執行一次就會從上次存檔的
地方接著訓練。訓練資料的順序由固定的 seed 決定，所以接著訓練的結果和一次
訓練完相同。
"""

import argparse
import json
import os
import pathlib
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import TrainingArgs, iterate_batches, train
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters

from .paths import MODEL_4BIT


class RawDataset:
    """直接把字串編碼成 token；offset 之前（題目部分）不算 loss。"""

    def __init__(self, path, tokenizer):
        with open(path) as f:
            self._data = [json.loads(line) for line in f]
        self.tok = tokenizer

    def process(self, d):
        prompt = self.tok.encode(d["prompt"], add_special_tokens=False)
        full = self.tok.encode(d["prompt"] + d["completion"], add_special_tokens=False)
        return (full, len(prompt))

    def __getitem__(self, i):
        return self._data[i]

    def __len__(self):
        return len(self._data)


def _rounded(info):
    return {
        k: (round(v, 9 if k == "learning_rate" else 4) if isinstance(v, float) else v)
        for k, v in info.items()
    }


def initialize_adapter(model, source: pathlib.Path, config: dict) -> None:
    """從已有的 LoRA 開始新一輪訓練。只載入權重，重新建立最佳化器。"""
    if json.loads((source / "adapter_config.json").read_text()) != config:
        raise ValueError("來源與新模型的 LoRA 設定不同")
    weights = mx.load(str(source / "adapters.safetensors"))
    expected = dict(tree_flatten(model.trainable_parameters()))
    if weights.keys() != expected.keys() or any(
        w.shape != expected[key].shape for key, w in weights.items()
    ):
        raise ValueError("來源權重的名稱或形狀不同")
    model.load_weights(list(weights.items()), strict=False)
    print(f"initial adapter {source}, {len(weights)} tensors", flush=True)


def train_batches(dataset, batch_size, max_seq_length, skip):
    """訓練用的 batch。順序由固定的 seed 決定；續訓時跳過前 skip 步（已經訓練過）。"""
    rng = np.random.default_rng(0)
    step = 0
    while True:
        order = rng.permutation(len(dataset))  # 每個 epoch 重新洗牌
        for k in range(0, len(order) - batch_size + 1, batch_size):
            step += 1
            if step <= skip:
                continue
            items = [dataset[int(i)] for i in order[k : k + batch_size]]
            # 補齊長度、轉成陣列的工作交給 mlx-lm
            yield next(iterate_batches(items, batch_size, max_seq_length))


# ---------- 續訓用的存檔：adapter 參數、Adam 的狀態、已訓練的步數 ----------


def checkpoint_files(folder, done):
    return [f"{folder}/ckpt_{done}_{part}.safetensors" for part in ("adapters", "optimizer")]


def read_checkpoint(folder):
    """讀取存檔紀錄 {"done": 已訓練步數, "seconds": 已花的時間}；沒有就回傳 None。"""
    if not os.path.exists(f"{folder}/ckpt.json"):
        return None
    with open(f"{folder}/ckpt.json") as f:
        return json.load(f)


def remove_checkpoint(folder, done):
    for path in checkpoint_files(folder, done):
        if os.path.exists(path):
            os.remove(path)


def save_checkpoint(folder, model, optimizer, done, seconds):
    old = read_checkpoint(folder)
    weights, state = checkpoint_files(folder, done)
    mx.save_safetensors(weights, dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(state, dict(tree_flatten(optimizer.state)))
    # 紀錄檔最後才換上：就算存到一半被中斷，紀錄檔指到的仍是上一份完整的存檔
    with open(f"{folder}/ckpt.json.tmp", "w") as f:
        json.dump({"done": done, "seconds": seconds}, f)
    os.replace(f"{folder}/ckpt.json.tmp", f"{folder}/ckpt.json")
    if old and old["done"] != done:
        remove_checkpoint(folder, old["done"])


def load_checkpoint(folder, model, optimizer, done):
    weights, state = checkpoint_files(folder, done)
    model.load_weights(weights, strict=False)
    optimizer.state = tree_unflatten(list(mx.load(state).items()))


class Log(TrainingCallback):
    """印出 loss、速度與記憶體（每行一筆 JSON，方便之後畫圖），並存下續訓用的檔案。

    done、seconds 是續訓之前已經完成的步數與時間，回報時加回去。
    """

    def __init__(self, save, done=0, seconds=0):
        self.t0 = time.time()
        self.save, self.done, self.seconds = save, done, seconds

    def elapsed(self):
        return round(self.seconds + time.time() - self.t0)

    def on_train_loss_report(self, info):
        it = info["iteration"] + self.done
        print(
            json.dumps(_rounded(info) | {"iteration": it, "elapsed_s": self.elapsed()}), flush=True
        )
        self.save(it, self.elapsed())

    def on_val_loss_report(self, info):
        it = info["iteration"] + self.done
        print("VAL", json.dumps(_rounded(info) | {"iteration": it}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_4BIT)
    ap.add_argument("--data", required=True, help="含 train.jsonl 與 valid.jsonl 的資料夾")
    ap.add_argument("--adapter-path", required=True, help="adapter 的輸出資料夾")
    ap.add_argument("--init-adapter", type=pathlib.Path, help="新實驗的初始權重目錄")
    ap.add_argument("--iters", type=int, default=10, help="訓練步數")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-layers", type=int, default=16, help="加上 LoRA 的層數（從最後一層往前）")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--report", type=int, default=5, help="每幾步印一次訓練 loss（並存檔）")
    ap.add_argument("--eval-every", type=int, default=1000, help="每幾步算一次驗證 loss")
    ap.add_argument("--resume", action="store_true", help="有上次的存檔就接著訓練")
    a = ap.parse_args()
    if a.init_adapter and a.init_adapter.resolve() == pathlib.Path(a.adapter_path).resolve():
        ap.error("新實驗的輸出目錄必須不同於初始權重目錄")

    mx.random.seed(0)
    model, tok = load(a.model)
    model.freeze()
    lora = {"rank": a.rank, "dropout": 0.0, "scale": 2.0}
    linear_to_lora_layers(model, a.num_layers, lora)
    print_trainable_parameters(model)

    train_set = RawDataset(f"{a.data}/train.jsonl", tok)
    valid_set = RawDataset(f"{a.data}/valid.jsonl", tok)
    print("tokens per example:", len(train_set.process(train_set[0])[0]))

    # 存下 adapter 的設定，之後載入 adapter 時需要
    pathlib.Path(a.adapter_path).mkdir(parents=True, exist_ok=True)
    config = {"fine_tune_type": "lora", "num_layers": a.num_layers, "lora_parameters": lora}
    ckpt = read_checkpoint(a.adapter_path) if a.resume else None
    if not ckpt and a.init_adapter:
        initialize_adapter(model, a.init_adapter, config)
    with open(f"{a.adapter_path}/adapter_config.json", "w") as f:
        json.dump(config, f)

    # 續訓：載入上次存下的 adapter 參數與 Adam 狀態，只訓練剩下的步數
    optimizer = optim.Adam(learning_rate=a.lr)
    done, seconds = (ckpt["done"], ckpt["seconds"]) if ckpt else (0, 0)
    if ckpt:
        load_checkpoint(a.adapter_path, model, optimizer, done)
        print(f"resume from step {done}", flush=True)

    def batches(dataset, batch_size, max_seq_length, loop=False, **kw):
        if loop:  # 訓練
            return train_batches(dataset, batch_size, max_seq_length, skip=done)
        return iterate_batches(dataset, batch_size, max_seq_length, **kw)  # 算驗證 loss

    def save(it, elapsed):
        save_checkpoint(a.adapter_path, model, optimizer, it, elapsed)

    final = pathlib.Path(a.adapter_path) / "adapters.safetensors"
    pending = final.with_name("pending.safetensors")
    args = TrainingArgs(
        batch_size=a.batch_size,
        iters=a.iters - done,
        val_batches=-1,
        steps_per_report=a.report,
        steps_per_eval=a.eval_every,
        steps_per_save=10**9,  # 只在訓練結束時存檔
        max_seq_length=2048,
        adapter_file=str(pending),
        grad_checkpoint=True,
    )
    log = Log(save, done, seconds)
    if done == a.iters:
        mx.save_safetensors(str(pending), dict(tree_flatten(model.trainable_parameters())))
    else:
        train(
            model=model,
            optimizer=optimizer,
            train_dataset=CacheDataset(train_set),
            val_dataset=CacheDataset(valid_set),
            args=args,
            iterate_batches=batches,
            training_callback=log,
        )
    pending.replace(final)
    # 訓練完成：最後的 adapter 已存成 adapters.safetensors，續訓用的存檔可以刪掉
    if os.path.exists(f"{a.adapter_path}/ckpt.json"):
        remove_checkpoint(a.adapter_path, read_checkpoint(a.adapter_path)["done"])
        os.remove(f"{a.adapter_path}/ckpt.json")
    print(f"total {log.elapsed()}s, peak memory {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
