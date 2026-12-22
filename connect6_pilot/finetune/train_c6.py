"""用 mlx-lm 的訓練迴圈做 LoRA 微調；提示詞與基礎模型測試完全相同。"""

import argparse
import json
import time

import mlx.core as mx
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters


class RawDataset:
    """直接用原始字串編碼；offset 之前（題目部分）不算 loss。"""

    def __init__(self, path, tokenizer):
        self._data = [json.loads(line) for line in open(path)]
        self.tok = tokenizer

    def process(self, d):
        prompt = self.tok.encode(d["prompt"], add_special_tokens=False)
        full = self.tok.encode(d["prompt"] + d["completion"], add_special_tokens=False)
        return (full, len(prompt))

    def __getitem__(self, i):
        return self._data[i]

    def __len__(self):
        return len(self._data)


class Log(TrainingCallback):
    def __init__(self):
        self.t0 = time.time()

    def on_train_loss_report(self, info):
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}
                         | {"elapsed_s": round(time.time() - self.t0)}), flush=True)

    def on_val_loss_report(self, info):
        print("VAL", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--report", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--data", default="data")
    a = ap.parse_args()

    mx.random.seed(0)
    model, tok = load(a.model)
    model.freeze()
    linear_to_lora_layers(model, a.num_layers, {"rank": a.rank, "dropout": 0.0, "scale": 2.0})
    print_trainable_parameters(model)
    train_set = RawDataset(f"{a.data}/train.jsonl", tok)
    valid_set = RawDataset(f"{a.data}/valid.jsonl", tok)
    print("tokens per example:", len(train_set.process(train_set[0])[0]))
    args = TrainingArgs(batch_size=a.batch_size, iters=a.iters, val_batches=-1, steps_per_report=a.report,
                        steps_per_eval=a.eval_every, steps_per_save=10**9, max_seq_length=2048,
                        adapter_file=f"{a.adapter_path}/adapters.safetensors", grad_checkpoint=True)
    import pathlib
    pathlib.Path(a.adapter_path).mkdir(parents=True, exist_ok=True)
    json.dump({"fine_tune_type": "lora", "num_layers": a.num_layers,
               "lora_parameters": {"rank": a.rank, "dropout": 0.0, "scale": 2.0}},
              open(f"{a.adapter_path}/adapter_config.json", "w"))
    t = time.time()
    train(model=model, optimizer=optim.Adam(learning_rate=a.lr), train_dataset=CacheDataset(train_set),
          val_dataset=CacheDataset(valid_set), args=args, training_callback=Log())
    print(f"total {time.time() - t:.0f}s, peak memory {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
