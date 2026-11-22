"""
Step 2: teach BINE.

  python train.py --stage pretrain     # BINE reads lots of text, learns language + facts
  python train.py --stage chat         # BINE practises conversations, learns to answer
  python train.py --stage identity     # BINE learns its name and who made it

You can stop any time with Ctrl+C and run the same command again: it continues
from the last checkpoint in checkpoints/.
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from bine.model import SIZES, Bine, BineConfig

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
CKPT = os.path.join(ROOT, "checkpoints")

# which checkpoint each stage starts from, and its defaults
PREVIOUS = {"chat": "pretrain", "identity": "chat"}
DEFAULT_TOKENS = {"pretrain": 150e6, "chat": 20e6, "identity": 4e6}
DEFAULT_LR = {"pretrain": 1e-3, "chat": 2e-4, "identity": 1e-4}
TEST_PROMPTS = {"pretrain": ["The sun is"],
                "chat": ["What is photosynthesis?"],
                "identity": ["Who are you?", "Who created you?", "Are you ChatGPT?", "What is photosynthesis?"]}
NEXT = {"pretrain": "python train.py --stage chat",
        "chat": "python train.py --stage identity",
        "identity": "python server.py"}


def pick_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Batches:
    def __init__(self, stage, context, batch, device, tok=None, identity_mix=0.0):
        if stage == "pretrain":
            self.ids = np.memmap(os.path.join(DATA, "pretrain.bin"), dtype=np.uint16, mode="r")
            self.mask = None
        else:
            self.ids = np.memmap(os.path.join(DATA, "chat.bin"), dtype=np.uint16, mode="r")
            self.mask = np.memmap(os.path.join(DATA, "chat_mask.bin"), dtype=np.uint8, mode="r")
        n = len(self.ids)
        self.split = int(n * 0.99)      # last 1% kept aside to check progress honestly
        self.context, self.batch, self.device = context, batch, device
        self.tok, self.identity_mix = tok, identity_mix
        self.conv_starts = None
        if identity_mix:
            from prepare import identity_pairs
            self.pairs = identity_pairs()
            # start normal chats at the beginning of a conversation too, so BINE
            # doesn't learn "first message of a chat = say my name"
            eot = tok.token_to_id("<|eot|>")
            s = np.flatnonzero(np.asarray(self.ids[:self.split]) == eot) + 1
            self.conv_starts = s[s < self.split - context - 1]

    def identity_row(self):
        """One sequence made of BINE identity chats, each starting fresh like a real conversation."""
        from prepare import format_chat
        ids, mask = [], []
        while len(ids) < self.context + 1:
            q, a = random.choice(self.pairs)
            i, mk = format_chat(self.tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
            ids += i
            mask += mk
        ids, mask = ids[:self.context + 1], mask[:self.context + 1]
        return ids[:-1], ids[1:], mask[1:]

    def get(self, val=False):
        lo, hi = (self.split, len(self.ids)) if val else (0, self.split)
        if self.conv_starts is not None and not val:
            starts = np.random.choice(self.conv_starts, self.batch)
        else:
            starts = np.random.randint(lo, hi - self.context - 1, self.batch)
        x = np.stack([self.ids[s:s + self.context] for s in starts]).astype(np.int64)
        y = np.stack([self.ids[s + 1:s + 1 + self.context] for s in starts]).astype(np.int64)
        m = None
        if self.mask is not None:
            m = np.stack([self.mask[s + 1:s + 1 + self.context] for s in starts]).astype(np.int64)
            if self.identity_mix and not val:   # swap some rows for identity chats
                for r in range(self.batch):
                    if random.random() < self.identity_mix:
                        x[r], y[r], m[r] = self.identity_row()
            m = torch.from_numpy(m).to(self.device)
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device), m


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def sample(model, tok, device, prompt, chat):
    if chat:
        ids = [tok.token_to_id("<|user|>")] + tok.encode(prompt).ids + \
              [tok.token_to_id("<|end|>"), tok.token_to_id("<|assistant|>")]
        stop = {tok.token_to_id("<|end|>"), tok.token_to_id("<|eot|>")}
    else:
        ids = tok.encode(prompt).ids
        stop = {tok.token_to_id("<|eot|>")}
    x = torch.tensor([ids], device=device)
    out = list(model.generate(x, max_new=60, temperature=0.7, stop_ids=stop))
    model.train()
    return tok.decode(out)


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(CKPT, exist_ok=True)
    log = open(os.path.join(CKPT, "train.log"), "a", encoding="utf-8")

    class Tee:
        def write(self, t):
            sys.__stdout__.write(t)
            log.write(t)
            log.flush()

        def flush(self):
            sys.__stdout__.flush()
    sys.stdout = Tee()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "chat", "identity"], required=True)
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8, help="sequences per micro-batch (lower if out of memory)")
    ap.add_argument("--accum", type=int, default=8, help="micro-batches per step")
    ap.add_argument("--tokens", type=float, default=None, help="total tokens to train on")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--identity-mix", type=float, default=0.3, help="identity stage: share of rows that are identity chats")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    device = pick_device()
    torch.manual_seed(1337)
    tok = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
    ckpt_path = os.path.join(CKPT, f"bine_{a.stage}.pt")

    tokens = a.tokens or DEFAULT_TOKENS[a.stage]
    peak_lr = a.lr or DEFAULT_LR[a.stage]
    per_step = a.batch * a.accum * a.context
    total_steps = int(tokens // per_step)
    warmup = min(500, total_steps // 20) if a.stage == "pretrain" else min(50, total_steps // 5)
    eval_every = min(a.eval_every, max(10, total_steps // 3))

    step = 0
    state = base_state = None
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        cfg = BineConfig(**state["config"])
        step = state["step"]
        print(f"Resuming {a.stage} from step {step}")
    elif a.stage in PREVIOUS:
        prev = PREVIOUS[a.stage]
        base = os.path.join(CKPT, f"bine_{prev}.pt")
        if not os.path.exists(base):
            raise SystemExit(f"Run the {prev} stage first: python train.py --stage {prev}")
        base_state = torch.load(base, map_location="cpu")
        cfg = BineConfig(**base_state["config"])
        print(f"Starting {a.stage} training from the {prev} BINE (step {base_state['step']})")
    else:
        cfg = BineConfig(vocab_size=tok.get_vocab_size(), context=a.context, **SIZES[a.size])

    model = Bine(cfg)
    if state is not None:
        model.load_state_dict(state["model"])
    elif base_state is not None:
        model.load_state_dict(base_state["model"])
        del base_state
    model.to(device)

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=peak_lr, betas=(0.9, 0.95), fused=False)
    if state is not None and "opt" in state:
        opt.load_state_dict(state["opt"])
    del state

    train_model = torch.compile(model) if a.compile else model
    data = Batches("pretrain" if a.stage == "pretrain" else "chat", cfg.context, a.batch, device,
                   tok=tok, identity_mix=a.identity_mix if a.stage == "identity" else 0.0)
    amp = device in ("xpu", "cuda")
    print(f"BINE: {model.num_params()/1e6:.1f}M parameters on {device.upper()}")
    print(f"Training {a.stage}: {total_steps} steps x {per_step:,} tokens = {tokens/1e6:.0f}M tokens\n")

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "config": cfg.to_dict(), "step": step, "stage": a.stage}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    @torch.no_grad()
    def val_loss():
        model.eval()
        losses = []
        for _ in range(20):
            x, y, m = data.get(val=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                _, loss = model(x, y, loss_mask=m)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    model.train()
    t0 = time.time()
    try:
        while step < total_steps:
            lr = lr_at(step, total_steps, peak_lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            total = 0.0
            for _ in range(a.accum):
                x, y, m = data.get()
                with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                    _, loss = train_model(x, y, loss_mask=m)
                (loss / a.accum).backward()
                total += loss.item() / a.accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % 10 == 0:
                dt = time.time() - t0
                t0 = time.time()
                tps = 10 * per_step / dt
                left = (total_steps - step) * per_step / tps / 3600
                print(f"step {step}/{total_steps}  loss {total:.3f}  lr {lr:.1e}  "
                      f"{tps/1000:.1f}k tok/s  ~{left * 60:.0f} min left", flush=True)

            if step % eval_every == 0 or step == total_steps:
                print(f"\n== checkpoint step {step}: val loss {val_loss():.3f} ==")
                for q in TEST_PROMPTS[a.stage]:
                    print(f"  {q} -> {sample(model, tok, device, q, a.stage != 'pretrain')!r}")
                print()
                save()
                t0 = time.time()
    except KeyboardInterrupt:
        print("\nStopped. Saving ...")
    save()
    print(f"Saved {ckpt_path} at step {step}.")
    if step >= total_steps:
        print(f"Done! Next: {NEXT[a.stage]}")


if __name__ == "__main__":
    main()
