"""
Step 1: get the data ready.

  python prepare.py            # download, build tokenizer, tokenize everything

What it does:
  1. downloads FineWeb-Edu  (educational web pages)  -> teaches English + knowledge
  2. downloads smol-smoltalk (chat conversations)     -> teaches BINE to chat
  3. trains BINE's OWN tokenizer (how text is split into pieces)
  4. turns all text into token numbers saved in data/*.bin
"""
import argparse
import json
import os
import urllib.request

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HF = "https://huggingface.co/datasets"
PRETRAIN_URL = f"{HF}/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"
CHAT_URL = f"{HF}/HuggingFaceTB/smol-smoltalk/resolve/main/data/train-00000-of-00004.parquet"

SPECIAL = ["<|pad|>", "<|eot|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


def download(url, path):
    if os.path.exists(path):
        print(f"  already have {os.path.basename(path)}")
        return
    print(f"  downloading {os.path.basename(path)} ...")
    tmp = path + ".part"

    def hook(n, bs, total):
        if total > 0 and n % 200 == 0:
            print(f"    {min(100, n * bs * 100 // total)}%", end="\r", flush=True)

    urllib.request.urlretrieve(url, tmp, hook)
    os.replace(tmp, path)
    print("    done        ")


def iter_pretrain_text(path, max_chars=None):
    pf = pq.ParquetFile(path)
    seen = 0
    for i in range(pf.num_row_groups):
        for t in pf.read_row_group(i, columns=["text"]).column("text").to_pylist():
            yield t
            seen += len(t)
            if max_chars and seen >= max_chars:
                return


def load_identity():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "identity.json"), encoding="utf-8") as f:
        return json.load(f)


def chat_conversations(path):
    ident = load_identity()
    bad = ("smollm", "hugging face", "huggingface")
    for msgs in pq.read_table(path, columns=["messages"]).column("messages").to_pylist():
        if any(any(b in (m.get("content") or "").lower() for b in bad) for m in msgs):
            continue   # drop chats where the model claims to be someone else
        yield msgs
    # BINE's identity: repeated so it sticks
    for q, a in identity_pairs(ident):
        for _ in range(10):
            yield [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def identity_pairs(ident=None):
    """Every (question, answer) combination from identity.json."""
    ident = ident or load_identity()
    pairs = []
    for ex in ident["examples"]:
        qs = ex["q"] if isinstance(ex["q"], list) else [ex["q"]]
        As = ex["a"] if isinstance(ex["a"], list) else [ex["a"]]
        pairs += [(q, a) for q in qs for a in As]
    return pairs


def build_tokenizer(pretrain_path, vocab_size):
    print("Training BINE's tokenizer ...")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train_from_iterator(iter_pretrain_text(pretrain_path, max_chars=60_000_000), trainer)
    tok.save(os.path.join(DATA, "tokenizer.json"))
    print(f"  vocab size {tok.get_vocab_size()}")
    return tok


def tokenize_pretrain(tok, path, max_tokens):
    out_path = os.path.join(DATA, "pretrain.bin")
    eot = tok.token_to_id("<|eot|>")
    print(f"Tokenizing pretraining text (up to {max_tokens/1e6:.0f}M tokens) ...")
    total = 0
    batch = []
    with open(out_path, "wb") as f:
        def flush():
            nonlocal total
            for enc in tok.encode_batch(batch):
                arr = np.array(enc.ids + [eot], dtype=np.uint16)
                arr.tofile(f)
                total += len(arr)
            batch.clear()
        for text in iter_pretrain_text(path):
            batch.append(text)
            if len(batch) == 2000:
                flush()
                print(f"  {total/1e6:.0f}M tokens", end="\r", flush=True)
                if total >= max_tokens:
                    break
        if batch and total < max_tokens:
            flush()
    print(f"  saved {total/1e6:.1f}M tokens -> data/pretrain.bin")


def format_chat(tok, msgs):
    """Returns (ids, mask). mask=1 only on the assistant's words: BINE learns to answer, not to ask."""
    sid = {r: tok.token_to_id(f"<|{r}|>") for r in ("system", "user", "assistant")}
    end = tok.token_to_id("<|end|>")
    ids, mask = [], []
    for m in msgs:
        role = m.get("role")
        if role not in sid:
            continue
        body = tok.encode(m.get("content") or "").ids + [end]
        ids += [sid[role]]
        mask += [0]
        ids += body
        mask += [1 if role == "assistant" else 0] * len(body)
    ids.append(tok.token_to_id("<|eot|>"))
    mask.append(0)
    return ids, mask


def tokenize_chat(tok, path):
    print("Tokenizing chat conversations ...")
    n = total = 0
    with open(os.path.join(DATA, "chat.bin"), "wb") as fi, open(os.path.join(DATA, "chat_mask.bin"), "wb") as fm:
        for msgs in chat_conversations(path):
            ids, mask = format_chat(tok, msgs)
            np.array(ids, dtype=np.uint16).tofile(fi)
            np.array(mask, dtype=np.uint8).tofile(fm)
            n += 1
            total += len(ids)
            if n % 20000 == 0:
                print(f"  {n} conversations", end="\r", flush=True)
    print(f"  {n} conversations, {total/1e6:.1f}M tokens -> data/chat.bin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--max-tokens", type=float, default=400e6, help="pretraining tokens to keep")
    ap.add_argument("--only-chat", action="store_true", help="redo just the chat data (after editing identity.json)")
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)

    print("Downloading data ...")
    pre = os.path.join(DATA, "fineweb_edu.parquet")
    chat = os.path.join(DATA, "smoltalk.parquet")
    if not a.only_chat:
        download(PRETRAIN_URL, pre)
    download(CHAT_URL, chat)

    tok_path = os.path.join(DATA, "tokenizer.json")
    if a.only_chat and os.path.exists(tok_path):
        tok = Tokenizer.from_file(tok_path)
    else:
        tok = build_tokenizer(pre, a.vocab)
        tokenize_pretrain(tok, pre, int(a.max_tokens))
    tokenize_chat(tok, chat)
    print("\nData ready. Next:  python train.py --stage pretrain")


if __name__ == "__main__":
    main()
