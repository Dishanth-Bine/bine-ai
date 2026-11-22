# BINE — an AI model built from scratch

Every part of BINE is its own: the transformer design (`bine/model.py`), the tokenizer
(trained by `prepare.py`), and the weights (trained by `train.py`). It does not use any other
company's model.

## How BINE is made (same 3 steps as Claude / ChatGPT, just smaller)

| Step | Command (run in Git Bash inside this folder) | What happens |
|---|---|---|
| 0. Setup | `source .venv/Scripts/activate` | turns on BINE's Python environment |
| 1. Data | `python prepare.py` | downloads text, trains BINE's tokenizer, converts text to numbers |
| 2a. Pretrain | `python train.py --stage pretrain` | BINE reads ~150M tokens (about 7 hours on your laptop) of educational text and learns language |
| 2b. Chat | `python train.py --stage chat` | BINE practises conversations and learns to answer like an assistant |
| 2c. Identity | `python train.py --stage identity` | BINE learns its name + creator (identity.json) |
| 3. Talk | `python server.py` then open http://localhost:8000 | BINE's chat app |

Training can be stopped with **Ctrl+C** at any time. Run the same command again to continue.

## Make BINE yours
- `identity.json`: who BINE says it is and who made it. After editing, run
  `python prepare.py --only-chat` and then `python train.py --stage chat` again.

## Make BINE smarter (bigger)
`python train.py --stage pretrain --size medium --tokens 2e9` on a free Kaggle/Colab GPU.
Sizes: tiny (6M), small (30M, default), medium (90M), large (310M parameters).
More parameters + more data = smarter. That's the whole secret of the big labs.

## Files
- `bine/model.py`: BINE's brain (transformer: RoPE, RMSNorm, SwiGLU attention blocks)
- `prepare.py`: data + tokenizer
- `train.py`: training loop (AdamW, cosine learning rate, bf16, checkpoints)
- `server.py` + `web/index.html`: chat app. Uses two BINEs: `bine/router.py` sends "who are you?"-type questions to the identity BINE, everything else to the chat BINE (a 30M model is too small to do both without saying its name everywhere)
- `checkpoints/`: BINE's trained weights (don't delete!)
