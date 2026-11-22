"""
Step 3: talk to BINE.

  python server.py            # then open http://localhost:8000
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from tokenizers import Tokenizer

from bine.model import Bine, BineConfig
from bine.router import is_identity_question
from train import pick_device

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8000))

device = pick_device()
tok = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))


def load(name):
    p = os.path.join(ROOT, "checkpoints", name)
    if not os.path.exists(p):
        return None, None
    state = torch.load(p, map_location="cpu")
    m = Bine(BineConfig(**state["config"]))
    m.load_state_dict(state["model"])
    m.to(device).eval()
    return m, state


chat_model, state = load("bine_chat.pt")
if chat_model is None:
    chat_model, state = load("bine_pretrain.pt")
if chat_model is None:
    raise SystemExit("No trained BINE found. Run train.py first.")
CHAT_MODE = state.get("stage") in ("chat", "identity")
id_model, _ = load("bine_identity.pt")   # answers "who are you?" questions
INFO = {"checkpoint": state["stage"] + (" + identity" if id_model else ""), "step": state["step"],
        "params": f"{chat_model.num_params()/1e6:.0f}M", "device": device.upper(), "chat": CHAT_MODE}
del state
lock = threading.Lock()
T = {n: tok.token_to_id(f"<|{n}|>") for n in ("user", "assistant", "system", "end", "eot")}


def build_prompt(messages):
    if not CHAT_MODE:   # pretrained-only BINE just continues text
        return tok.encode(messages[-1]["content"]).ids, {T["eot"]}
    ids = []
    for m in messages:
        role = "assistant" if m["role"] == "assistant" else "user"
        ids += [T[role]] + tok.encode(m["content"]).ids + [T["end"]]
    ids.append(T["assistant"])
    return ids, {T["end"], T["eot"]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/info":
            body = json.dumps(INFO).encode()
            ctype = "application/json"
        else:
            with open(os.path.join(ROOT, "web", "index.html"), "rb") as f:
                body = f.read()
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/chat":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids, stop = build_prompt(req["messages"])
        about_me = id_model is not None and is_identity_question(req["messages"][-1]["content"])
        model = id_model if about_me else chat_model
        temperature = 0.0 if about_me else float(req.get("temperature", 0.7))
        max_new = max(1, min(int(req.get("max_tokens", 250)), model.cfg.context - 16))
        ids = ids[-(model.cfg.context - max_new):]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with lock:
            out, sent = [], ""
            x = torch.tensor([ids], device=device)
            try:
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                    for t in model.generate(x, max_new=max_new,
                                            temperature=temperature,
                                            stop_ids=stop):
                        out.append(t)
                        text = tok.decode(out)
                        if text.endswith("�"):
                            continue   # wait for the rest of a multi-byte character
                        self.wfile.write(f"data: {json.dumps({'t': text[len(sent):]})}\n\n".encode())
                        self.wfile.flush()
                        sent = text
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass


if __name__ == "__main__":
    print(f"BINE ({INFO['params']} params, {INFO['checkpoint']}) on {device.upper()}")
    print(f"Open http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
