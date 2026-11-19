"""Ask an OpenAI vision model for one map's cost function (step 6), through the API.

This is the only part of step 6 that uses the network. It writes the two images and the prompt
(``terrainpath.vlm.make_inputs``), sends them in one request, saves the answer as received, and
reads it back (``terrainpath.vlm.ingest``): the cost picture, the result page and the 3D page.

The request goes to the Responses API in background mode: the job is submitted, then checked every
few seconds with short requests until it is done. A long-thinking model then never leaves one
connection idle for minutes (the first try, a single Chat Completions request, timed out after 15).

The key is read from ``OPENAI_API_KEY`` in the environment, or else from ``.env`` (git-ignored). It is
never printed or written anywhere. The request holds only the prompt and the two images; the
images are named ``height.png`` and ``obstacle.png``, so nothing in it names the place.

    uv run python scripts/run_vlm.py data/kart10/candidates/UCSD_04/UCSD data/vlm_function/UCSD_04
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terrainpath import vlm as V  # noqa: E402
from terrainpath.config import load_config  # noqa: E402

API_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-5.5-2026-04-23"
POLL_S = 10.0
MAX_WAIT_S = 3600.0


def load_key(env_path) -> str:
    """``OPENAI_API_KEY`` from the environment, or from the ``.env`` file."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    path = Path(env_path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.*?)\s*$", line)
            if m:
                key = m.group(1).strip().strip('"').strip("'")
    if not key:
        raise SystemExit(f"no OPENAI_API_KEY in the environment or in {path}")
    return key


def build_payload(prompt: str, images: dict, model: str, reasoning_effort: str | None = None,
                  max_output_tokens: int = 32000) -> dict:
    """One user message: the prompt, then each image after a line giving its name. ``images``
    maps the name the prompt uses to the PNG's bytes. Background mode, so the job is polled."""
    content = [{"type": "input_text", "text": prompt}]
    for name, png in images.items():
        content.append({"type": "input_text", "text": f"{name}:"})
        content.append({"type": "input_image", "detail": "high",
                        "image_url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")})
    payload = {"model": model, "input": [{"role": "user", "content": content}],
               "max_output_tokens": int(max_output_tokens), "background": True, "store": True}
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    return payload


def estimate_input_tokens(prompt: str, images: dict, per_image: int = 2500) -> int:
    """A deliberately high estimate of the request's input tokens: 3 characters per text token and
    ``per_image`` for each image (a high-detail image costs about 2000 at most)."""
    return len(prompt) // 3 + per_image * len(images) + 100


def reply_text(resp: dict) -> str:
    """The text of every output message in a finished response, joined."""
    parts = [c.get("text", "") for item in resp.get("output", []) if item.get("type") == "message"
             for c in item.get("content", []) if c.get("type") == "output_text"]
    return "".join(parts)


def _request(url: str, key: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="GET" if payload is None else "POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(body)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise SystemExit(f"the API refused the request ({e.code}): {body}") from None


def call(payload: dict, key: str) -> dict:
    """Submit in background mode and wait for the job to finish."""
    resp = _request(API_URL, key, payload)
    rid = resp["id"]
    print(f"submitted {rid}", flush=True)
    t0 = time.time()
    last = None
    while resp.get("status") in ("queued", "in_progress"):
        if time.time() - t0 > MAX_WAIT_S:
            raise SystemExit(f"still {resp.get('status')} after {MAX_WAIT_S / 60:.0f} minutes; response {rid}")
        time.sleep(POLL_S)
        try:
            resp = _request(f"{API_URL}/{rid}", key)
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  check failed ({e}); trying again", flush=True)
            continue
        if resp.get("status") != last:
            last = resp.get("status")
            print(f"  {last} after {time.time() - t0:.0f} s", flush=True)
    if resp.get("status") != "completed":
        why = (resp.get("incomplete_details") or {}).get("reason") or (resp.get("error") or {}).get("message")
        raise SystemExit(f"the response ended {resp.get('status')}: {why}; response {rid}")
    return resp


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("candidate", help="a candidate map folder, e.g. data/kart10/candidates/UCSD_04/UCSD")
    p.add_argument("out_dir")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--reasoning-effort", default=None, help="low, medium or high (default: the model's own)")
    p.add_argument("--max-output-tokens", type=int, default=32000)
    p.add_argument("--max-context-tokens", type=int, default=250_000,
                   help="input plus output stays under this; the output cap is lowered to fit")
    p.add_argument("--env", default=".env")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--override", default="configs/kart_tenth.yaml")
    args = p.parse_args(argv)

    cand, out = Path(args.candidate), Path(args.out_dir)
    cfg = load_config(args.config, args.override)
    key = load_key(args.env)
    prompt = V.make_inputs(cand, out, given_dir="", length_m=cfg.kart.length_m)
    images = {name: (out / name).read_bytes() for name in ("height.png", "obstacle.png")}
    est_in = estimate_input_tokens(prompt, images)
    room = args.max_context_tokens - est_in
    if room <= 0:
        raise SystemExit(f"the input alone is about {est_in} tokens, over the {args.max_context_tokens} limit")
    max_out = min(args.max_output_tokens, room)
    print(f"input about {est_in} tokens; output capped at {max_out}; "
          f"context stays under {args.max_context_tokens}", flush=True)
    payload = build_payload(prompt, images, args.model, args.reasoning_effort, max_out)

    print(f"asking {args.model} about {cand.parent.name} ...", flush=True)
    t0 = time.time()
    resp = call(payload, key)
    seconds = time.time() - t0
    reply = reply_text(resp)
    usage = resp.get("usage") or {}
    run_info = {"model": resp.get("model", args.model),
                "reasoning effort": ((resp.get("reasoning") or {}).get("effort") or args.reasoning_effort
                                     or "model default"),
                "input tokens": usage.get("input_tokens"), "output tokens": usage.get("output_tokens"),
                "of which reasoning": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                "seconds": round(seconds, 1),
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    lines = [f"{k}: {v}" for k, v in run_info.items()] + [f"response id: {resp.get('id')}"]
    (out / "api_call.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    try:
        res = V.ingest(cand, out, reply, cfg, f"{cand.parent.name}: model's cost function", run_info)
    except (ValueError, KeyError) as e:
        print(f"the reply could not be read: {e}\nit is saved in {out / 'reply.txt'}")
        return 1
    print(f"{res['functions']} functions in {res['terms']} terms: "
          + ", ".join(f"{k} x{v}" for k, v in res["by_name"].items()))
    print(f"mean cost on free ground {res['mean_off_obstacles']:.2f}, on obstacle cells {res['mean_on_obstacles']:.2f}")
    print(f"wrote {', '.join(res['files'])} in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
