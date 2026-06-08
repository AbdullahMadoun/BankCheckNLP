"""Run an OpenRouter vision model on selected check images.

Example:
  python3 openrouter_vl_batch.py \
    --model mistralai/mistral-small-2603 \
    --out codex_pilot/mistral_small_2603_5.json \
    ac00042 ac00328 ac00754 ac01203 ac01580
"""
import argparse
import base64
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = """You are looking at a Saudi Arabian bank check image. The image is {W} pixels wide and {H} pixels tall.

Locate two regions and return them as JSON with absolute pixel coordinates.

1. courtesy_amount: the numeric amount on the right side, written in Arabic-Indic
   digits (٠-٩), often with #, *, =, or X markers, inside or near the bordered
   "S.R." / "ريال" box.
2. legal_amount: the handwritten Arabic words on the "The amount of / المبلغ"
   line in the middle of the check.

For each region:
- bbox_2d: [x1, y1, x2, y2] in ABSOLUTE PIXEL coordinates of the {W}x{H} image.
- text: exactly what is written, in Arabic script. Empty string if unreadable.

Return ONLY this JSON object, no prose, no markdown:
{{"courtesy_amount":{{"bbox_2d":[x1,y1,x2,y2],"text":"..."}},"legal_amount":{{"bbox_2d":[x1,y1,x2,y2],"text":"..."}}}}
"""


def load_env():
    env = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    return env


def check_path(image_id):
    for suffix in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
        path = ROOT / "CheckImages" / f"{image_id}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(image_id)


def request_model(model, api_key, image_id, use_json_object=True):
    image = Image.open(check_path(image_id)).convert("RGB")
    width, height = image.size
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    image_b64 = base64.b64encode(buf.getvalue()).decode()

    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": PROMPT.format(W=width, H=height)},
                ],
            }
        ],
        "temperature": 0,
    }
    if use_json_object:
        body["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "NLP_Project check annotation pilot",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        response = json.loads(resp.read())

    raw = response["choices"][0]["message"]["content"].strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    data = json.loads(raw)
    usage = response.get("usage", {})
    data["file"] = image_id
    data["size"] = [width, height]
    data["tokens"] = {
        "input": usage.get("prompt_tokens", 0),
        "output": usage.get("completion_tokens", 0),
    }
    data["model"] = model
    return data


def annotate(model, api_key, image_id):
    try:
        return request_model(model, api_key, image_id, use_json_object=True)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        if exc.code in (400, 422) and "response_format" in body:
            return request_model(model, api_key, image_id, use_json_object=False)
        raise RuntimeError(f"HTTP {exc.code}: {body[:500]}") from exc


def safe_annotate(model, api_key, image_id):
    started = time.time()
    try:
        result = annotate(model, api_key, image_id)
        elapsed = time.time() - started
        tokens = result["tokens"]
        print(
            f"[OK ] {image_id} {elapsed:5.1f}s "
            f"in={tokens['input']} out={tokens['output']}",
            flush=True,
        )
        return image_id, result
    except Exception as exc:
        elapsed = time.time() - started
        print(f"[ERR] {image_id} {elapsed:5.1f}s {type(exc).__name__}: {exc}", flush=True)
        return image_id, {"error": str(exc), "model": model}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_ids", nargs="+")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    parser.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    args = parser.parse_args()

    api_key = load_env().get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY missing from .env")

    print(f"[RUN] model={args.model} images={len(args.image_ids)}", flush=True)
    started = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = {
            executor.submit(safe_annotate, args.model, api_key, image_id): image_id
            for image_id in args.image_ids
        }
        for future in as_completed(futures):
            image_id, result = future.result()
            results[image_id] = result

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    ok = [r for r in results.values() if "error" not in r]
    total_in = sum(r.get("tokens", {}).get("input", 0) for r in ok)
    total_out = sum(r.get("tokens", {}).get("output", 0) for r in ok)
    cost = total_in / 1e6 * args.price_in + total_out / 1e6 * args.price_out
    print(f"[DONE] ok={len(ok)}/{len(results)} elapsed={time.time()-started:.1f}s")
    print(f"[SAVE] {out_path}")
    print(f"[COST] tokens in={total_in} out={total_out} cost=${cost:.5f}")


if __name__ == "__main__":
    main()
