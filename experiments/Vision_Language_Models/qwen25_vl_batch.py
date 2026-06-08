"""Run Qwen2.5-VL-72B-Instruct via OpenRouter on selected check images.

Example:
  python3 qwen25_vl_batch.py --out codex_pilot/qwen25_retry_5.json ac00042 ac00328
"""
import argparse
import base64
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
MODEL = "qwen/qwen2.5-vl-72b-instruct"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
PRICE_IN = 0.25
PRICE_OUT = 0.75

PROMPT = """You are looking at a Saudi Arabian bank check image. The image is {W} pixels wide and {H} pixels tall.

Locate two regions and return them as JSON with absolute pixel coordinates.

1. courtesy_amount: the printed numeric amount on the right side, in Arabic-Indic
   digits (٠-٩), often with # or * markers, inside a bordered box near "S.R." / "ريال".
2. legal_amount: the handwritten Arabic words on the "The amount of / المبلغ"
   line in the middle of the check (e.g. "ألفين وخمسمائة ريال لا غير").

For each region:
- bbox_2d: [x1, y1, x2, y2] in ABSOLUTE PIXEL coordinates of the {W}x{H} image.
  Tight on the ink only.
  x1, x2 must be between 0 and {W}. y1, y2 must be between 0 and {H}.
- text: exactly what is written, in Arabic script. Empty string if unreadable.

Return ONLY this JSON object, no prose, no markdown fences:
{{"courtesy_amount":{{"bbox_2d":[x1,y1,x2,y2],"text":"..."}},"legal_amount":{{"bbox_2d":[x1,y1,x2,y2],"text":"..."}}}}
"""


def load_env():
    env_path = ROOT / ".env"
    env = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def image_path(image_id):
    for suffix in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
        candidate = ROOT / "CheckImages" / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no CheckImages file found for {image_id}")


def annotate(image_id, api_key):
    img = Image.open(image_path(image_id)).convert("RGB")
    width, height = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                    },
                    {"type": "text", "text": PROMPT.format(W=width, H=height)},
                ],
            }
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        response = json.loads(resp.read())

    raw = response["choices"][0]["message"]["content"].strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    data = json.loads(raw)
    usage = response.get("usage", {})
    data["file"] = image_id
    data["size"] = [width, height]
    data["tokens"] = {
        "input": usage.get("prompt_tokens", 0),
        "output": usage.get("completion_tokens", 0),
    }
    return data


def safe_annotate(image_id, api_key):
    started = time.time()
    try:
        result = annotate(image_id, api_key)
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
        return image_id, {"error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_ids", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--parallel", type=int, default=5)
    args = parser.parse_args()

    api_key = load_env().get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY missing from .env")

    print(f"[RUN] model={MODEL} images={len(args.image_ids)}", flush=True)
    started = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = {
            executor.submit(safe_annotate, image_id, api_key): image_id
            for image_id in args.image_ids
        }
        for future in as_completed(futures):
            image_id, result = future.result()
            results[image_id] = result

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    ok = [r for r in results.values() if "error" not in r]
    total_in = sum(r["tokens"]["input"] for r in ok)
    total_out = sum(r["tokens"]["output"] for r in ok)
    cost = total_in / 1e6 * PRICE_IN + total_out / 1e6 * PRICE_OUT
    print(f"[DONE] ok={len(ok)}/{len(results)} elapsed={time.time()-started:.1f}s")
    print(f"[SAVE] {out_path}")
    print(f"[COST] tokens in={total_in} out={total_out} cost=${cost:.5f}")


if __name__ == "__main__":
    main()
