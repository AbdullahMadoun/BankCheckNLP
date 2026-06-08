"""OCR cropped check fields with an OpenRouter vision model.

This uses precomputed CV boxes from codex_pilot/cv_results_v2.json and sends
the courtesy/legal crops separately. It is intentionally text-only OCR, no bbox.
"""
import argparse
import base64
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


PROMPTS = {
    "courtesy": (
        "This is a cropped numeric amount field from a Saudi bank check. "
        "Read exactly the Arabic-Indic digits and any visible markers such as #, *, X, =, or decimal separators. "
        "Return ONLY the text. If unreadable, return UNREADABLE."
    ),
    "legal": (
        "This is a cropped handwritten Arabic legal amount field from a Saudi bank check. "
        "Read exactly the handwritten Arabic amount text. Do not translate. Do not normalize. "
        "Return ONLY the text. If unreadable, return UNREADABLE."
    ),
}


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


def crop_field(image_id, field, boxes, crop_dir):
    image = Image.open(check_path(image_id)).convert("RGB")
    key = "courtesy_box" if field == "courtesy" else "legal_box"
    x1, y1, x2, y2 = boxes[image_id][key]
    # Small margin helps OCR without including too much neighboring template text.
    margin = 8
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(image.width, x2 + margin)
    y2 = min(image.height, y2 + margin)
    crop = image.crop((x1, y1, x2, y2))
    # Upscale crops for OCR; preserve aspect and avoid interpolation artifacts.
    crop = ImageOps.expand(crop, border=10, fill="white")
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS)
    crop_dir.mkdir(parents=True, exist_ok=True)
    out = crop_dir / f"{image_id}_{field}.png"
    crop.save(out)
    return out, [x1, y1, x2, y2]


def ocr_crop(model, api_key, image_path, field):
    image = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode()
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                    {"type": "text", "text": PROMPTS[field]},
                ],
            }
        ],
        "temperature": 0,
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "NLP_Project crop OCR pilot",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        response = json.loads(resp.read())
    raw = response["choices"][0]["message"]["content"].strip()
    usage = response.get("usage", {})
    return raw, {
        "input": usage.get("prompt_tokens", 0),
        "output": usage.get("completion_tokens", 0),
    }


def safe_task(model, api_key, image_id, field, boxes, crop_dir):
    started = time.time()
    try:
        crop_path, crop_box = crop_field(image_id, field, boxes, crop_dir)
        text, tokens = ocr_crop(model, api_key, crop_path, field)
        print(
            f"[OK ] {image_id} {field:<8} {time.time()-started:5.1f}s "
            f"in={tokens['input']} out={tokens['output']} text={text[:60]}",
            flush=True,
        )
        return image_id, field, {
            "text": text,
            "tokens": tokens,
            "crop_path": str(crop_path.relative_to(ROOT)),
            "crop_box": crop_box,
        }
    except Exception as exc:
        print(f"[ERR] {image_id} {field:<8} {time.time()-started:5.1f}s {exc}", flush=True)
        return image_id, field, {"error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_ids", nargs="+")
    parser.add_argument("--model", default="baidu/qianfan-ocr-fast:free")
    parser.add_argument("--boxes", default="codex_pilot/cv_results_v2.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--parallel", type=int, default=5)
    args = parser.parse_args()

    api_key = load_env().get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY missing from .env")
    boxes = json.loads((ROOT / args.boxes).read_text())
    crop_dir = ROOT / "codex_pilot" / "qianfan_ocr_crops"

    print(f"[RUN] model={args.model} crops={len(args.image_ids) * 2}", flush=True)
    results = {image_id: {"model": args.model} for image_id in args.image_ids}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = []
        for image_id in args.image_ids:
            for field in ("courtesy", "legal"):
                futures.append(executor.submit(safe_task, args.model, api_key, image_id, field, boxes, crop_dir))
        for future in as_completed(futures):
            image_id, field, result = future.result()
            results[image_id][field] = result

    out_path = ROOT / args.out
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    ok = [
        field
        for item in results.values()
        for field in (item.get("courtesy"), item.get("legal"))
        if field and "error" not in field
    ]
    total_in = sum(item["tokens"]["input"] for item in ok)
    total_out = sum(item["tokens"]["output"] for item in ok)
    print(f"[DONE] ok={len(ok)}/{len(args.image_ids)*2} elapsed={time.time()-started:.1f}s")
    print(f"[SAVE] {out_path}")
    print(f"[TOKENS] in={total_in} out={total_out} model_is_free_on_openrouter")


if __name__ == "__main__":
    main()
