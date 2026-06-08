import os, io, json, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from google import genai
from google.genai import types

# Load API key from .env
env = {}
for line in Path('.env').read_text().splitlines():
    if '=' in line and not line.strip().startswith('#'):
        k, v = line.split('=', 1)
        env[k.strip()] = v.strip()

client = genai.Client(api_key=env['GENAI_API_KEY'])

MODEL = "gemini-flash-latest"  # Gemini Flash 3.1

PROMPT = """You are looking at an Arabic bank check.

Find these two regions:
1. COURTESY AMOUNT (right side): the bordered box containing the amount written
   in digits, near "S.R." / "ريال". Digits are usually Arabic-Indic (٠١٢٣٤٥٦٧٨٩).
2. LEGAL AMOUNT (center/left): the handwritten Arabic words on the
   "The amount of / المبلغ" line, e.g. "ألفين وخمسمائة ريال لا غير".

For each region return:
- box_2d: [y_min, x_min, y_max, x_max] normalized to a 0-1000 scale
  (y first, x second — the standard Gemini spatial format).
- text: EXACTLY what is written in the image, in Arabic script.
  Do NOT translate, do NOT normalize, do NOT guess — copy what you see.
  Keep Arabic-Indic digits as Arabic-Indic. Keep separators like '#' if present.
  If a region is unreadable, set text to "".

Return ONLY the JSON object — no prose, no markdown fences."""

SCHEMA = {
    "type": "object",
    "properties": {
        "courtesy_amount": {
            "type": "object",
            "properties": {
                "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "text":   {"type": "string"},
            },
            "required": ["box_2d", "text"],
        },
        "legal_amount": {
            "type": "object",
            "properties": {
                "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "text":   {"type": "string"},
            },
            "required": ["box_2d", "text"],
        },
    },
    "required": ["courtesy_amount", "legal_amount"],
}


def n2p(box, W, H):
    """[y1,x1,y2,x2] on 0-1000 -> [x1,y1,x2,y2] in pixels."""
    y1, x1, y2, x2 = box
    return [int(x1 / 1000 * W), int(y1 / 1000 * H),
            int(x2 / 1000 * W), int(y2 / 1000 * H)]


def annotate(fname):
    img = Image.open(f'CheckImages/{fname}.tif').convert('RGB')
    W, H = img.size
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=92)
    img_bytes = buf.getvalue()

    resp = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type='image/jpeg'),
            PROMPT,
        ],
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=SCHEMA,
        ),
    )

    data = json.loads(resp.text)
    data['courtesy_amount']['box_px'] = n2p(data['courtesy_amount']['box_2d'], W, H)
    data['legal_amount']['box_px']    = n2p(data['legal_amount']['box_2d'], W, H)
    data['file'] = fname
    data['size'] = [W, H]
    usage = resp.usage_metadata
    data['tokens'] = {
        "input": usage.prompt_token_count,
        "output": usage.candidates_token_count,
    }
    return data


def safe_annotate(f):
    t0 = time.time()
    try:
        d = annotate(f)
        print(f"[OK ] {f} in {time.time()-t0:5.1f}s  "
              f"in={d['tokens']['input']} out={d['tokens']['output']}", flush=True)
        return f, d, None
    except Exception as e:
        print(f"[ERR] {f} in {time.time()-t0:5.1f}s  {type(e).__name__}: {e}", flush=True)
        return f, None, str(e)


if __name__ == '__main__':
    files = [f"ac{i:05d}" for i in range(5)]
    print(f"[RUN] model={MODEL}  parallel=5  files={files}", flush=True)
    t_start = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(safe_annotate, f): f for f in files}
        for fut in as_completed(futs):
            f, data, err = fut.result()
            if data is not None:
                results[f] = data
    print(f"[DONE] {len(results)}/5 ok in {time.time()-t_start:.1f}s", flush=True)
    Path('flash31_results.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2)
    )
    print("[SAVE] flash31_results.json", flush=True)
