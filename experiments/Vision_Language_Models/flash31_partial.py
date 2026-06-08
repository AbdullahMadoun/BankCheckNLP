"""Quick partial run: annotate a subset and dump JSON. Reuses flash31_annotate."""
import json, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from flash31_annotate import safe_annotate

files = sys.argv[1:] or ["ac00001", "ac00003"]
out = sys.argv[-1] if sys.argv[-1].endswith('.json') else 'flash31_partial.json'
if out.endswith('.json') and out in files:
    files = files[:-1]

print(f"[RUN] partial files={files}", flush=True)
results = {}
t0 = time.time()
with ThreadPoolExecutor(max_workers=len(files)) as ex:
    futs = {ex.submit(safe_annotate, f): f for f in files}
    for fut in as_completed(futs):
        f, data, err = fut.result()
        if data is not None:
            results[f] = data

Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
print(f"[DONE] {len(results)}/{len(files)} in {time.time()-t0:.1f}s -> {out}", flush=True)
