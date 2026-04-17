# ruff: noqa: D103, E501, INP001, T201
"""
Eye color annotation validator.

Serves a stratified sample of actor images with their predicted labels.
You annotate each image, then get a per-class confusion matrix.

Usage:
    uv run --with starlette --with uvicorn --with pandas \
        validate_annotations.py \
        --colors actors_colors.csv \
        --images-dir data \
        --n-per-class 30 \
        --port 8765

Then open http://localhost:8765 in your browser.
Results saved to validation_results.json when you finish.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

if TYPE_CHECKING:
    from starlette.requests import Request

CLASSES = ["brown/hazel", "blue/grey", "green/other"]

# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def stratified_sample(
    colors_csv: Path,
    images_dir: Path,
    n_per_class: int,
    seed: int = 42,
) -> list[dict]:
    df = pd.read_csv(colors_csv)
    # Only keep actors whose image exists
    df["img_path"] = df["nconst"].apply(lambda nc: images_dir / f"{nc}.jpg")
    df = df[df["img_path"].apply(lambda p: p.exists())]

    rng = random.Random(seed)  # noqa: S311
    samples: list[dict[str, Any]] = []

    for cls in CLASSES:
        subset = df[df["color"] == cls].to_dict("records")
        k = min(n_per_class, len(subset))
        chosen = rng.sample(subset, k)

        samples.extend(
            {
                "nconst": row["nconst"],
                "predicted": row["color"],
                "img_path": str(row["img_path"]),
            }
            for row in chosen
        )

    rng.shuffle(samples)
    return samples


# ---------------------------------------------------------------------------
# App state (module-level; single-process only)
# ---------------------------------------------------------------------------

state: dict[str, Any] = {
    "queue": [],  # list of {nconst, predicted, img_path}
    "current": 0,
    "results": [],  # list of {nconst, predicted, actual}
    "output_path": Path("validation_results.json"),
}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


async def homepage(_: Request) -> HTMLResponse:
    total = len(state["queue"])
    current_idx = state["current"]
    if current_idx >= total:
        return HTMLResponse(_done_page(state["results"]))
    item = state["queue"][current_idx]
    return HTMLResponse(_viewer_page(item, current_idx, total))


async def annotate(request: Request) -> JSONResponse:
    body = await request.json()
    actual = body.get("actual")
    if actual not in CLASSES:
        return JSONResponse({"error": "invalid class"}, status_code=400)

    idx = state["current"]
    if idx >= len(state["queue"]):
        return JSONResponse({"done": True})

    item = state["queue"][idx]
    state["results"].append(
        {
            "nconst": item["nconst"],
            "predicted": item["predicted"],
            "actual": actual,
        }
    )
    state["current"] += 1

    # Save incrementally
    state["output_path"].write_text(json.dumps(state["results"], indent=2))

    if state["current"] >= len(state["queue"]):
        return JSONResponse({"done": True, "redirect": "/"})
    return JSONResponse({"done": False, "redirect": "/"})


async def serve_image(request: Request) -> FileResponse:
    nconst = request.path_params["nconst"]
    # Resolve from queue for security (only serve pre-sampled images)
    item = next((q for q in state["queue"] if q["nconst"] == nconst), None)
    if item is None:
        return FileResponse("/dev/null", status_code=404)
    return FileResponse(item["img_path"])


async def results_json(_: Request) -> JSONResponse:
    return JSONResponse(_compute_matrix(state["results"]))


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

_CLASS_COLORS = {
    "brown/hazel": "#8B5E3C",
    "blue/grey": "#5B8DB8",
    "green/other": "#4A9B6F",
}

_LABEL_SHORT = {
    "brown/hazel": "Brown / Hazel",
    "blue/grey": "Blue / Grey",
    "green/other": "Green / Other",
}


def _viewer_page(item: dict, idx: int, total: int) -> str:
    predicted = item["predicted"]
    color = _CLASS_COLORS[predicted]
    buttons = "\n".join(
        f"""<button
              class="btn {"btn-predicted" if cls == predicted else ""}"
              style="--cls-color:{_CLASS_COLORS[cls]}"
              onclick="annotate('{cls}')"
            >{_LABEL_SHORT[cls]}</button>"""
        for cls in CLASSES
    )
    progress_pct = round(idx / total * 100)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Eye Color Validator — {idx + 1}/{total}</title>
<style>
  :root {{ --predicted: {color}; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #111;
    color: #eee;
    font-family: 'Courier New', monospace;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 2rem 1rem;
    min-height: 100vh;
  }}
  header {{
    width: 100%;
    max-width: 640px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.5rem;
  }}
  .progress-bar {{
    width: 100%;
    height: 4px;
    background: #333;
    border-radius: 2px;
    margin-bottom: 2rem;
    max-width: 640px;
  }}
  .progress-fill {{
    height: 100%;
    background: var(--predicted);
    border-radius: 2px;
    width: {progress_pct}%;
    transition: width 0.3s;
  }}
  .card {{
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 12px;
    overflow: hidden;
    max-width: 480px;
    width: 100%;
  }}
  .image-wrap {{
    width: 100%;
    aspect-ratio: 1;
    overflow: hidden;
    background: #222;
  }}
  .image-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: top center;
  }}
  .predicted-badge {{
    padding: 0.6rem 1rem;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--predicted);
    border-bottom: 1px solid #2a2a2a;
    background: #111;
  }}
  .buttons {{
    padding: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }}
  .btn {{
    padding: 0.75rem 1rem;
    border: 1px solid var(--cls-color);
    background: transparent;
    color: var(--cls-color);
    border-radius: 6px;
    font-family: inherit;
    font-size: 0.9rem;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
    text-align: left;
  }}
  .btn:hover {{
    background: var(--cls-color);
    color: #111;
  }}
  .btn-predicted {{
    background: color-mix(in srgb, var(--cls-color) 15%, transparent);
  }}
  .shortcut {{
    font-size: 0.7rem;
    opacity: 0.5;
    float: right;
    margin-top: 2px;
  }}
  .counter {{ font-size: 0.85rem; opacity: 0.5; }}
  .nconst {{ font-size: 0.75rem; opacity: 0.3; }}
</style>
</head>
<body>
<header>
  <span>Eye Color Validator</span>
  <span class="counter">{idx + 1} / {total}</span>
</header>
<div class="progress-bar"><div class="progress-fill"></div></div>
<div class="card">
  <div class="image-wrap">
    <img src="/img/{item["nconst"]}" alt="{item["nconst"]}">
  </div>
  <div class="predicted-badge">
    Predicted: {_LABEL_SHORT[predicted]}
    <span class="nconst"> — {item["nconst"]}</span>
  </div>
  <div class="buttons">
    <div style="font-size:0.75rem;opacity:0.4;margin-bottom:0.25rem;">
      What is the actual eye color? <span style="float:right">keys: 1 2 3</span>
    </div>
    {buttons}
  </div>
</div>
<script>
function annotate(cls) {{
  fetch('/annotate', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{actual: cls}})
  }}).then(r => r.json()).then(d => {{ window.location = '/'; }});
}}
document.addEventListener('keydown', e => {{
  const map = {{'1': '{CLASSES[0]}', '2': '{CLASSES[1]}', '3': '{CLASSES[2]}'}};
  if (map[e.key]) annotate(map[e.key]);
}});
</script>
</body>
</html>"""


def _done_page(results: list[dict]) -> str:
    matrix = _compute_matrix(results)
    rows = ""
    for pred_cls in CLASSES:
        for true_cls in CLASSES:
            count = matrix["confusion"][pred_cls][true_cls]
            highlight = "background:#1e2e1e;" if pred_cls == true_cls else ""
            rows += f"<tr><td>{_LABEL_SHORT[pred_cls]}</td><td>{_LABEL_SHORT[true_cls]}</td><td style='{highlight}'>{count}</td></tr>"

    acc_rows = ""
    for cls, stats in matrix["per_class"].items():
        acc_rows += f"<tr><td>{_LABEL_SHORT[cls]}</td><td>{stats['n_predicted']}</td><td>{stats['n_annotated']}</td><td>{stats['accuracy']:.1%}</td></tr>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Validation Complete</title>
<style>
  body {{ background:#111; color:#eee; font-family:'Courier New',monospace; padding:2rem; }}
  h1 {{ margin-bottom:1.5rem; }}
  h2 {{ margin: 1.5rem 0 0.5rem; opacity:0.6; font-size:0.85rem; letter-spacing:.1em; text-transform:uppercase; }}
  table {{ border-collapse:collapse; width:100%; max-width:600px; margin-bottom:1rem; }}
  th,td {{ padding:0.5rem 1rem; border:1px solid #2a2a2a; font-size:0.85rem; }}
  th {{ background:#1a1a1a; opacity:0.7; text-align:left; }}
  .overall {{ color:#5B8DB8; font-size:1.1rem; margin-bottom:1rem; }}
  .note {{ opacity:0.4; font-size:0.75rem; margin-top:1rem; }}
</style>
</head>
<body>
<h1>Validation Complete</h1>
<div class="overall">Overall accuracy: {matrix["overall_accuracy"]:.1%} ({
        matrix["n_correct"]
    }/{matrix["n_total"]})</div>

<h2>Per-class accuracy</h2>
<table>
  <tr><th>Class</th><th>N predicted</th><th>N annotated</th><th>Accuracy</th></tr>
  {acc_rows}
</table>

<h2>Confusion matrix (rows = predicted, cols = actual)</h2>
<table>
  <tr><th>Predicted → Actual</th>{
        "".join(f"<th>{_LABEL_SHORT[c]}</th>" for c in CLASSES)
    }</tr>
  {
        "".join(
            "<tr><td>"
            + _LABEL_SHORT[pred]
            + "</td>"
            + "".join(
                f'<td style="{"background:#1e2e1e;" if pred == actual else ""}">{matrix["confusion"][pred][actual]}</td>'
                for actual in CLASSES
            )
            + "</tr>"
            for pred in CLASSES
        )
    }
</table>

<p class="note">Results saved to {state["output_path"]}</p>
<p class="note">Download raw JSON: <a href="/results" style="color:#5B8DB8">/results</a></p>
</body>
</html>"""


def _compute_matrix(results: list[dict]) -> dict:
    confusion: dict[str, dict[str, int]] = {
        p: dict.fromkeys(CLASSES, 0) for p in CLASSES
    }
    for r in results:
        p, a = r["predicted"], r["actual"]
        if p in confusion and a in CLASSES:
            confusion[p][a] += 1

    per_class = {}
    for cls in CLASSES:
        n_annotated = sum(confusion[cls].values())
        n_correct = confusion[cls][cls]
        per_class[cls] = {
            "n_predicted": sum(
                confusion[p][cls] for p in CLASSES
            ),  # column sum... wait, rows=predicted
            "n_annotated": n_annotated,
            "accuracy": n_correct / n_annotated if n_annotated else 0.0,
        }
    # Fix: n_predicted = how many times the model predicted this class
    for cls in CLASSES:
        per_class[cls]["n_predicted"] = sum(confusion[cls].values())

    n_total = len(results)
    n_correct = sum(confusion[c][c] for c in CLASSES)
    return {
        "confusion": confusion,
        "per_class": per_class,
        "overall_accuracy": n_correct / n_total if n_total else 0.0,
        "n_correct": n_correct,
        "n_total": n_total,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--colors", type=Path, default=Path("data/actors_colors.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/pictures"))
    parser.add_argument("--n-per-class", type=int, default=30)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("data/validation_results.json")
    )
    args = parser.parse_args()

    samples = stratified_sample(
        args.colors, args.images_dir, args.n_per_class, args.seed
    )
    print(
        f"Sampled {len(samples)} images "
        f"({sum(1 for s in samples if s['predicted'] == 'brown/hazel')} brown/hazel, "
        f"{sum(1 for s in samples if s['predicted'] == 'blue/grey')} blue/grey, "
        f"{sum(1 for s in samples if s['predicted'] == 'green/other')} green/other)"
    )

    state["queue"] = samples
    state["output_path"] = args.output

    app = Starlette(
        routes=[
            Route("/", homepage),
            Route("/annotate", annotate, methods=["POST"]),
            Route("/img/{nconst}", serve_image),
            Route("/results", results_json),
        ]
    )

    print(f"\nOpen http://localhost:{args.port} — keys 1/2/3 to annotate quickly\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
