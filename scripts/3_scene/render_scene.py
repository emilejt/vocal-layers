"""Render the realistic-scene rungs B (vocal processing) and C (B + accompaniment) as stereo files.

What each rung adds and how: vocal_layers.scene. Run after scripts/3_scene/prepare_accompaniment.py; rung D is
scripts/3_scene/separate.py on the rung C files. Resumable: examples already rendered are skipped.

Run:
  uv run scripts/3_scene/render_scene.py --limit 20          # quick check (5 examples per condition)
  uv run scripts/3_scene/render_scene.py                     # all examples (~30 min with 4 workers)
  uv run scripts/3_scene/render_scene.py --level-at fader    # layer level on the fader: rungs B_fader, C_fader
Outputs: <generated_root>/<version>_scene/{B,C}[_fader]/<example_id>.flac (stereo, PCM 24)
         data/<version>_scene[_fader].csv (one row per example: preset, accompaniment, levels, file paths)
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from vocal_layers.audio import SR
from vocal_layers.config import SEED, VERSION, load_paths

_W = {}


def _init(data_dir, out_dir, level_at):
    import torch

    torch.set_num_threads(1)
    from vocal_layers.scene import load_accomp
    from vocal_layers.vocalfx import VocalFX

    _W.update(
        fx=VocalFX(),
        acc=load_accomp(data_dir),
        out_dir=out_dir,
        level_at=level_at,
        sfx="" if level_at == "input" else f"_{level_at}",
    )


def _one(row: dict) -> dict:
    from vocal_layers.scene import render_scene

    r = SimpleNamespace(**row)
    accomp, var = _W["acc"]
    out = render_scene(r, _W["fx"], accomp, var, _W["level_at"])
    paths = {}
    for rung in ("B", "C"):
        p = _W["out_dir"] / f"{rung}{_W['sfx']}" / f"{r.example_id}.flac"
        sf.write(p, out[rung].T, SR, subtype="PCM_24")
        paths[f"path_{rung}"] = str(p)
    info = {
        "example_id": r.example_id,
        "song_id": r.song_id,
        "split": r.split,
        "condition": r.condition,
        **out["info"],
        **paths,
    }
    (_W["out_dir"] / f"info{_W['sfx']}" / f"{r.example_id}.json").write_text(
        json.dumps(info)
    )  # written last = example done
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--limit", type=int, default=None, help="only N examples (quick check)")
    parser.add_argument("--workers", type=int, default=4, help="~1.1 GB RAM per worker")
    parser.add_argument("--level-at", choices=["input", "fader"], default="input")
    args = parser.parse_args()
    sfx = "" if args.level_at == "input" else f"_{args.level_at}"

    paths = load_paths()
    index = pd.read_csv(paths["data_dir"] / f"{args.version}_index.csv", keep_default_na=False)
    if args.limit:
        k = max(args.limit // 4, 1)
        index = pd.concat([g.sample(min(len(g), k), random_state=SEED) for _, g in index.groupby("condition")])
    out_dir = paths["generated_root"] / f"{args.version}_scene"
    for sub in ("B" + sfx, "C" + sfx, "info" + sfx):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    done = {q.stem for q in (out_dir / f"info{sfx}").glob("*.json")}
    todo = index[~index.example_id.isin(done)]
    print(f"{len(todo)} examples to render ({len(index) - len(todo)} already done)")

    t0 = time.time()
    with ProcessPoolExecutor(
        args.workers, initializer=_init, initargs=(paths["data_dir"], out_dir, args.level_at)
    ) as ex:
        list(tqdm(ex.map(_one, todo.to_dict("records"), chunksize=2), total=len(todo)))
    df = pd.DataFrame([json.loads((out_dir / f"info{sfx}" / f"{e}.json").read_text()) for e in index.example_id])
    suffix = sfx + (f"_limit{args.limit}" if args.limit else "")
    df.to_csv(paths["data_dir"] / f"{args.version}_scene{suffix}.csv", index=False)
    own = (df.preset_song == df.song_id).sum()
    if own:
        raise SystemExit(f"{own} examples got a preset fitted on their own song")
    print(
        f"Wrote {len(df)} examples in {(time.time() - t0) / 60:.1f} min -> {out_dir} ({df.preset_id.nunique()} presets)"
    )
    print(df.groupby("condition")[["var_db", "acc_gain_db", "scale_db_B", "scale_db_C"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
