"""InterQuant calibration protocol and LIBERO observation sampling."""

import hashlib
import io
import json
import math
import os
import pathlib
import zlib

import numpy as np

from interquant import runtime

DATA = pathlib.Path(os.environ.get("LIBERO_DATA", runtime.MODEL_STORE / "libero"))
FRAMES_PER_EPISODE = 4
EPISODES_PER_TASK = 2
PROTOCOL = "kv-interaction-v1"
RELEASE_VISION = "masked_placeholder"
LOSSES = {
    "L": "NMSE(hidden)+NMSE(K)+NMSE(V)",
    "E": "0.5*(NMSE(E(FP-prefix))+NMSE(E(quant-prefix)))",
}
OBSERVATIONS = 40 * EPISODES_PER_TASK * FRAMES_PER_EPISODE


def root_rows(name):
    return runtime.ACTION_HORIZON if name in ("action_in_proj", "action_out_proj") else 1


def root_batches(name, nobs):
    return math.ceil(nobs * runtime.DENOISE_STEPS * root_rows(name) / runtime.ROOT_BATCH_ROWS)


def language_digests(layers):
    """Prefix i uses the packed language weights through i, independent of file timestamps."""
    digest = hashlib.sha256()
    sources = []
    for layer, packed in enumerate(layers):
        for name, entry in sorted(packed.items()):
            for field, value in sorted(entry.items()):
                if field in runtime.PACKED_FIELDS:
                    array = np.ascontiguousarray(value)
                    digest.update(json.dumps([layer, name, field, array.dtype.str, array.shape]).encode())
                    digest.update(array)
                else:
                    digest.update(json.dumps([layer, name, field, value]).encode())
        sources.append(digest.hexdigest())
    return sources


def check_expert_source(report, source, path):
    if report.get("language_sha256") != source:
        raise ValueError(f"missing or mismatched language weights for {path}; move the affected expert blocks "
                         "aside and rerun calibrate prefix and calibrate expert")


def check_root_values(name, shape, weight, entry):
    """Validate CPU calibration arrays against the source checkpoint before reuse or export."""
    if list(weight.shape) != shape or np.asarray(weight).dtype != np.float32:
        raise ValueError(f"expected {name} weight of shape {shape} in float32")
    arrays = (weight, entry["bias"], *(entry[k] for k in runtime.PACKED_FIELDS if k != "packed"))
    if any(not np.isfinite(np.asarray(array)).all() for array in arrays):
        raise ValueError(f"non-finite root projection: {name}")


def select_blocks(module, blocks, shard):
    count = runtime.SCOPES[module][1]
    if blocks is None:
        blocks = list(range(count))
    if len(set(blocks)) != len(blocks) or any(i < 0 or i >= count for i in blocks):
        raise ValueError(f"--blocks for {module} must be distinct indices in 0..{count - 1}")
    if shard is None:
        return blocks
    try:
        rank, total = map(int, shard.split("/"))
    except ValueError:
        raise ValueError("expected --shard RANK/TOTAL") from None
    if not 0 <= rank < total <= len(blocks):
        raise ValueError(f"--shard requires 0 <= RANK < TOTAL <= {len(blocks)} selected blocks")
    return blocks[rank::total]


def check_recipe(recipe):
    """The same calibration contract applies at load time and to offline reports."""
    modules, bits = recipe["modules"], recipe["bits"]
    protocol, observations = recipe["calibration_protocol"], recipe["observations"]
    if modules not in runtime.MODULES or bits not in (2, 2.5, 3, 4):
        raise ValueError("unsupported module scope or bit width")
    if observations != OBSERVATIONS or protocol != ("block-output-only" if modules == "V" else PROTOCOL):
        raise ValueError("expected the InterQuant calibration protocol on 320 observations")
    if "calibration_subset" in recipe or "init_seed" in recipe:
        raise ValueError("unexpected calibration settings")
    if "format" in recipe and (recipe["format"] != runtime.FUSED_FORMAT or modules != "VLE"
                               or recipe.get("backend") != runtime.FUSED):
        raise ValueError("expected an SM89 VLE bundle with packed-fused execution")
    if "name" in recipe and ("format" not in recipe or recipe["name"] != f"InterQuant-Pi05-LIBERO-{bits:g}bit-Packed-Fused"):
        raise ValueError("unexpected published SM89 bundle name")
    if ("views_per_observation" in recipe
            or ("V" in modules and recipe.get("vision_calibration") != RELEASE_VISION)
            or ("V" not in modules and "vision_calibration" in recipe)):
        raise ValueError("vision calibration does not match the InterQuant release")


def check_block(report, observations, calls, path, *, epochs=(2, 2)):
    module = report["modules"]
    if module == "V" and (report.get("vision_calibration") != RELEASE_VISION
                          or report.get("views_per_observation") != 1 or report.get("loss") != "MSE"):
        raise ValueError(f"inconsistent vision calibration: {path}")
    if module in LOSSES and (report.get("protocol") != PROTOCOL or report.get("loss") != LOSSES[module]):
        raise ValueError(f"expected the InterQuant {module} objective: {path}")
    if report["observations"] != observations or report["calls"] != calls:
        raise ValueError(f"wrong calibration sample count: {path}")
    for stage, count in zip(("stage1", "stage2"), epochs, strict=True):
        # Older zero-epoch runs stored an explicit null for the skipped stage.
        if count == 0 and stage in report and report[stage] is None:
            continue
        saved = report.get(stage)
        if not isinstance(saved, dict) or saved.get("epochs") != count or saved.get("updates") != count * calls:
            raise ValueError(f"wrong correction budget: {path}")


def pick_episodes():
    by_task = {}
    for line in (DATA / "meta/episodes.jsonl").read_text().splitlines():
        ep = json.loads(line)
        by_task.setdefault(ep["tasks"][0], []).append(ep["episode_index"])
    assert len(by_task) == 40, len(by_task)
    picked = {}
    for task, episodes in by_task.items():
        episodes = sorted(set(episodes))
        rng = np.random.default_rng([runtime.SEED, zlib.crc32(task.encode())])
        picked[task] = sorted(int(i) for i in rng.choice(episodes, EPISODES_PER_TASK, replace=False))
    return picked


def frame_positions(length):
    # Interior quartile centres keep every frame away from the terminal state.
    return [round(length * (k + 0.5) / FRAMES_PER_EPISODE) % length for k in range(FRAMES_PER_EPISODE)]


def write_observations(picked, tasks, info, out):
    import pyarrow.parquet as pq
    from openpi_client import image_tools
    from PIL import Image

    records = []
    for task, episodes in sorted(picked.items(), key=lambda kv: tasks[kv[0]]):
        for episode in episodes:
            path = DATA / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
            table = pq.read_table(path, columns=["image", "wrist_image", "state", "actions", "frame_index", "task_index"])
            length = table.num_rows
            rows = table.to_pylist()
            assert rows[0]["task_index"] == tasks[task], (task, rows[0]["task_index"])
            for k, pos in enumerate(frame_positions(length)):
                row = rows[pos]
                obs = []
                for key in ("image", "wrist_image"):
                    img = np.asarray(Image.open(io.BytesIO(row[key]["bytes"])).convert("RGB"))
                    obs.append(image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224)))
                record = {
                    "task": task, "task_index": tasks[task], "episode": episode, "frame_index": int(row["frame_index"]),
                    "length": length, "slot": k, "state": row["state"], "image": obs[0], "wrist_image": obs[1],
                    "action": row["actions"],
                }
                records.append(record)
    if len(records) != OBSERVATIONS:
        raise ValueError(f"expected {OBSERVATIONS} calibration observations, got {len(records)}")
    meta = [{k: v for k, v in r.items() if k not in ("image", "wrist_image", "state", "action")} for r in records]
    np.savez_compressed(
        out,
        image=np.stack([r["image"] for r in records]),
        wrist_image=np.stack([r["wrist_image"] for r in records]),
        state=np.asarray([r["state"] for r in records], dtype=np.float32),
        action=np.asarray([r["action"] for r in records], dtype=np.float32),
        meta=np.array([json.dumps(m) for m in meta]),
    )
    print(f"Wrote {len(records)} observations to {out}")


def prepare(out):
    info = json.loads((DATA / "meta/info.json").read_text())
    tasks = {item["task"]: item["task_index"] for item in
             map(json.loads, (DATA / "meta/tasks.jsonl").read_text().splitlines())}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_observations(pick_episodes(), tasks, info, out)
