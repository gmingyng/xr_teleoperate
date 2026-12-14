"""Convert a G1-D raw dataset, append to its LeRobot v3 sibling, and create a tar.gz archive."""

import argparse
from contextlib import suppress
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory, mkdtemp
import time


CAMERAS = ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist")
LEGACY_MAPPING = {f"color_{index}": camera for index, camera in enumerate(CAMERAS)}
WRIST_MAPPING = {"color_2": "cam_right_wrist", "color_3": "cam_left_wrist"}
DEFAULT_MAPPING = {**LEGACY_MAPPING, **WRIST_MAPPING}
MANIFEST = Path("meta/raw_conversion.json")
LOG_NAME = "conversion.log"
PART_SIZES = {"left_arm": 7, "right_arm": 7, "left_ee": 1, "right_ee": 1}


def json_from(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(log, message):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{timestamp} {message}", file=log, flush=True)
    print(message, flush=True)


def camera_mapping(info):
    mapping = info.get("camera_mapping", DEFAULT_MAPPING)
    if info.get("camera_mapping_verified") is True:
        return info["camera_mapping"]
    # Older G1-D recordings used the nominal camera names for crossed wrist feeds.
    if all(mapping.get(key) == LEGACY_MAPPING[key] for key in WRIST_MAPPING):
        return {**mapping, **WRIST_MAPPING}
    return mapping


def episode_source(path):
    raw_json = (path / "data.json").read_bytes()
    doc = json.loads(raw_json)
    rows = doc["data"]
    goal = doc["text"]["goal"].strip()
    info = doc["info"]
    fps = info["image"]["fps"]
    mapping = camera_mapping(info)
    if not rows or not goal or not (fps > 0 and int(fps) == fps):
        raise ValueError("Expected frames, a task goal, and a positive integer frame rate")
    if len(mapping) != len(CAMERAS) or set(mapping.values()) != set(CAMERAS):
        raise ValueError(f"Expected the four G1-D cameras, got {mapping}")

    digest = hashlib.sha256(raw_json)
    images = []
    for index, row in enumerate(rows):
        try:
            if row.get("idx", index) != index:
                raise ValueError("Frame index is out of order")
            paths = {}
            for key in sorted(mapping):
                image = (path / row["colors"][key]).resolve()
                if not image.is_relative_to(path):
                    raise ValueError(f"Image path is outside the episode: {image}")
                data = image.read_bytes()
                digest.update(hashlib.sha256(data).digest())
                paths[key] = image
            images.append(paths)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"frame {index}: {exc}") from exc
    return doc, images, goal, int(fps), mapping, digest.hexdigest()


def record_episode(writer, doc, images, fps):
    import cv2
    import numpy as np

    if not writer.create_episode():
        raise RuntimeError("The writer did not open the episode")
    for index, (row, paths) in enumerate(zip(doc["data"], images, strict=True)):
        try:
            for field in ("states", "actions"):
                for part, size in PART_SIZES.items():
                    qpos = np.asarray(row[field][part]["qpos"], dtype=np.float32)
                    if qpos.shape != (size,) or not np.isfinite(qpos).all():
                        raise ValueError(f"Invalid {field}.{part}.qpos")
            colors = {key: cv2.imread(str(path)) for key, path in paths.items()}
            for key, image in colors.items():
                if image is None:
                    raise ValueError(f"Unreadable image: {paths[key]}")
            timing = row.get("timestamps") or {}
            stamps = {
                "monotonic_ns": timing.get("monotonic_ns") if timing.get("monotonic_ns") is not None else -1,
                "episode_s": timing.get("episode_s") if timing.get("episode_s") is not None else index / fps,
                "robot_tick": timing.get("robot_tick"),
            }
            if timing.get("state_received_ns") is not None:
                stamps["state_received_ns"] = timing["state_received_ns"]
            writer.add_item(colors, row["states"], row["actions"], stamps, row.get("operator") or {},
                            unitree=row.get("_unitree"), quality=row.get("quality"), wait_for_slot=True)
        except Exception as exc:
            raise ValueError(f"frame {index}: {exc}") from exc
    if not writer.save_episode(scan_summary=doc.get("_unitree")):
        raise RuntimeError("The writer did not submit the episode for saving")
    while writer.is_saving():
        time.sleep(0.1)


def verify_dataset(root, expected_new_lengths):
    import pyarrow.parquet as pq

    info = json_from(root / "meta/info.json")
    episodes = pq.read_table(root / "meta/episodes").to_pylist()
    episodes.sort(key=lambda row: row["episode_index"])
    lengths = [row["length"] for row in episodes]
    data_frames = sum(pq.ParquetFile(path).metadata.num_rows for path in (root / "data").rglob("*.parquet"))
    if len(episodes) != info["total_episodes"] or sum(lengths) != info["total_frames"] or data_frames != sum(lengths):
        raise ValueError("Dataset counts disagree between metadata and Parquet files")
    if any(index < 0 or index >= len(episodes) for index in expected_new_lengths):
        raise ValueError("A converted episode is missing from output metadata")
    fps = info["fps"]
    frame_start = 0
    for index, row in enumerate(episodes):
        if (row["episode_index"] != index or row["dataset_from_index"] != frame_start
                or row["dataset_to_index"] != frame_start + row["length"]):
            raise ValueError(f"Invalid frame indices for v3 episode {index}")
        frame_start += row["length"]
        if index not in expected_new_lengths:
            continue
        if row["length"] != expected_new_lengths[index]:
            raise ValueError(f"Frame count mismatch for converted episode {index}")
        for video_key, feature in info["features"].items():
            if feature["dtype"] != "video":
                continue
            prefix = f"videos/{video_key}"
            video = root / info["video_path"].format(video_key=video_key,
                    chunk_index=row[f"{prefix}/chunk_index"], file_index=row[f"{prefix}/file_index"])
            duration = row[f"{prefix}/to_timestamp"] - row[f"{prefix}/from_timestamp"]
            if not video.is_file() or abs(duration * fps - row["length"]) >= 1:
                raise ValueError(f"Missing or incomplete {video_key} video for v3 episode {index}")


def prepare_dagger_append(root):
    """Upgrade a staged human demonstration dataset for DAgger sources."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    info_path = root / "meta/info.json"
    info = json_from(info_path)
    features = info["features"]
    if info["codebase_version"] != "v3.0" or features["observation.state"]["shape"] != [16]:
        raise ValueError("Expected a 16-D v3 demonstration dataset")
    key = "action_source_id"
    if key in features:
        return
    # The caller explicitly identifies the original dataset as human demos.
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        if key in table.column_names:
            raise ValueError("Inconsistent action source schema")
        metadata = dict(table.schema.metadata or {})
        if b"huggingface" in metadata:
            hf = json.loads(metadata[b"huggingface"])
            hf["info"]["features"][key] = {"dtype": "uint8", "_type": "Value"}
            metadata[b"huggingface"] = json.dumps(hf).encode()
        table = table.append_column(key, pa.array([2] * len(table), type=pa.uint8()))
        pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        for name in table.column_names:
            if not name.startswith("stats/scan_trigger/"):
                continue
            stat = name.split("/")[-1]
            values = table[name].to_pylist() if stat == "count" else [[0 if stat == "std" else 2]] * len(table)
            table = table.append_column(f"stats/{key}/{stat}", pa.array(values, type=table[name].type))
        pq.write_table(table, path, compression="zstd")
    stats_path = root / "meta/stats.json"
    stats = json_from(stats_path)
    stats[key] = {k: [info["total_frames"] if k == "count" else 0 if k == "std" else 2]
                  for k in stats["scan_trigger"]}
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    features[key] = {"dtype": "uint8", "shape": [1], "names": None}
    info_path.write_text(json.dumps(info, indent=2) + "\n")


def validate_dagger(doc):
    sources = {"hold": 0, "policy": 1, "human": 2}
    if doc["info"].get("camera_mapping_verified") is not True:
        raise ValueError("Explicitly verified DAgger camera mapping required")
    for row in doc["data"]:
        op = row["operator"]
        if sources[op["action_source"]] != op["action_source_id"]:
            raise ValueError("Invalid DAgger action source")
        if not all(k in op for k in ("left_clutch", "right_clutch")):
            raise ValueError("Missing DAgger takeover labels")
    for obj in [doc, *doc["data"]]:
        scan = obj.get("_unitree") or {}
        if any(scan.get(k) for k in ("scan_success", "scan_trigger", "barcode")):
            raise ValueError("Active scan data cannot be appended in 16-D mode")


def convert_episodes(raw, staging, log, *, dagger=False):
    from teleop.utils.v3_writer import V3Writer

    paths = sorted((entry for entry in raw.iterdir() if entry.is_dir() and re.fullmatch(r"episode_\d+", entry.name)),
                   key=lambda entry: int(entry.name.split("_")[1]))
    if not paths:
        raise ValueError(f"No episode directories found in {raw}")
    info_path = staging / "meta/info.json"
    manifest_path = staging / MANIFEST
    converted = json_from(manifest_path) if manifest_path.is_file() else {}
    new_lengths = {}
    info = json_from(info_path) if info_path.is_file() else None
    if staging.exists() and (info is None or info.get("codebase_version") != "v3.0"):
        raise ValueError("The existing output directory is not a LeRobot v3 dataset")
    if staging.exists():
        codecs = {feature.get("info", {}).get("video.codec") for feature in info["features"].values()
                  if feature["dtype"] == "video"}
        if codecs - {"av1", None}:
            raise ValueError("The existing dataset uses a different video codec from the AV1 writer")
        verify_dataset(staging, {entry["episode_index"]: entry["frames"] for entry in converted.values()})

    for path in paths:
        report(log, f"CHECK {path.name}")
        try:
            doc, images, goal, fps, mapping, fingerprint = episode_source(path)
            key = f"{path.name}/{fingerprint}"
            if key in converted:
                entry = converted[key]
                previous_mapping = entry.setdefault("camera_mapping", doc["info"].get("camera_mapping", LEGACY_MAPPING))
                if previous_mapping != mapping:
                    raise ValueError("The existing import used a different wrist mapping. "
                                     "Use --output-dir to rebuild into a new dataset.")
                report(log, f"SKIP {path.name}: already converted to episode {entry['episode_index']}")
                continue
            if dagger:
                validate_dagger(doc)
            has_scan = bool(doc.get("_unitree")) or any("_unitree" in row for row in doc["data"])
            existing_scan = has_scan if info is None else info["features"]["observation.state"]["shape"] == [17]
            if info is not None and (info["fps"] != fps or (has_scan and not existing_scan and not dagger)):
                raise ValueError("Raw FPS or scan features do not match the output dataset")
            index = info["total_episodes"] if info is not None else 0
            frames = info["total_frames"] if info is not None else 0
            writer = V3Writer(staging, goal, fps, {"camera_mapping": mapping}, include_scan=existing_scan,
                              worker_stderr=log)
            try:
                record_episode(writer, doc, images, fps)
            except BaseException:
                with suppress(Exception):
                    writer.discard_episode()
                with suppress(Exception):
                    writer.close()
                raise
            writer.close()
            info = json_from(info_path)
            count = len(images)
            if info["total_episodes"] != index + 1 or info["total_frames"] != frames + count:
                raise ValueError("The writer did not save the expected episode and frame counts")
            verify_dataset(staging, {index: count})
            new_lengths[index] = count
            converted[key] = {"source_episode": path.name, "episode_index": index, "frames": count,
                              "text": doc["text"], "camera_mapping": mapping}
            report(log, f"OK {path.name} -> v3 episode {index} ({count} frames)")
        except Exception as exc:
            raise ValueError(f"{path.name}: {exc}") from exc

    verify_dataset(staging, new_lengths)
    manifest_path.write_text(json.dumps(converted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(new_lengths)


def publish(staging, output, archive, staged_archive):
    backup_dir = None
    previous = None
    if output.exists():
        backup_dir = Path(mkdtemp(prefix=".raw-to-v3-previous-", dir=output.parent))
        previous = backup_dir / output.name
        try:
            output.rename(previous)
        except BaseException:
            backup_dir.rmdir()
            raise
    try:
        staging.rename(output)
        try:
            os.replace(staged_archive, archive)
        except BaseException:
            output.rename(staging)
            raise
    except BaseException:
        if previous is not None:
            previous.rename(output)
            backup_dir.rmdir()
        raise
    if backup_dir is not None:
        try:
            shutil.rmtree(backup_dir)
        except OSError as exc:
            print(f"Could not remove the old dataset copy at {backup_dir}: {exc}", file=sys.stderr)


def convert(raw, output=None, *, dagger=False):
    import fcntl

    raw = raw.expanduser().resolve(strict=True)
    if not raw.is_dir():
        raise ValueError(f"Expected a raw dataset directory: {raw}")
    if output is None:
        output = raw.with_name(raw.name + "_lerobot_v3")
    else:
        output = output.expanduser()
        if output.name in ("", ".."):
            raise ValueError("Expected a named output directory")
        output = output.parent.resolve(strict=True) / output.name
    if output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError("The source and output directories must not overlap")
    archive = output.with_name(output.name + ".tar.gz")
    log_path = output / LOG_NAME
    if output.is_symlink() or archive.is_symlink() or log_path.is_symlink():
        raise ValueError("The output directory, archive, or conversion log is a symlink")
    if output.exists() and not output.is_dir():
        raise ValueError(f"Expected an output directory: {output}")
    lock_path = output.with_name(f".{output.name}.writer.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"The output dataset is open in another writer: {output}") from exc
        with TemporaryDirectory(prefix=".raw-to-v3-", dir=output.parent) as tmp:
            work = Path(tmp)
            staging = work / output.name
            staged_log = work / LOG_NAME
            if log_path.is_file():
                shutil.copyfile(log_path, staged_log)
            staged_archive = work / archive.name
            try:
                with staged_log.open("a", encoding="utf-8") as log:
                    report(log, f"START {raw} -> {output}")
                    if output.exists() and any(path.name != LOG_NAME for path in output.iterdir()):
                        shutil.copytree(output, staging)
                    if dagger:
                        prepare_dagger_append(staging)
                    added = convert_episodes(raw, staging, log, dagger=dagger)
                    report(log, f"VERIFIED {added} new episodes; packaging {archive.name}")
                shutil.copyfile(staged_log, staging / LOG_NAME)
                with tarfile.open(staged_archive, "w:gz", compresslevel=1) as tar:
                    tar.add(staging, arcname=output.name)
                publish(staging, output, archive, staged_archive)
            except BaseException as exc:
                with staged_log.open("a", encoding="utf-8") as log:
                    report(log, f"FAILED {type(exc).__name__}: {exc}")
                output.mkdir(exist_ok=True)
                os.replace(staged_log, log_path)
                raise
    print(f"Dataset: {output}\nArchive: {archive}\nLog: {log_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path, help="Directory containing episode_*/data.json")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: sibling ending in _lerobot_v3)")
    parser.add_argument("--append-dagger", action="store_true",
                        help="Append verified no-scan DAgger raw to 16-D v3. Label untagged base demos as human.")
    args = parser.parse_args()
    if args.append_dagger and (not args.output_dir or not (args.output_dir / "meta/info.json").is_file()):
        parser.error("--append-dagger requires an existing --output-dir")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        convert(args.raw_dir, args.output_dir, dagger=args.append_dagger)
    except Exception as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")


if __name__ == "__main__":
    main()
