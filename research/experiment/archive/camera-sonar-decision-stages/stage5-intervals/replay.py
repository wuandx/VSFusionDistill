"""Rebuild the acquisition-time pairing ledger and prediction-blind review windows."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import runpy
import shlex
import sqlite3
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
inventory = runpy.run_path(str(HERE.parent / "stage5-recording-inventory.py"))
CAM, SON = inventory["CAM"], inventory["SON"]
LIMIT_NS = 25_000_000
WINDOW_NS = 2_000_000_000


def streams(path):
    if path.suffix == ".db3":
        with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
            for topic in (CAM, SON):
                cursor = conn.execute(
                    "SELECT timestamp,data FROM messages WHERE topic_id="
                    "(SELECT id FROM topics WHERE name=?) ORDER BY timestamp,id LIMIT 100", (topic,))
                for index, (logged, data) in enumerate(cursor, 1):
                    yield topic, logged, data, index
        for topic, logged, head in inventory["sqlite_headers"](path):
            yield topic, logged, head, None
    else:
        import rosbag2_py as rb
        reader = rb.SequentialReader()
        reader.open(rb.StorageOptions(uri=str(path), storage_id="mcap"), rb.ConverterOptions("", ""))
        reader.set_filter(rb.StorageFilter(topics=[CAM, SON]))
        counts = {CAM: 0, SON: 0}
        while reader.has_next():
            topic, data, logged = reader.read_next()
            counts[topic] += 1
            if counts[topic] <= 100:
                yield topic, logged, data, counts[topic]
            yield topic, logged, data[:120], None


def extract(path, folder):
    clocks = {CAM: [], SON: []}
    saved = {CAM: [], SON: []}
    for topic, logged, data, image_index in streams(path):
        if image_index is not None:
            begin, end = data.index(b"\xff\xd8\xff"), data.rindex(b"\xff\xd9") + 2
            (folder / f"{topic.rsplit('/', 1)[1]}-{image_index}.jpg").write_bytes(data[begin:end])
            saved[topic].append(logged)
            continue
        offset = 4
        if topic == CAM:
            frame_id_length, = struct.unpack_from("<I", data, 12)
            offset = ((16 + frame_id_length + 3) // 4) * 4
        clocks[topic].append([logged, inventory["ros_stamp"](data, offset)])
    for topic, rows in clocks.items():
        assert [r[0] for r in rows[:len(saved[topic])]] == saved[topic]
        assert all(x[0] <= y[0] and x[1] <= y[1] for x, y in zip(rows, rows[1:]))
    (folder / "clocks.json").write_text(json.dumps(clocks), encoding="utf-8")


def monotone_pairs(cam, sonar):
    i = j = 0
    while i < len(cam) and j < len(sonar):
        delta = sonar[j] - cam[i]
        if delta > LIMIT_NS:
            i += 1
        elif delta < -LIMIT_NS:
            j += 1
        else:
            yield i, j
            i += 1
            j += 1


def review_sheet(folder, destination, name, pairs, cam, sonar, start):
    from PIL import Image, ImageDraw
    tile_w, tile_h = 456, 143
    sheet = Image.new("RGB", (tile_w * 3, tile_h * ((len(pairs) + 2) // 3) + 24), "#16191e")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), f"{name}    camera left | sonar    host time from window start", fill="white")
    for k, (i, j) in enumerate(pairs):
        x, y = tile_w * (k % 3), 24 + tile_h * (k // 3)
        for col, (topic, idx) in enumerate((("camera", i), ("sonar", j))):
            with Image.open(folder / f"{topic}-{idx + 1}.jpg") as src:
                if topic == "camera":
                    assert src.size == (3840, 1080)
                    src = src.crop((0, 0, 1920, 1080))
                else:
                    assert src.size == (864, 432)
                src.thumbnail((224, 122))
                sheet.paste(src, (x + col * 228, y + 17))
        draw.text((x + 3, y), f'C{i+1} {((cam[i]-start)/1e9):.3f}s   S{j+1} {((sonar[j]-start)/1e9):.3f}s',
                  fill="white")
    sheet.save(destination / f"{name}.jpg", quality=90)


def wsl_path(path):
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]


def process(rec, output, destination):
    name = rec["recording_id"]
    path = Path(rec["file"])
    with tempfile.TemporaryDirectory(prefix="camera-sonar-frames-") as tmp:
        folder = Path(tmp)
        if rec["container"] == "sqlite3":
            assert inventory["file_hash"](path) == rec["bag_sha256"]
            extract(path, folder)
        else:
            source = rec["file"]
            args = ["/usr/bin/python3", wsl_path(Path(__file__).resolve()),
                    "--mcap", source, "--frames", wsl_path(folder), "--sha", rec["bag_sha256"]]
            cmd = "source /opt/ros/humble/setup.bash && exec " + shlex.join(args) + "\n"
            subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--exec", "/bin/bash", "-s"],
                           input=cmd.encode("utf-8"), check=True)
        times = json.loads((folder / "clocks.json").read_text(encoding="utf-8"))
        cam, sonar = ([r[1] for r in times[t]] for t in (CAM, SON))
        assert all(len(times[t]) == rec["messages_by_topic"][t] for t in (CAM, SON))
        pairs = list(monotone_pairs(cam, sonar))
        assert len(pairs) == sum(1 for _ in monotone_pairs([-t for t in reversed(cam)],
                                                           [-t for t in reversed(sonar)]))
        start = max(cam[0], sonar[0])
        end = start + WINDOW_NS
        pilot = []
        for i, j in pairs:
            assert abs(cam[i] - sonar[j]) <= LIMIT_NS
            inside = start <= min(cam[i], sonar[j]) and max(cam[i], sonar[j]) < end
            if inside:
                pilot.append((i, j))
            output.writerow([name, i+1, j+1, times[CAM][i][0], times[SON][j][0],
                             cam[i], sonar[j], sonar[j]-cam[i], int(inside)])
        review_sheet(folder, destination, name, pilot, cam, sonar, start)
        return dict(recording_id=name, source_sha256=rec["bag_sha256"],
                    camera=len(cam), sonar=len(sonar), unique_pairs=len(pairs),
                    camera_unmatched=len(cam)-len(pairs), sonar_unmatched=len(sonar)-len(pairs),
                    review_start_host_ns=start, review_end_exclusive_host_ns=end,
                    window_camera=sum(start <= t < end for t in cam),
                    window_sonar=sum(start <= t < end for t in sonar), window_pairs=len(pilot))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcap", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.mcap:
        assert inventory["file_hash"](args.mcap) == args.sha
        extract(args.mcap, args.frames)
        return
    frozen = json.loads((HERE.parent / "stage5-recording-inventory.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=HERE) as temp_output:
        staged = Path(temp_output)
        with (staged / "matched-frames.csv.gz").open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["recording_id", "camera_frame", "sonar_frame", "camera_bag_ns",
                                     "sonar_bag_ns", "camera_received_ns", "sonar_assembled_ns",
                                     "sonar_minus_camera_ns", "review_window"])
                    rows = [process(rec, writer, staged) for rec in frozen["recordings"]]
        (staged / "coverage.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        for artifact in staged.iterdir():
            artifact.replace(HERE / artifact.name)


if __name__ == "__main__":
    main()
