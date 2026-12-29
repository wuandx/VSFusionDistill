"""Review the full six-bag timeline at fixed 10-second intervals using saved pair IDs."""
import bisect
import csv
import gzip
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
import tempfile

from replay import CAM, SON, HERE, wsl_path


def save_jpeg(folder, timestamp, data):
    (folder / f"{timestamp}.jpg").write_bytes(data[data.index(b"\xff\xd8\xff"):data.rindex(b"\xff\xd9")+2])


def get_mcap(path, folder):
    import rosbag2_py as rb
    wanted = set(json.loads((folder / "wanted.json").read_text()))
    reader = rb.SequentialReader()
    reader.open(rb.StorageOptions(uri=str(path), storage_id="mcap"), rb.ConverterOptions("", ""))
    reader.set_filter(rb.StorageFilter(topics=[CAM, SON]))
    while wanted and reader.has_next():
        topic, data, timestamp = reader.read_next()
        if f"{topic}:{timestamp}" in wanted:
            save_jpeg(folder, timestamp, data)
            wanted.remove(f"{topic}:{timestamp}")
    assert not wanted


def review_recording(source, pairs, start, folder):
    from PIL import Image, ImageDraw
    times = [min(int(row["camera_received_ns"]), int(row["sonar_assembled_ns"])) for row in pairs]
    assert times == sorted(times)
    indices = {bisect.bisect_left(times, t) for t in range(start, times[-1]+1, 10_000_000_000)}
    indices.add(len(pairs)-1)
    selected = [pairs[i] for i in sorted(indices)]
    requests = [(topic, int(row[field])) for row in selected
                for topic, field in ((CAM, "camera_bag_ns"), (SON, "sonar_bag_ns"))]
    assert len({t for _, t in requests}) == len(requests)
    if source["container"] == "sqlite3":
        path = Path(source["file"])
        with sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True) as conn:
            for topic, timestamp in requests:
                data, = conn.execute("SELECT data FROM messages WHERE timestamp=? AND topic_id="
                                     "(SELECT id FROM topics WHERE name=?)", (timestamp, topic)).fetchone()
                save_jpeg(folder, timestamp, data)
    else:
        (folder / "wanted.json").write_text(json.dumps([f"{t}:{s}" for t, s in requests]))
        args = ["/usr/bin/python3", "-B", wsl_path(Path(__file__).resolve()), source["file"], wsl_path(folder)]
        cmd = "source /opt/ros/humble/setup.bash && exec " + shlex.join(args) + "\n"
        subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--exec", "/bin/bash", "-s"],
                       input=cmd.encode("utf-8"), check=True)
    sheet = Image.new("RGB", (380*4, 126*((len(selected)+3)//4)+22), "#16191e")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 3), source["recording_id"]+"    camera left | sonar    time from shared host start", fill="white")
    for k, row in enumerate(selected):
        x, y = k%4*380, k//4*126+22
        dt = (int(row["camera_received_ns"])-start)/1e9
        draw.text((x+2, y), f'{dt:.2f}s   C{row["camera_frame"]} / S{row["sonar_frame"]}', fill="white")
        for j, field in enumerate(("camera_bag_ns", "sonar_bag_ns")):
            with Image.open(folder / (row[field]+".jpg")) as image:
                if j == 0:
                    image = image.crop((0, 0, 1920, 1080))
                image.thumbnail((187, 106))
                sheet.paste(image, (x+190*j, y+17))
    return sheet, len(selected)


def main():
    if len(sys.argv) == 3:
        get_mcap(Path(sys.argv[1]), Path(sys.argv[2]))
        return
    from PIL import Image
    sources = json.loads((HERE.parent / "stage5-recording-inventory.json").read_bytes())["recordings"]
    coverage = {s["recording_id"]:s for s in json.loads((HERE / "coverage.json").read_bytes())}
    with gzip.open(HERE / "matched-frames.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    campaigns = {}
    for source in sources:
        name = source["recording_id"]
        with tempfile.TemporaryDirectory() as temp:
            sheet, count = review_recording(source, [r for r in rows if r["recording_id"] == name],
                                            coverage[name]["review_start_host_ns"], Path(temp))
        campaigns.setdefault(source["candidate_date"], []).append(sheet)
        print(name, count)
    for date, sheets in campaigns.items():
        merged = Image.new("RGB", (sheets[0].width, sum(s.height for s in sheets)))
        y = 0
        for sheet in sheets:
            merged.paste(sheet, (0, y))
            y += sheet.height
        merged.save(HERE / f"timeline-{date}.jpg", quality=91)


if __name__ == "__main__":
    main()
