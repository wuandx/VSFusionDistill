"""Read six named camera/sonar bags and audit clocks without scoring detections.

On the Windows workstation run: python -B stage5-recording-inventory.py
SQLite is read on Windows, MCAP through the installed ROS 2 Humble WSL reader.
"""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sqlite3
import struct
import subprocess

import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
DB_ROOT = Path("D:/水下/水下数据集/bag2")
MCAP_ROOT = Path("/home/ty/workspace/data/ros_bags")
DB_NAMES = ("sensor_raw", "sensor_raw1", "sensor_raw2")
MCAP_NAMES = tuple("rosbag2_2026_12_09-" + t for t in ("14_51_39", "14_54_14", "14_58_20"))
CAM = "/sensors/raw/camera"
SON = "/sensors/raw/sonar"
LOCAL_TZ = timezone(timedelta(hours=8))


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def time_text(ns):
    return datetime.fromtimestamp(int(ns) / 1e9, LOCAL_TZ).isoformat(timespec="milliseconds")


def sqlite_headers(path):
    conn = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        topics = dict(conn.execute("SELECT id,name FROM topics"))
        for topic_id, stamp, head in conn.execute(
            "SELECT topic_id,timestamp,substr(data,1,120) FROM messages ORDER BY id"
        ):
            topic = topics[topic_id]
            if topic in (CAM, SON):
                yield topic, stamp, head
    finally:
        conn.close()


def mcap_headers(path):
    import rosbag2_py as rb

    reader = rb.SequentialReader()
    reader.open(rb.StorageOptions(uri=str(path), storage_id="mcap"), rb.ConverterOptions("", ""))
    reader.set_filter(rb.StorageFilter(topics=[CAM, SON]))
    while reader.has_next():
        topic, payload, stamp = reader.read_next()
        yield topic, stamp, payload[:120]


def mcap_message_schemas(path):
    """Read repeated top-level MCAP schema records without decoding chunks."""
    defs = {}
    with path.open("rb") as stream:
        assert stream.read(8) == b"\x89MCAP0\r\n"
        while len(record := stream.read(9)) == 9:
            opcode, size = struct.unpack("<BQ", record)
            if opcode != 3:
                stream.seek(size, 1)
                continue
            data = stream.read(size)
            fields, offset = [], 2
            for _ in range(3):
                n = struct.unpack_from("<I", data, offset)[0]
                offset += 4
                fields.append(data[offset:offset+n].decode())
                offset += n
            if fields[0] in ("sensor_bridge/msg/RawCamera", "sensor_bridge/msg/RawSonar"):
                defs[fields[0]] = fields[2].split("\n\n")[0]
    return defs


def ros_stamp(data, offset=4):
    sec, nsec = struct.unpack_from("<iI", data, offset)
    assert nsec < 10**9
    return sec * 10**9 + nsec


def ms_quantiles(ns):
    return {k: round(float(v), 3) for k, v in zip(
        ("p50", "p95", "max"), np.percentile(ns / 1e6, (50, 95, 100))
    )}


def nearest(camera, sonar):
    sonar = np.sort(sonar)
    hi = np.minimum(np.searchsorted(sonar, camera), len(sonar)-1)
    lo = np.maximum(0, hi-1)
    idx = np.where(abs(sonar[hi]-camera) < abs(sonar[lo]-camera), hi, lo)
    delta = abs(sonar[idx] - camera)
    return {
        "absolute_delta_ms": ms_quantiles(delta),
        "camera_rows_within_25ms": int((delta <= 25_000_000).sum()),
        "distinct_sonar_rows_selected": len(set(idx.tolist())),
        "overlap_s": round(max(0, min(camera.max(), sonar.max()) - max(camera.min(), sonar.min())) / 1e9, 3),
    }


def audit(folder):
    meta_path = folder / "metadata.yaml"
    meta = yaml.safe_load(meta_path.read_bytes())["rosbag2_bagfile_information"]
    assert len(meta["relative_file_paths"]) == 1
    path = folder / meta["relative_file_paths"][0]
    messages = sqlite_headers(path) if path.suffix == ".db3" else mcap_headers(path)
    camera, sonar, frame_ids = [], [], {CAM: set(), SON: set()}
    for topic, logged, head in messages:
        assert head[:2] == b"\x00\x01"
        n = struct.unpack_from("<I", head, 12)[0]
        fid = head[16:16+n].rstrip(b"\x00").decode()
        frame_ids[topic].add(fid)
        header = ros_stamp(head)
        if topic == CAM:
            aligned = (16 + n + 3) // 4 * 4
            received = ros_stamp(head, aligned)
            wire = head[aligned+8:aligned+8+64]
            assert wire[:4] == b"CAM\x00" and struct.unpack_from(">HH", wire, 4) == (1, 64)
            sec, nsec = struct.unpack_from(">iI", wire, 12)
            assert nsec < 10**9
            camera.append((logged, header, received, sec*10**9+nsec))
        else:
            sonar.append((logged, header))
    c, s = np.array(camera, dtype=np.int64), np.array(sonar, dtype=np.int64)
    counts = {k["topic_metadata"]["name"]:k["message_count"] for k in meta["topics_with_message_count"]}
    assert len(c) == counts[CAM] and len(s) == counts[SON]
    start = meta["starting_time"]["nanoseconds_since_epoch"]
    duration = meta["duration"]["nanoseconds"]
    clocks = dict(camera_log=c[:,0], camera_header=c[:,1], camera_received=c[:,2],
                  camera_wire_source=c[:,3], sonar_log=s[:,0], sonar_header=s[:,1])
    return {
        "recording_id":folder.name, "candidate_date":time_text(start)[:10], "file":str(path),
        "bag_sha256":file_hash(path), "metadata_sha256":file_hash(meta_path),
        "container":meta["storage_identifier"], "start_local":time_text(start),
        "end_local":time_text(start+duration), "all_topic_span_s":duration/1e9,
        "messages_by_topic":counts, "frame_ids":{k:sorted(v) for k,v in frame_ids.items()},
        "embedded_schema":mcap_message_schemas(path) if path.suffix == ".mcap" else None,
        "clocks_ns":{k:{"min":int(v.min()),"max":int(v.max()),"monotone":bool((np.diff(v)>=0).all())}
                     for k,v in clocks.items()},
        "cam_header_equals_received_all":bool(np.all(c[:,1] == c[:,2])),
        "cam_header_equals_wire_source_all":bool(np.all(c[:,1] == c[:,3])),
        "camera_received_minus_wire_source_ms":ms_quantiles(c[:,2]-c[:,3]),
        "sonar_log_minus_header_ms":ms_quantiles(s[:,0]-s[:,1]),
        "camera_received_vs_sonar_assembled":nearest(c[:,2],s[:,1]),
        "camera_ros_header_vs_sonar_assembled":nearest(c[:,1],s[:,1]),
        "camera_log_vs_sonar_log":nearest(c[:,0],s[:,0]),
        "physical_capture_sync_error_ms":None, "cross_camera_sonar_clock_calibration":None,
        "freeze_baseline_recording_split_proven":None, "camera_native_gt":None,"sonar_native_gt":None,
        "view_instance_crosswalk":None, "complete_frozen_detector_predictions":None,
        "confirmed_empty_seconds":None,"scored":False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcap",choices=MCAP_NAMES)
    args = parser.parse_args()
    if args.mcap:
        print("RECORDING_JSON " + json.dumps(audit(MCAP_ROOT / args.mcap)))
    else:
        results = [audit(DB_ROOT / n) for n in DB_NAMES]
        script = Path(__file__).resolve()
        wsl_path = "/mnt/" + script.drive[0].lower() + script.as_posix()[2:]
        for name in MCAP_NAMES:
            command = ("source /opt/ros/humble/setup.bash && exec /usr/bin/python3 "
                       + shlex.quote(wsl_path) + " --mcap " + shlex.quote(name) + "\n")
            output = subprocess.check_output(
                ["wsl", "-d", "Ubuntu-22.04", "--exec", "/bin/bash", "-s"],
                input=command.encode("utf-8"),
            ).decode("utf-8")
            rows = [line for line in output.splitlines() if line.startswith("RECORDING_JSON ")]
            assert len(rows) == 1
            results.append(json.loads(rows[0].split(" ",1)[1]))
        duplicate = subprocess.check_output([
            "wsl","-d","Ubuntu-22.04","--","sha256sum",
            "/home/ty/workspace/data/ros_bags/sensor_raw2/sensor_raw2_0.db3",
        ],encoding="utf-8").split()[0]
        assert duplicate == results[2]["bag_sha256"]
        out = {"selection":"six named complete non-test recordings; ordered by acquisition date and time before scoring",
               "score_status":"unknown truth and physical synchronization; no detection endpoint scored",
               "same_day_segments_are_not_independent_campaign_replicates":True,
               "confirmed_empty_seconds":None, "scorable_complete_recordings":0,
               "source_code_sha256":file_hash(script), "duplicate_wsl_sensor_raw2_sha256":duplicate,
               "recordings":results}
        (HERE/"stage5-recording-inventory.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
