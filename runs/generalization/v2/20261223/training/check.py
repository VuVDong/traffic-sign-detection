"""Read-only eligibility check for this V2 round. Never starts a trainer."""
import csv
import hashlib
import json
from pathlib import Path

import yaml


def rows(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


data = Path("data/generalization/v2/20261223")
run = Path("runs/generalization")
sources = rows(Path("reports/v2_20261223/sources/manifest.csv"),
               "dde954d316f253d59011fd9ac7fd73631a9fdffe6df6d9b0c2a0472f72c33b44")
reviews = rows(data / "duyet_031350Z/duyet-bien-bao-vn-2026-12-23T03-13-50Z.csv",
               "2ee70fb735c1bc23ceaba18cf76e5187d41c2aea7ec40ffd121a51c88508e543")
changes = rows(data / "duyet_031350Z/changes.csv",
               "e18fbff7a9ce635ce05ab28954ee5a8f6c03b33bc17de6a53ad3f9d40a00040d")
holdout = json.loads((data / "holdout/manifest.json").read_text("utf8"))
assert holdout["train_allowed"] is False and holdout["role"] == "quarantine_unseen"
assert all(r["train_allowed"] == "0" for r in sources + reviews + changes)
train = {r["id"]: r["image_sha256"] for r in reviews if r["split"] == "train"}
edits = [r for r in changes if r["label_path"].startswith("train/labels/")]
assert all(train[r["review_id"]] == r["image_sha256"] for r in edits)
assert (len(sources), len(train), len(edits)) == (38, 72, 69)
print("Source records:", len(sources), "approved:", sum(int(r["train_allowed"]) for r in sources))
print("Reviewed train images:", len(set(train.values())), "edited:", len({r["image_sha256"] for r in edits}))
print("Train images permitted:", len({train[r["id"]] for r in reviews if r["id"] in train and r["train_allowed"] == "1"}))

cfg = yaml.safe_load(Path("configs/train.yaml").read_text("utf8"))
assert cfg["augmentation"]["fliplr"] == 0.0 and cfg["dataset"]["nc"] == 82
model = json.loads((run / "video_selected.json").read_text("utf8"))["video_selected"]
assert hashlib.sha256((run / "p2p5_epoch6.pt").read_bytes()).hexdigest() == model["source_sha256"]
with (run / "p2p5_results.csv").open(encoding="utf-8-sig", newline="") as f:
    last = list(csv.DictReader(f))[-1]
assert int(last["epoch"]) == 20
print("PA1 epoch 6 SHA-256 OK. fliplr=0.0. Historical seconds for 20 epochs:", last["time"])
print("STOP: no eligible data. Runs 0/2, GPU seconds 0/28800. Budget clock not started.")
