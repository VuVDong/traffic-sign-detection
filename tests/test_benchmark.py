import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import benchmark_cpu as bench
import export_quantize as export
from evaluate import build_coco_gt, resolve_split_dirs
from export_quantize import load_calib_images, resolve_artifact_path


class BenchmarkTests(unittest.TestCase):
    def test_sign_verifier_retains_lights_and_scores_original_class(self):
        verifier = Mock()
        probs = np.zeros((2, 83), np.float32)
        probs[0, 52] = .81
        probs[1, 82] = 1.
        infer = verifier.create_infer_request.return_value.infer
        infer.return_value = [probs]
        raw = np.array([[[4, 4, 20, 20, .16, 52], [8, 4, 28, 24, .95, 53],
                         [0, 0, 2, 2, .8, 54], [0, 0, 2, 2, .8, 10]]], np.float32)
        _, scores, ids = bench.decode_detections(raw, True, 1., 0., 0., 40, 40, .3,
                                                 frame=np.zeros((40, 40, 3), np.uint8), verifier=verifier)
        self.assertEqual(infer.call_args.args[0][0].shape, (2, 40, 40, 3))
        np.testing.assert_array_equal(ids, [54, 52])
        np.testing.assert_allclose(scores, [.8, .36])

    def test_reclassify_suppresses_duplicates_and_leaves_lights_alone(self):
        verifier = Mock()
        probs = np.zeros((4, 83), np.float32)
        probs[0, 24] = probs[1, 24] = .92
        probs[2, 54] = .99
        probs[3, 24] = .79
        verifier.create_infer_request.return_value.infer.return_value = [probs]
        raw = np.array([[[4, 4, 20, 20, .9, 23], [5, 4, 21, 20, .6, 24],
                         [22, 4, 38, 20, .9, 23], [4, 22, 20, 38, .9, 23],
                         [4, 4, 20, 20, .8, 54]]], np.float32)
        _, scores, ids = bench.decode_detections(raw, True, 1., 0., 0., 40, 40, .275,
                                                 frame=np.zeros((40, 40, 3), np.uint8),
                                                 verifier=verifier, reclassify=True)
        np.testing.assert_array_equal(ids, [24, 54])
        np.testing.assert_allclose(scores, [np.sqrt(.9 * .92), .8])

    def test_rectangular_preprocessing_matches_calibration(self):
        frame = np.full((720, 1280, 3), [20, 60, 180], dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            Image.fromarray(frame[:, :, ::-1]).save(path)
            tensor, scale, x, y = bench.preprocess_bgr_frame(frame, [544, 960])
            expected, ratio, offset, _ = export.letterbox_rgb_nchw(path, (544, 960))
            self.assertEqual(tensor.shape, (1, 3, 544, 960))
            self.assertEqual((scale, x, y), (.75, 0, 2))
            self.assertEqual((ratio, offset), (scale, (x, y)))
            np.testing.assert_allclose(tensor, expected, atol=1e-7)
            for invalid in (False, 0, [0, 640], [640], "640"):
                with self.assertRaises(ValueError):
                    bench.preprocess_bgr_frame(frame, invalid)

    def test_roadbuddy_split(self):
        from evaluate_dashcam import ROAD_DATA, validate_routes
        from evaluate_routes import groups, load_routes

        first = dict(image="rb012_0.png", group="night", source="1", video="v", image_sha256="abc",
                     frame_index_0="0", min_phash_distance="14")
        validate_routes([first])
        for changes in (dict(min_phash_distance="5"), dict(group="other"), dict(frame_index_0="7")):
            with self.assertRaises(ValueError):
                validate_routes([{**first, **changes}])
        with self.assertRaises(ValueError):
            validate_routes([first, first])
        if (ROAD_DATA / "reviewed_frames.csv").is_file():
            frames, labels = load_routes()
            self.assertEqual({g: len(rows) for g, rows in groups(frames)},
                             dict(street_all=203, day_all=147, day=84, night=56, wet_road=28, bright_sky=35, small=203))
            known = [(t, b) for boxes in labels.values() for t, b in boxes if b[4] >= 0]
            self.assertEqual((len(known), len({t for t, _ in known}), len({b[4] for _, b in known})), (289, 72, 30))

    def test_roadbuddy_second_sample(self):
        from evaluate_dashcam import ROAD_DATA, ROAD_TEST
        from evaluate_routes import groups, load_routes

        if not (ROAD_TEST / "reviewed_frames.csv").exists():
            self.skipTest("RoadBuddy B unavailable")
        frames, labels = load_routes(ROAD_TEST)
        self.assertEqual({g: len(rows) for g, rows in groups(frames)},
                         dict(street_all=175, day_all=133, day=63, night=42, wet_road=28, bright_sky=42, small=175))
        known = [(t, b) for boxes in labels.values() for t, b in boxes if b[4] >= 0]
        self.assertEqual((len(known), len({t for t, _ in known}), len({b[4] for _, b in known})), (262, 71, 23))
        if (ROAD_DATA / "reviewed_frames.csv").exists():
            first, _ = load_routes()
            for key in ("source", "image_sha256", "original_sha256"):
                self.assertTrue({r[key] for r in frames}.isdisjoint(r[key] for r in first))

    def test_small_tracks_use_reference_size(self):
        from evaluate_dashcam import score

        labels = {"v_1": [("a", [0, 0, 60, 60, 1]), ("b", [100, 100, 164, 164, 1])],
                  "v_2": [("a", [0, 0, 50, 50, 1])]}
        pred = {"v_1": [[0, 0, 65, 65, 1, .8], [100, 100, 160, 160, 1, .7]],
                "v_2": [[150, 150, 165, 165, 1, .8], [170, 170, 240, 240, 1, .9]]}
        result = score(list(labels), labels, pred, False, small=True)
        self.assertEqual([result[k] for k in ("tp", "fp", "fn", "tracks", "hit_tracks")], [1, 1, 1, 1, 1])
        self.assertIsNone(result["map50"])

    def test_local_video_samples(self):
        from evaluate_dashcam import COURSE_DATA, DATA, load_sample

        for folder, count, boxes in ((DATA, 168, 325), (COURSE_DATA, 156, 247)):
            if not folder.exists():
                continue
            with self.subTest(folder=folder):
                rows, labels = load_sample(folder)
                self.assertEqual(len(rows), count)
                self.assertEqual(len({(r["video"], r["frame_index_0"]) for r in rows}), count)
                self.assertEqual(sum(map(len, labels.values())), boxes)

    def test_dashcam_masks_and_negative_frames(self):
        from evaluate_dashcam import score

        labels = {"a": [("one", [0, 0, 10, 10, 0]), ("two", [20, 0, 30, 10, -1]),
                        ("three", [40, 0, 50, 10, -2])], "b": []}
        predictions = {"a": [[0, 0, 10, 10, 0, 0.7], [0, 0, 10, 10, 0, 0.5],
                             [20, 0, 30, 10, 1, 0.9], [40, 0, 50, 10, 1, 0.8]],
                       "b": [[0, 0, 5, 5, 54, 0.8], [0, 0, 5, 5, 1, 0.25]]}
        for locate, expected in ((False, (1, 3, 0, 1)), (True, (3, 2, 0, 0))):
            r = score(list(labels), labels, predictions, locate)
            self.assertEqual((r["tp"], r["fp"], r["fn"], r["ignored_predictions"]), expected)
            self.assertEqual(r["hit_tracks"], expected[0])
        self.assertIsNone(score(["b"], labels, predictions, False)["map50"])
        self.assertEqual(score(["a"], labels, {"a": []}, True)["fn"], 3)

    def test_macro_recall_weights_classes_equally(self):
        from error_analysis import group_recall

        table = pd.DataFrame(dict(GT=[3, 1, 0], TP=[1, 1, 0], FN=[2, 0, 0],
                                  is_long_tail=[True, True, True], is_flip_sensitive=[True, False, False]))
        groups = group_recall(table).set_index("group")
        self.assertEqual(groups.loc["long_tail", "classes"], 2)
        self.assertAlmostEqual(groups.loc["long_tail", "macro_recall"], 2/3)
        self.assertAlmostEqual(groups.loc["flip_sensitive", "macro_recall"], 1/3)
        with self.assertRaises(ValueError):
            group_recall(table.iloc[2:])

    def test_frame_and_ground_truth(self):
        for frame in (None, np.zeros((2, 2), np.uint8), np.empty((0, 1, 3), np.uint8), np.ones((2, 2, 3))):
            with self.assertRaises(ValueError):
                bench.preprocess_bgr_frame(frame)
        with TemporaryDirectory() as tmp:
            yaml = Path(tmp) / "data.yaml"
            yaml.write_text("test: test/images\nnames: [stop]\n", encoding="utf-8")
            for name in ("images", "labels"):
                (yaml.parent / "test" / name).mkdir(parents=True)
            images, labels, names = resolve_split_dirs(yaml, "test")
            image, label = images / "a.jpg", labels / "a.txt"
            Image.new("RGB", (32, 32)).save(image)
            with self.assertRaises(FileNotFoundError):
                build_coco_gt([image], labels, names)
            for bad in ("0 1", "0 nan 0 1 1", "1 .5 .5 1 1", "0 .1 .1 .5 .5", "0 .5 .5 0 .5"):
                label.write_text(bad)
                with self.assertRaisesRegex(ValueError, "a.txt:1"):
                    build_coco_gt([image], labels, names)
            label.write_text("")
            self.assertFalse(build_coco_gt([image], labels, names)[0]["annotations"])
            image.write_bytes(b"broken")
            with self.assertRaises(OSError):
                build_coco_gt([image], labels, names)

    def test_calibration_and_legacy_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "calib_images.txt"
            for split in ("train", "val"):
                folder = root / split / "images"
                folder.mkdir(parents=True)
                Image.new("RGB", (8, 8)).save(folder / "a.jpg")
            file.write_text("train/images/a.jpg")
            self.assertEqual(load_calib_images(file), [root / "train/images/a.jpg"])
            for bad in ("train/images/../../val/images/a.jpg", "train/images/a.jpg\ntrain/images/a.jpg"):
                file.write_text(bad)
                with self.assertRaises(ValueError):
                    load_calib_images(file)
            manifest = root / "exported/export_manifest.json"
            manifest.parent.mkdir()
            xml = manifest.parent / "model.xml"
            xml.touch()
            with self.assertRaises(FileNotFoundError):
                resolve_artifact_path("model.xml", manifest)
            xml.with_suffix(".bin").touch()
            for path in (r"D:\old\ckpt\exported\model.xml", "model.xml"):
                self.assertEqual(resolve_artifact_path(path, manifest), xml)

    def test_preserve_existing_exports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt = root / "main/demo/best.pt"
            pt.parent.mkdir(parents=True)
            pt.touch()
            out = root / "artifacts"
            out.mkdir()
            image = root / "train/images/a.jpg"
            image.parent.mkdir(parents=True)
            image.touch()
            calib = root / "calib.txt"
            calib.write_text("train/images/a.jpg")
            artifacts = {level: {"path": f"{level}.onnx"} for level in bench.LEVEL_ORDER}
            for artifact in artifacts.values():
                (out / artifact["path"]).touch()
            artifacts["pytorch_fp32"]["path"] = "../main/demo/best.pt"
            manifest = out / "export_manifest.json"
            manifest.write_text(json.dumps({"demo": {"opset": 17, "imgsz": 640, "artifacts": artifacts}}))
            before = manifest.read_bytes()
            args = ["export_quantize.py", "--models", "demo", "--ckpt-main-dir", str(root / "main"),
                    "--out-dir", str(out), "--calib-file", str(calib), "--no-verify"]
            with patch.object(sys, "argv", args), self.assertRaises(FileExistsError):
                export.main()
            with patch.object(sys, "argv", args + ["--skip-existing"]):
                export.main()
            with patch.object(sys, "argv", args + ["--skip-existing", "--imgsz", "320"]), self.assertRaises(ValueError):
                export.main()
            self.assertEqual(before, manifest.read_bytes())

    def test_missing_reference_and_partial_run(self):
        frame = pd.DataFrame([dict(model="m", level="openvino_int8", T_e2e_ms=33.33, FPS=30.0,
                                   T_pre_ms=3.0, T_infer_ms=30.0, T_post_ms=0.33,
                                   mAP50=0.91, mAP50_95=0.74, AP_S=0.6)])
        row = bench.add_deltas_and_kpis(frame).iloc[0]
        self.assertTrue(pd.isna(row.kpi_drop_lt2pct))
        self.assertTrue(pd.isna(row.delta_mAP50_vs_fp32))
        self.assertFalse(row.kpi_fps_gt30)
        with patch.object(sys, "argv", ["benchmark_cpu.py", "--eval-limit", "1"]):
            self.assertEqual(bench.parse_args().out_dir, Path("reports/benchmark/partial"))
        with TemporaryDirectory() as tmp:
            csv = Path(tmp) / "cpu_benchmark_results.csv"
            frame.to_csv(csv, index=False)
            before = csv.read_bytes()
            with patch.object(sys, "argv", ["benchmark_cpu.py", "--plot-only", "--out-dir", tmp]):
                bench.main()
            self.assertEqual(csv.read_bytes(), before)
            self.assertEqual(len(list(Path(tmp).glob("*.png"))), 2)
