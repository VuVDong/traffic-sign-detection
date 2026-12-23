import csv
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference_pipeline import ROOT_DIR, InferenceResult, ProducerConsumerPipeline, run_image_inference


class DemoTest(unittest.TestCase):
    def test_optional_verified_model(self):
        self.check_video_profile("video_candidate.json", "video_verified", 4)

    def test_selected_video_model(self):
        self.check_video_profile("video_selected.json", "video_selected", 6)

    def check_video_profile(self, filename, key, requests):
        from streamlit.testing.v1 import AppTest
        from inference_pipeline import load_export_manifest

        candidate = ROOT_DIR / "runs/generalization" / filename
        if not candidate.is_file():
            self.skipTest("Research model is local only")
        entry = load_export_manifest(candidate)[key]
        page = AppTest.from_file(str(ROOT_DIR / "src/app_streamlit.py"), default_timeout=180).run()
        next(s for s in page.selectbox if s.label == "Mô hình Phải").set_value(key).run()
        self.assertFalse(page.exception or page.error)
        self.assertAlmostEqual(next(s for s in page.slider if s.label.startswith("Ngưỡng")).value,
                               entry["confidence"])
        latency = next(x.value for x in page.dataframe if "NMS-free" in x.value)
        self.assertEqual(list(latency["NMS-free"]), ["Có", "Không (NMS)" if key == "video_selected" else "Có"])
        next(s for s in page.slider if s.label.startswith("Số khung")).set_value(5).run()
        next(c for c in page.checkbox if c.label.startswith("Rút ngắn")).check().run()
        page.button[0].click().run()
        self.assertFalse(page.exception or page.error)
        table = next(x.value for x in page.dataframe if "Lượt phát hiện" in x.value)
        self.assertEqual(list(table["Khung hình"]), [5, 5])
        self.assertEqual(list(table["Async Queue"]), ["Sync", f"{requests} · Q=1"])

    def test_driving_course_source(self):
        from streamlit.testing.v1 import AppTest

        page = AppTest.from_file(str(ROOT_DIR / "src/app_streamlit.py"), default_timeout=180).run()
        self.assertFalse(page.exception or page.error)
        source = next(r for r in page.radio if r.label.startswith("Nguồn video"))
        course = "Thao trường lái xe ban ngày"
        files = [p for name in ("course_046-056s.mp4", "course_036-042s.mp4", "course.mp4")
                 if (p := ROOT_DIR / "reports/demo/course" / name).is_file()]
        self.assertEqual(course in source.options, bool(files))
        if not files:
            return
        source.set_value(course).run()
        selector = next(s for s in page.selectbox if s.label == "Chọn đoạn thao trường")
        self.assertEqual(len(selector.options), len(files))
        self.assertTrue(any(files[0].name in c.value for c in page.caption))
        self.assertEqual(next(s for s in page.slider if s.label.startswith("Số khung")).value, 0)
        self.assertTrue(next(c for c in page.checkbox if c.label.startswith("Rút ngắn")).value)
        for option, path in zip(selector.options[1:], files[1:]):
            next(s for s in page.selectbox if s.label == "Chọn đoạn thao trường").select(option).run()
            self.assertFalse(page.exception or page.error)
            self.assertTrue(any(path.name in c.value for c in page.caption))
        next(s for s in page.selectbox if s.label == "Mô hình Phải").set_value("yolo26n_pa1v2_p2p5").run()
        next(c for c in page.checkbox if c.label.startswith("Chia khung hình")).check().run()
        next(s for s in page.slider if s.label.startswith("Số khung")).set_value(4).run()
        page.button[0].click().run()
        self.assertFalse(page.exception or page.error)
        table = next(x.value for x in page.dataframe if "Lượt phát hiện" in x.value)
        self.assertEqual(list(table["Khung hình"]), [4, 4])
        self.assertEqual(list(table["Async Queue"]), ["Sync", "4 · Q=1"])

    def test_local_clips_and_shared_demo(self):
        from streamlit.testing.v1 import AppTest

        page = AppTest.from_file(str(ROOT_DIR / "src/app_streamlit.py"), default_timeout=120).run()
        self.assertFalse(page.exception or page.error)
        clips = sorted((ROOT_DIR / "reports/demo/dashcam").glob("MOVI*.mp4"))
        sources = next(r for r in page.radio if r.label.startswith("Nguồn video"))
        if not clips:
            self.assertTrue(sources.value.startswith(("Video mẫu", "Thao trường")))
            self.assertFalse(any(s.label == "Chọn đoạn hành trình" for s in page.selectbox))
            return
        selector = next(s for s in page.selectbox if s.label == "Chọn đoạn hành trình")
        self.assertEqual(len(selector.options), 6)
        self.assertEqual([s.split()[0] for s in selector.options], [p.stem.split("_")[0] for p in clips])
        selector.select(selector.options[-1]).run()
        self.assertTrue(any(clips[-1].name in c.value for c in page.caption))
        limit = next(s for s in page.slider if s.label.startswith("Số khung"))
        self.assertEqual(limit.value, 0)
        limit.set_value(5).run()
        page.button[0].click().run()
        self.assertFalse(page.exception or page.error)
        table = next(x.value for x in page.dataframe if "Lượt phát hiện" in x.value)
        self.assertEqual(list(table["Engine"]), ["PyTorch FP32", "OpenVINO INT8"])
        self.assertEqual(list(table["Khung hình"]), [5, 5])
        self.assertEqual(list(table["Async Queue"]), ["Sync", "4 · Q=1"])

    def test_dashcam_confirmation_order_and_output(self):
        import benchmark_dashcam as bench

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.csv"
            argv = ["benchmark_dashcam.py", __file__, "--out", str(out), "--confirm", "4", "--repeats", "2"]
            result = dict(frames=100, throughput_fps=45, latency_p95_ms=70)
            with patch.object(sys, "argv", argv), patch.object(bench, "measure", return_value=result) as run:
                bench.main()
                self.assertEqual([c.args[1:3] for c in run.call_args_list], [(4, 1), (6, 16), (6, 16), (4, 1)])
                with self.assertRaises(FileExistsError):
                    bench.main()
            with out.open(encoding="utf-8") as f:
                self.assertEqual([r["run"] for r in csv.DictReader(f)], ["1", "1", "2", "2"])

    def test_upload_and_full_range(self):
        from streamlit.testing.v1 import AppTest

        page = AppTest.from_file(str(ROOT_DIR / "src/app_streamlit.py"), default_timeout=120).run()
        self.assertFalse(page.exception or page.error)
        self.assertEqual(len(page.tabs), 3)
        self.assertEqual(page.dataframe[-1].value.shape, (27, 14))
        self.assertIn("-39,5%", page.metric[2].delta)
        limit = next(s for s in page.slider if s.label.startswith("Số khung"))
        self.assertEqual((limit.min, limit.max, limit.step), (0, 300, 1))
        limit.set_value(300).run()
        next(s for s in page.slider if s.label.startswith("Số khung")).set_value(0).run()
        video = next(r for r in page.radio if r.label.startswith("Nguồn video"))
        video.set_value(next(s for s in video.options if s.startswith("Tải video"))).run()
        content = (ROOT_DIR / "reports/demo/vietnam_street_demo.mp4").read_bytes()
        page.file_uploader[0].upload("test.mp4", content, "video/mp4").run()
        preset = next(c for c in page.checkbox if c.label.startswith("Rút ngắn"))
        self.assertFalse(preset.value)
        preset.check().run()
        next(s for s in page.slider if s.label.startswith("Số khung")).set_value(5).run()
        page.button[0].click().run()
        self.assertFalse(page.exception or page.error)
        self.assertEqual(len(page.success), 2)
        self.assertTrue(all("5 khung" in msg.value for msg in page.success))
        self.assertIn("× bên trái", page.metric[-2].delta)
        self.assertIn("P95", page.metric[-2].delta)
        table = next(x.value for x in page.dataframe if "Trễ TB (ms)" in x.value)
        self.assertEqual(list(table["Async Queue"]), ["Sync", "4 · Q=1"])
        self.assertTrue((table["Trễ TB (ms)"] > 0).all())
        self.assertTrue(any("đồng thời hai mục tiêu" in c.value for c in page.caption))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.pipe = ProducerConsumerPipeline("yolo26n", "openvino_int8", async_ov=False, queue_size=1)
        self.frame = np.zeros((180, 320, 3), dtype=np.uint8)

    def test_request_count_and_video_measurement(self):
        from benchmark_dashcam import measure

        for count in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                ProducerConsumerPipeline("yolo26n", "openvino_int8", num_requests=count)
        with self.assertRaises(ValueError):
            ProducerConsumerPipeline("yolo26n", "openvino_int8", async_ov=False, num_requests=2)
        video = ROOT_DIR / "reports/demo/vietnam_street_demo.mp4"
        rows = [measure(video, n, 1, 10) for n in (1, 3)]
        self.assertEqual([r["nreq"] for r in rows], [1, 3])
        for row in rows:
            self.assertTrue(row["async_ov"])
            self.assertEqual(row["frames"], 10)
            self.assertGreater(row["latency_mean_ms"], 0)
            self.assertGreaterEqual(row["rss_peak_mib"], row["rss_start_mib"])
        self.assertEqual(rows[0]["total_detections"], rows[1]["total_detections"])

    def test_tiled_centres_and_order(self):
        self.pipe.tiled = True

        def parts(crops, stop):
            for i, crop in enumerate(crops):
                self.assertEqual(crop.shape[:2], (180, 180))
                boxes = np.array([[145, 20, 155, 30], [155, 20, 165, 30]], dtype=np.float32)
                if i % 2:
                    boxes[:, [0, 2]] -= 140
                yield InferenceResult(i, crop, boxes, np.array([.8, .7]), np.array([1, 2]), 1., 2., 3., 6.)

        with patch.object(self.pipe, "_stream_inputs", side_effect=parts):
            results = list(self.pipe.stream_frames(iter([self.frame] * 3)))
        self.assertEqual([r.frame_idx for r in results], [0, 1, 2])
        for r in results:
            self.assertIs(r.frame_bgr, self.frame)
            self.assertEqual(r.class_ids.tolist(), [1, 2])
            self.assertEqual(r.boxes.tolist(), [[145, 20, 155, 30], [155, 20, 165, 30]])

    def test_early_close(self):
        with patch.object(self.pipe._sync_runner, "infer", return_value=np.empty((1, 0, 6))):
            stream = self.pipe.stream_frames(iter([self.frame] * 40))
            self.assertEqual(next(stream).frame_idx, 0)
            stream.close()
            self.assertFalse(any(t.name in ("cpu-consumer", "video-producer") for t in threading.enumerate()))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            list(self.pipe.stream_frames(iter([None])))
        with self.assertRaises(ValueError):
            run_image_inference(self.pipe._sync_runner, None)

    def test_consumer_failure(self):
        with patch.object(self.pipe._sync_runner, "infer", side_effect=RuntimeError("infer failed")):
            with self.assertRaisesRegex(RuntimeError, "infer failed"):
                list(self.pipe.stream_frames(iter([self.frame] * 40)))

    def test_async_failure(self):
        self.pipe.use_async_ov = True
        with patch("openvino.AsyncInferQueue", side_effect=RuntimeError("init failed")):
            with self.assertRaisesRegex(RuntimeError, "init failed"):
                list(self.pipe.stream_frames(iter([self.frame] * 40)))


if __name__ == "__main__":
    unittest.main()
