import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eda
import preprocess
import verify_processed as verify


class DataTests(unittest.TestCase):
    def test_preserve_raw_and_existing_output(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "existing"
            out.mkdir()
            keep = out / "keep"
            keep.write_bytes(b"unchanged")
            for target, error in ((raw / "dataset", ValueError), (raw.parent, ValueError),
                                  (out, FileExistsError)):
                with self.assertRaises(error):
                    preprocess.run_preprocess(raw, target, 6, 6, 400, 95, 42, 1)
            self.assertEqual(keep.read_bytes(), b"unchanged")

    def test_invalid_hash_distance(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            raw = Path(tmp) / "raw"
            with self.assertRaisesRegex(ValueError, "pHash"):
                preprocess.run_preprocess(raw, out, 6, -1, 400, 95, 42, 1)
            with self.assertRaisesRegex(ValueError, "pHash"):
                eda.run_eda(raw, out, 1, -1)
            with self.assertRaisesRegex(ValueError, "pHash"):
                verify.run_verification(raw, Path(tmp) / "processed", out, 6, -1, 1)
            self.assertFalse(out.exists())

    def test_hash_detects_label_edit_without_count_change(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            for split in verify.SPLITS:
                (raw / split / "images").mkdir(parents=True)
            (raw / "classid.csv").touch()
            label = raw / "label.txt"
            label.write_bytes(b"one")
            baseline = {"total_images": 0, "splits": {s: {"total_images": 0} for s in verify.SPLITS},
                        "raw_sha256": eda.raw_sha256(raw)}
            self.assertTrue(verify.verify_raw_untouched(raw, baseline)["passed"])
            label.write_bytes(b"two")
            self.assertFalse(verify.verify_raw_untouched(raw, baseline)["passed"])

    def test_missing_manifest_fails(self):
        for manifest in (None, verify.pd.DataFrame({"stem": ["0001"]})):
            result = verify.verify_crop_bbox_alignment(ROOT, ROOT, ROOT, manifest, verify.pd.DataFrame(), 6)
            self.assertFalse(result["passed"])

    def test_manifest_rejects_wrong_source_and_crop(self):
        raw = ROOT / "data/raw/dataset"
        processed = ROOT / "data/processed"
        manifest = verify.pd.read_csv(processed / "split_manifest.csv", nrows=1,
                                      dtype={"stem": str, "orig_stem": str})
        for field, value, message in (("orig_md5", "0" * 32, "Source MD5"),
                                       ("orig_split", "..", "Invalid source"),
                                       ("new_w", 0, "Invalid crop")):
            changed = manifest.assign(**{field: value})
            with self.assertRaisesRegex(ValueError, message):
                verify.verify_crop_bbox_alignment(raw, processed, ROOT, changed, verify.pd.DataFrame(), 6)

    def test_metadata_matches_generator(self):
        raw = ROOT / "data" / "raw"
        classes, _ = preprocess.load_and_clean_classes(raw, raw / "dataset")
        check, _, vn = verify.verify_yaml_and_metadata(ROOT / "data" / "processed")
        self.assertTrue(check["passed"], check["issues"])
        self.assertEqual(classes.set_index("ID")["classes-vn"].to_dict(), vn)
        self.assertEqual(len(eda.FLIP_SENSITIVE_CLASS_IDS), 20)
        self.assertNotIn(77, eda.FLIP_SENSITIVE_CLASS_IDS)
