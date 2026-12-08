import argparse
import json
import os
import tempfile
import unittest
from unittest import mock

import bench
import summary


class DecodeOverlap(unittest.TestCase):
    def setUp(self):
        bench._RUNNING.clear()
        bench._KEYS.clear()

    def test_unequal_stream_rates(self):
        self.assertAlmostEqual(bench.decode_overlap([
            {"output_tokens": 100, "gen_tps": 10},
            {"output_tokens": 100, "gen_tps": 20}], 10), 1.485)
        self.assertIsNone(bench.decode_overlap([], 0))

    def test_alias_with_unreadable_weights_does_not_abort_the_run(self):
        target = {"api": "http://h:1", "machine": "M", "ssh": "u@h", "os": "linux",
                  "engine": "vllm", "alias": "box-a"}
        args = argparse.Namespace(parallel=4, record_refusals=False, llb=False)
        good_row = {"model": "ok", "machine": "M", "metric": "gen_tok_s", "scenario": "4k",
                    "configJson": "{}", "source": "test", "notes": None, "capturedAt": "now"}

        def fake_bench(api, model, *a, **kw):
            if model == "box-a":
                raise RuntimeError("no weights")
            return [good_row]

        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "gpu_stamp.json")
            with mock.patch.object(bench, "TARGETS", {"gpu": target}), \
                 mock.patch.object(bench, "config_vllm", side_effect=RuntimeError("no weights")), \
                 mock.patch.object(bench, "bench_model", side_effect=fake_bench) as bm:
                self.assertIsNone(bench.model_label("box-a"))
                rows = bench.bench_target("gpu", target, ["box-a", "ok"], args,
                                          lambda r: None, bench.DEPTHS, None, {}, out, [])
            self.assertEqual(bm.call_count, 2)
            self.assertEqual(rows, [good_row])
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                self.assertEqual(json.load(f)["rows"], [good_row])

    def test_api_key_matches_by_exact_origin(self):
        targets = {
            "gpu": {"api": "http://h:1", "ssh": "u@h", "key_file": "/keys/gpu"},
            "gpu2": {"api": "http://h:11", "ssh": "u@h", "key_file": "/keys/gpu2"},
        }

        def fake_ssh(t, cmd, timeout=60):
            return 0, "key-" + t["api"] + "\n"

        with mock.patch.object(bench, "TARGETS", targets), \
             mock.patch.object(bench, "_ssh", side_effect=fake_ssh):
            self.assertEqual(bench.api_key("http://h:11/v1/models"), "key-http://h:11")
            self.assertEqual(bench.api_key("http://h:1/v1/models"), "key-http://h:1")

    def test_config_strata_labels_an_installed_launcher_as_the_release(self):
        target = {"api": "http://h:1", "ssh": "u@h", "engine": "strata",
                  "strata_bin": "$HOME/.local/bin/strata"}

        def fake_ssh(t, cmd, timeout=60):
            if "pgrep" in cmd:
                return 0, "123 $HOME/.local/bin/strata --serve\n"
            if "--version" in cmd:
                return 0, "strata 1.2.3 (build abcdef; linux)\n"
            return 0, ""

        with mock.patch.object(bench, "TARGETS", {"s": target}), \
             mock.patch.object(bench, "_ssh", side_effect=fake_ssh), \
             mock.patch.object(bench, "http_json", return_value={}):
            cfg = bench.config_strata(target, "model")
        self.assertIn("Strata 1.2.3", cfg["engine"])
        self.assertNotIn("source build", cfg["engine"])

    def test_summary_warns_on_mixed_suite_versions(self):
        rows = [{"configJson": json.dumps({"suite_version": "5"})},
                {"configJson": json.dumps({"suite_version": "4"})}]
        label = summary.version_label(rows)
        self.assertIn("MIXED", label)
        self.assertIn("v5", label)
        self.assertIn("v4", label)
        self.assertEqual(summary.version_label(rows[:1]), "suite v5")

    def test_docs_are_consistent_and_complete(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "ARCHITECTURE.md")) as f:
            arch = f.read()
        self.assertNotIn("summed tokens over summed decode time", arch)
        with open(os.path.join(here, "bench.py")) as f:
            src = f.read()
        field_comments = src[:src.index("def load_targets")]
        self.assertIn("front_log", field_comments)
        self.assertIn("dsgb10_repo", field_comments)
        with open(os.path.join(here, "targets.example.json")) as f:
            example = json.load(f)
        dsgb = next(e for e in example.values() if e.get("engine") == "dsgb10")
        for key in ("front_log", "dsgb10_repo", "source_repo", "quant", "kv"):
            self.assertIn(key, dsgb)


if __name__ == '__main__':
    unittest.main()
