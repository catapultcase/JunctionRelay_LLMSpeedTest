import argparse
import json
import os
import re
import shlex
import subprocess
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

    def _strata_target(self, strata_bin, argv_line):
        target = {"api": "http://h:1", "ssh": "u@h", "engine": "strata",
                  "strata_bin": strata_bin}

        def fake_ssh(t, cmd, timeout=60):
            if "printf" in cmd:
                return 0, "/home/bench"
            if "pgrep" in cmd:
                return 0, argv_line
            if "--version" in cmd:
                return 0, "strata 1.2.3 (build abcdef; linux)\n"
            if "readlink" in cmd:
                parts = shlex.split(cmd)
                paths = [parts[i + 1] for i, p in enumerate(parts) if p == "--"]
                return 0, "\n".join(paths) + "\n"
            return 0, ""

        return target, fake_ssh

    def test_config_strata_expands_home_on_the_target(self):
        target, fake_ssh = self._strata_target(
            "$HOME/strata/current/strata",
            "123 /home/bench/strata/current/strata --serve\n")
        with mock.patch.dict(os.environ, {"HOME": "/home/coord"}), \
             mock.patch.object(bench, "TARGETS", {"s": target}), \
             mock.patch.object(bench, "_ssh", side_effect=fake_ssh), \
             mock.patch.object(bench, "http_json", return_value={}):
            cfg = bench.config_strata(target, "model")
        self.assertIn("Strata 1.2.3", cfg["engine"])
        self.assertNotIn("source build", cfg["engine"])

    def test_config_strata_different_binary_is_still_a_source_build(self):
        target, fake_ssh = self._strata_target(
            "$HOME/strata/current/strata",
            "123 /home/bench/src/strata/target/release/strata --serve\n")
        with mock.patch.dict(os.environ, {"HOME": "/home/coord"}), \
             mock.patch.object(bench, "TARGETS", {"s": target}), \
             mock.patch.object(bench, "_ssh", side_effect=fake_ssh), \
             mock.patch.object(bench, "http_json", return_value={}):
            cfg = bench.config_strata(target, "model")
        self.assertIn("source build", cfg["engine"])

    def test_config_strata_never_uses_coordinator_home(self):
        target = {"api": "http://h:1", "ssh": "u@h", "engine": "strata",
                  "strata_bin": "$HOME/strata/current/strata"}

        def fake_ssh(t, cmd, timeout=60):
            if "printf" in cmd:
                return 0, ""
            if "pgrep" in cmd:
                return 0, "123 /home/coord/strata/current/strata --serve\n"
            if "--version" in cmd:
                return 0, "strata 1.2.3 (build abcdef; linux)\n"
            if "readlink" in cmd:
                parts = shlex.split(cmd)
                paths = [parts[i + 1] for i, p in enumerate(parts) if p == "--"]
                return 0, "\n".join(paths) + "\n"
            return 0, ""

        with mock.patch.dict(os.environ, {"HOME": "/home/coord"}), \
             mock.patch.object(bench, "TARGETS", {"s": target}), \
             mock.patch.object(bench, "_ssh", side_effect=fake_ssh), \
             mock.patch.object(bench, "http_json", return_value={}):
            cfg = bench.config_strata(target, "model")
        self.assertIn("source build", cfg["engine"])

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


class DiskSampling(unittest.TestCase):
    def _sampler(self, os_kind="linux", containers=False):
        s = bench.DiskSampler.__new__(bench.DiskSampler)
        s.ssh_host, s.os_kind, s.containers = "u@h", os_kind, containers
        s.samples, s._prev, s._prev_t = [], None, None
        return s

    def test_rate_uses_the_measured_interval(self):
        s = self._sampler()
        s._record(100_000_000, 10.0)
        s._record(300_000_000, 14.0)     # 200 MB over 4 s, not the nominal 2 s
        s._record(800_000_000, 16.0)     # 500 MB over 2 s
        self.assertEqual(s.samples, [50.0, 250.0])

    def test_failed_container_probe_is_missing_not_zero(self):
        s = self._sampler(containers=True)
        with mock.patch.object(bench.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, "0 0\n", "")):
            self.assertIsNone(s._probe())
        with mock.patch.object(bench.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, "0 3\n", "")):
            self.assertEqual(s._probe(), 0.0)
        with mock.patch.object(bench.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, "123 2\n", "")):
            self.assertEqual(s._probe(), 123.0)

    def test_zero_read_on_linux_is_a_real_zero(self):
        s = self._sampler()
        with mock.patch.object(bench.subprocess, "run",
                               return_value=subprocess.CompletedProcess([], 0, "0\n", "")):
            self.assertEqual(s._probe(), 0.0)


class RemoteShellSafety(unittest.TestCase):
    def test_weights_probe_refuses_a_hostile_path(self):
        for path in ("/m/$(touch x).gguf", "/m/a'; id; '.gguf"):
            with mock.patch.object(bench.subprocess, "run") as run:
                self.assertIsNone(bench.weights_gb_via_ssh("u@h", path))
                run.assert_not_called()

    def test_weights_probe_passes_a_path_as_one_quoted_token(self):
        seen = {}

        def fake_run(argv, **kw):
            seen["cmd"] = argv[-1]
            return subprocess.CompletedProcess(argv, 0, "2000000000\n", "")

        with mock.patch.object(bench.subprocess, "run", side_effect=fake_run):
            self.assertEqual(bench.weights_gb_via_ssh("u@h", "/m/my model.gguf"), 2.0)
        self.assertIn("'/m/my model.gguf'", seen["cmd"])

    def test_weights_probe_passes_a_split_glob_as_one_quoted_token(self):
        seen = {}

        def fake_run(argv, **kw):
            seen["cmd"] = argv[-1]
            return subprocess.CompletedProcess(argv, 0, "4000000000\n", "")

        with mock.patch.object(bench.subprocess, "run", side_effect=fake_run):
            self.assertEqual(bench.weights_gb_via_ssh("u@h", "/m/model-00001-of-00005.gguf"), 4.0)
        self.assertIn("'/m/model-*-of-00005.gguf'", seen["cmd"])

    def test_weights_probe_refuses_a_hostile_split_glob(self):
        with mock.patch.object(bench.subprocess, "run") as run:
            self.assertIsNone(bench.weights_gb_via_ssh("u@h", "/m/$(touch x)-00001-of-00005.gguf"))
            run.assert_not_called()

    def test_source_repo_refuses_a_hostile_folder(self):
        target = {"os": "linux", "ssh": "u@h"}
        for path in ("/m/$(touch x)/w.gguf", "/m/a'; id; '/w.gguf"):
            with mock.patch.object(bench, "_ssh", return_value=(0, "")) as ssh:
                self.assertIsNone(bench.source_repo(target, path))
                ssh.assert_not_called()


class Regressions20261209(unittest.TestCase):
    """What one box swapping engines broke on 2026-12-09, each as it happened."""

    def setUp(self):
        bench._RUNNING.clear()
        bench._ENGINE.clear()

    def test_engine_auto_asks_the_endpoint(self):
        # A box that swaps engines keeps one target ("engine": "auto"). Detection asks only the endpoint, the
        # way each engine's config reader does; it once looked for one install's process on the box instead.
        def case(running, series, props, front_log):
            bench._ENGINE.clear()
            def http_json(url, timeout=15):
                if url.endswith("/running") and running is not None:
                    return running
                if url.endswith("/props") and props is not None:
                    return props
                raise OSError("no answer")
            t = {"api": "http://h:1", "engine": "auto", **({"front_log": "/f"} if front_log else {})}
            with mock.patch.object(bench, "http_json", side_effect=http_json), \
                 mock.patch.object(bench, "engine_of", side_effect=lambda api, default=None: series or default):
                return bench.target_engine(t)
        self.assertIsNone(case({"running": []}, None, None, False))
        self.assertEqual(case(None, "vllm", None, True), "vllm")
        self.assertEqual(case(None, "tensorfold", None, False), "vllm")
        self.assertEqual(case(None, None, None, True), "dsgb10")
        self.assertEqual(case(None, None, {"n_ctx": 1}, False), "strata")
        with self.assertRaises(SystemExit):
            case(None, None, None, False)
        self.assertEqual(bench.target_engine({"engine": "strata"}), "strata")

    def test_two_targets_with_one_alias_name_the_run_by_its_own_target(self):
        # Two targets on one box shared its alias; the run of the second named its rows from the first
        # (another engine's model, so the wrong name). The run's own --target answers first.
        targets = {"first": {"api": "http://h:1", "ssh": "u@h", "alias": "box-a", "engine": "dsgb10", "source_repo": "pub/Old-Model"},
                   "second": {"api": "http://h:1", "ssh": "u@h", "alias": "box-a", "engine": "vllm"}}
        with mock.patch.object(bench, "TARGETS", targets), mock.patch.object(bench, "CHOSEN_TARGET", "second"), \
             mock.patch.object(bench, "config_vllm", return_value={"source_repo": "pub/New-Model"}), \
             mock.patch.object(bench, "catalog_name", side_effect=lambda n: n.lower()):
            self.assertEqual(bench.running_name("box-a"), "new-model")

    def test_every_config_carries_the_suite_version(self):
        # Rows without suite_version form their own "unversioned" era on JR's Benchmarks page and compare with
        # nothing (220 such rows were deleted on 2026-12-09). Every config the suite posts names its version.
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.py")).read()
        builders = re.findall(r'cfg = \{[^}]*"suite": SUITE[^}]*\}', src)
        self.assertGreaterEqual(len(builders), 5)
        for b in builders:
            self.assertIn('"suite_version": SUITE_VERSION', b, b[:120])

    def test_no_tracked_file_names_one_install(self):
        # The suite ships to people who are not us: no tracked file names one install's machines, aliases,
        # LAN, account or folders (as JR's HouseNamesRegression). Examples use placeholders (my-box, box-1).
        forbidden = [r"\bbox-(?:ab|cd|abcd)\b", r"(?i)\b(?:nostromo|sevastopol|cheyenne|otago|devmachine|pris)\b",
                     r"\b10\.168\.[0-9]+\.[0-9]+", r"\b192\.168\.10[0-9]\.[0-9]+", r"\brusty6285\b",
                     r"(?i)\b(?:Homelab_Code|JunctionRelay_Build_Scripts|weyland_llms)\b", r"\bspark-ergo(?:-r[0-9])?\b"]
        here = os.path.dirname(os.path.abspath(__file__))
        try:
            files = subprocess.run(["git", "ls-files"], cwd=here, capture_output=True, text=True, check=True).stdout.split()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("no git checkout")
        me = os.path.basename(__file__)
        hits = []
        for f in files:
            if f == me:
                continue
            try:
                text = open(os.path.join(here, f), encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if any(re.search(p, line) for p in forbidden):
                    hits.append(f"{f}:{i}: {line.strip()[:120]}")
        self.assertEqual(hits, [], "\n".join(hits[:40]))


if __name__ == '__main__':
    unittest.main()
