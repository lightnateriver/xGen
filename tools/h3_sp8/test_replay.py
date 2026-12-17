"""CPU-only tests for the benchmark protocol and performance log checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cases import check_inputs, prepare, reference_hashes, schedule, sha256
from verify import EXPECTED, check_image5, check_ranks


class ReplayTests(unittest.TestCase):
    def test_check_only_inputs_consumed_by_each_case(self):
        expected = reference_hashes("image5")
        self.assertEqual(len(expected), 6)
        self.assertEqual(expected, reference_hashes("image10"))
        self.assertEqual(set(reference_hashes("all")) - expected.keys(), {"reference-rain-2p5s.mp4"})
        self.assertEqual(reference_hashes("all"), reference_hashes("video5"))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in expected:
                (folder / name).write_bytes((name + "\n").encode())
            fixture = {name: sha256(folder / name) for name in expected}
            with patch("cases.reference_hashes", return_value=fixture):
                self.assertTrue(check_inputs(folder, "image5", require_match=True)[2])
                (folder / "prompt.txt").write_bytes(b"prompt.txt\r\n")
                with self.assertRaisesRegex(ValueError, "prompt.txt"):
                    check_inputs(folder, "image5", require_match=True)
                self.assertEqual(prepare(folder, "image5", folder), "prompt.txt")
                self.assertFalse(json.loads((folder / "inputs.json").read_bytes())["matches_reference"])
                (folder / "ref05.png").unlink()
                with self.assertRaises(FileNotFoundError):
                    check_inputs(folder, "image5", require_match=True)

    def test_image5_benchmark_checks_full_schedule_and_settings(self):
        inputs = dict(matches_reference=True, sha256=reference_hashes("image5"))
        rows = [dict(id=name, mp4=name + ".mp4", case=key, recipe="peak", warmup=warm, frames=124,
                     noise_mode="omni", final_adaln="int8", seconds=43, wall_seconds=44, peak_allocated_gib=38)
                for key, name, warm in schedule("image5", 3)]
        log = "H3 ref2va noise mode=omni H3 final AdaLN mode=int8 S_real=48957 S_padded=49152 enabled=expcast"
        check_image5(rows, inputs, log)
        with self.assertRaisesRegex(ValueError, "hashes"):
            check_image5(rows, {**inputs, "sha256": {}}, log)
        with self.assertRaisesRegex(ValueError, "warmup"):
            check_image5(rows[:-1], inputs, log)
        for change in (dict(id="image5"), dict(recipe="matched"), dict(warmup=True), dict(seconds=float("nan")),
                       dict(noise_mode="legacy"), dict(final_adaln="bf16"), dict(frames=120)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_image5([*rows[:-1], {**rows[-1], **change}], inputs, log)
        for bad_log in (log.replace("48957", "48958"), log.replace("int8", "bf16"), log + " fallback=sdpa"):
            with self.assertRaises(ValueError):
                check_image5(rows, inputs, bad_log)

    def test_warmup_precedes_repeats(self):
        rows = list(schedule("all", 2))
        self.assertEqual([r[1] for r in rows], [
            "warm_image5", "image5", "image5_2", "warm_image10", "image10",
            "image10_2", "warm_video5", "video5", "video5_2",
        ])
        self.assertEqual([r[2] for r in rows], [True, False, False] * 3)
        with self.assertRaises(ValueError):
            list(schedule("image5", 0))

    @staticmethod
    def log(change=None, ranks=8):
        entries = []
        for warm in (True, False):
            for rank in reversed(range(ranks)):
                hits = dict(EXPECTED, frames=124 if rank == 0 else 0, audio_reuse=1,
                            encoder_reuse=1, decoder_reuse=1)
                if warm:
                    hits = {"adaln_misses": 20}
                elif rank == 7 and change:
                    hits.update(change)
                item = dict(rank=rank, phase="forward", profile="performance", hits=hits)
                entries.append("worker XGEN_H3 " + json.dumps(item))
        return "\n".join(entries)

    def test_require_complete_steady_state(self):
        requests = [{"warmup": True}, {"id": "image5", "frames": 124}]
        check_ranks(requests, self.log())
        for key in ("native_mask", "frames", "dit_upload_bytes", "adaln_misses", "pv7_k4096"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_ranks(requests, self.log({key: 17}))
        with self.assertRaisesRegex(ValueError, "rank 7"):
            check_ranks(requests, self.log(ranks=7))


if __name__ == "__main__":
    unittest.main()
