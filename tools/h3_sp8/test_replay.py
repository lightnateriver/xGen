"""CPU-only tests for the benchmark protocol and performance log checks."""
import json
import unittest

from cases import schedule
from verify import EXPECTED, check_ranks


class ReplayTests(unittest.TestCase):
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
