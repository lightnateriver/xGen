"""Exercise the B3 shell routes with a recording stub. No torch or hardware required."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh"
EXAMPLE_SP4 = ROOT / "example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3_sp4.sh"
XGEN = ROOT / "tools/h3_sp8/xgen.sh"


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Linux Bash launcher")
class B3LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        stub = self.folder / "python"
        stub.write_text("""#!/bin/bash
set -eu
printf '%s\\n' "$*" >> "$TRACE"
if [[ "$1" == -m ]]; then
    printf '%s\\n' "$H3_NOISE_MODE:$H3_FINAL_ADALN $H3_QUANT_A2A_SPLIT $H3_VC_KGROUP" >> "$TRACE"
    printf '%s\\n' "$ASCEND_CUSTOM_OPP_PATH" >> "$TRACE"
    printf 'text=%s debug=%s\\n' "${H3_TEXT_ENCODER_RESIDENT:-0}" "${DEBUG_TIME:-unset}" >> "$TRACE"
fi
""")
        stub.chmod(0o755)
        for name in ["weights/model_index.json", "dit/config.json", "table", "stock/op_api/lib/libcust_opapi.so",
                     "opt/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/vc_laser_int8pv_vec.h",
                     "inputs/prompt.txt", *(f"inputs/ref0{i}.png" for i in range(1, 6))]:
            path = self.folder / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("fixture")
        self.trace = self.folder / "calls"
        self.env = dict(PATH=f"{self.folder}:{os.environ['PATH']}", TRACE=str(self.trace),
                        H3_MODEL=str(self.folder / "weights"), H3_DIT=str(self.folder / "dit"),
                        H3_ADALN=str(self.folder / "table"), H3_INPUTS=str(self.folder / "inputs"),
                        H3_VC_ATTN_OPT_DIR=str(self.folder / "opt"), H3_VC_ATTN_STOCK_DIR=str(self.folder / "stock"),
                        H3_RUN=str(self.folder / "run with spaces"))

    def launch(self, *args, ok=True):
        result = subprocess.run(["bash", str(EXAMPLE), *args], cwd=self.folder, env=self.env,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return self.trace.read_text() if self.trace.is_file() else ""

    def launch_sp4(self, *args, ok=True):
        result = subprocess.run(["bash", str(EXAMPLE_SP4), *args], cwd=self.folder, env=self.env,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return self.trace.read_text() if self.trace.is_file() else ""

    def test_performance_forwards_peak_and_checks_media(self):
        self.env["DEBUG_TIME"] = "1"
        calls = self.launch("performance")
        self.assertIn("--check-image5", calls)
        self.assertIn("run_xgen.py peak image5 3", calls)
        self.assertIn("omni:int8 2,3,2 32", calls)
        self.assertIn("text=1 debug=unset", calls)
        self.assertIn(f"{self.folder}/opt:{self.folder}/stock", calls)
        self.assertIn("--image5-benchmark", calls)
        self.assertNotIn("example/diffusers/infer.py", calls)
        self.launch("performance", ok=False)  # Never overwrite an existing run.

    def test_auto_keeps_residency_and_cli_overrides(self):
        calls = self.launch("auto", "--prompt", "new text", "--reference_paths", "one.png", "two.mp4")
        self.assertIn("--h3_dit_residency auto", calls)
        self.assertIn("--prompt new text --reference_paths one.png two.mp4", calls)
        self.assertIn("--h3_noise_mode omni --h3_final_adaln int8", calls)
        self.assertNotIn("--h3_condition_overlap", calls)
        self.assertNotIn("ref01.png", calls)

    def test_no_argument_single_request(self):
        calls = self.launch()
        self.assertIn("--prompt fixture", calls)
        self.assertIn("/inputs/ref05.png", calls)
        self.assertNotIn("run_xgen.py", calls)

    def test_bad_mode_extra_args_and_wrong_devices(self):
        self.launch("unknown", ok=False)
        self.launch("performance", "--sp", "4", ok=False)
        self.env["ASCEND_RT_VISIBLE_DEVICES"] = "0"
        for mode in ("auto", "performance"):
            self.assertNotIn("torch.distributed.run", self.launch(mode, ok=False))

    def test_historical_switches_and_missing_v6(self):
        self.env.update(H3_NOISE_MODE="legacy", H3_FINAL_ADALN="bf16")
        self.assertIn("legacy:bf16", self.launch("performance"))
        self.env["H3_VC_ATTN_OPT_DIR"] = str(self.folder / "missing")
        self.env["H3_RUN"] += "-bad"
        self.launch("performance", ok=False)
        self.assertFalse(Path(self.env["H3_RUN"]).exists())

    def test_sp4_performance_launches_four_ranks(self):
        calls = self.launch_sp4("performance")
        self.assertIn("--nproc_per_node=4", calls)
        self.assertIn("run_xgen.py peak image5 3", calls)
        self.assertIn("--check-image5", calls)
        self.assertIn("--image5-benchmark", calls)
        self.assertNotIn("--nproc_per_node=8", calls)
        self.assertNotIn("example/diffusers/infer.py", calls)

    def test_sp8_entry_stays_eight_ranks_without_hint(self):
        calls = self.launch("performance")
        self.assertIn("--nproc_per_node=8", calls)

    def test_xgen_driver_rank_count_is_explicit(self):
        """N comes from H3_NPUS only: bad values fail, and matching devices are honoured."""
        def run_xgen(**env):
            return subprocess.run(["bash", str(XGEN), "peak", "image5", "1"], cwd=self.folder,
                                  env={**self.env, **env}, capture_output=True, text=True, timeout=10)

        self.assertEqual(run_xgen(H3_NPUS="3").returncode, 2)          # 56 heads do not split by 3
        self.assertEqual(run_xgen(H3_NPUS="4", ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7").returncode, 2)
        self.assertEqual(run_xgen(H3_NPUS="4", H3_DEVICES="0,1").returncode, 2)
        self.trace.unlink(missing_ok=True)
        result = run_xgen(H3_NPUS="4")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.trace.read_text()
        self.assertIn("--nproc_per_node=4", calls)
        self.assertIn("run_xgen.py peak image5 1", calls)
        self.assertIn("SP4 devices=0,1,2,3", result.stdout)

    def test_xgen_accepts_a_pre_created_empty_run_dir(self):
        """run_sp4_profile.sh creates H3_RUN first; the driver must reuse it while empty."""
        Path(self.env["H3_RUN"]).mkdir(parents=True)
        calls = self.launch("performance")
        self.assertIn("--nproc_per_node=8", calls)
        self.assertEqual(self.launch("performance", ok=False), self.trace.read_text())
