"""Build the opt-in extension outside inference in a matching NPU environment."""
from pathlib import Path
import os


def build(output_dir, *, stack=False):
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("MAX_JOBS", "2")
    import torch_npu
    from torch.utils.cpp_extension import load

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    npu = Path(torch_npu.__file__).parent
    toolkit = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    return load(
        name="h3_block_executor_native",
        sources=[str(Path(__file__).with_name("stack.cpp" if stack else "block.cpp"))],
        extra_include_paths=[str(npu / "include"), str(toolkit / "include")],
        extra_cflags=["-O2", "-g0", "-std=c++17"],
        extra_ldflags=["-L" + str(npu / "lib"), "-ltorch_npu", "-Wl,-rpath," + str(npu / "lib")],
        build_directory=str(directory),
        verbose=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Separate build/cache directory")
    parser.add_argument("--stack", action="store_true", help="Build the 50-layer 910B executor")
    args = parser.parse_args()
    print(build(args.output, stack=args.stack).__file__)
