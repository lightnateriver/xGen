import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def cli():
    path = Path(__file__).resolve().parents[2] / "example/diffusers/infer_magi2_482b.py"
    spec = importlib.util.spec_from_file_location("magi2_release_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_inspection_without_device(cli, capsys):
    cli.main(["--inspect", "--world-size", "8"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["shards_checked"] == 0
    assert summary["dit_resident_gib_per_rank"] == 142.806


def test_batch_and_json_caption(cli, tmp_path):
    img = tmp_path / "frame.png"
    Image.new("RGB", (16, 16)).save(img)
    caption = tmp_path / "caption.json"
    caption.write_text('{"scene":"rain"}', encoding="utf-8")
    samples = tmp_path / "samples.json"
    samples.write_text(
        json.dumps(
            [
                {"prompt": "ref_1", "reference_groups": [{"image_path": str(img)}], "name": "ref"},
                {"prompt_file": str(caption), "image": str(img), "fps": 12.5, "resolution": "540p"},
            ]
        ),
        encoding="utf-8",
    )
    args = cli.parser().parse_args(["--samples", str(samples), "--output", str(tmp_path), "--skip-existing"])
    jobs = list(cli.requests(args))
    assert jobs[0][0].reference_groups == [{"image_path": str(img)}]
    assert jobs[1][0].prompt.strip() == "scene:rain"
    assert jobs[1][0].image == str(img) and jobs[1][0].fps == 12.5
    Path(jobs[0][1]).touch()
    assert list(cli.requests(args)) == jobs[1:]


def test_reject_bad_sample_before_load(cli, tmp_path):
    path = tmp_path / "batch.json"
    path.write_text('[{"prompt":"test","name":"../bad"}]', encoding="utf-8")
    args = cli.parser().parse_args(["--samples", str(path)])
    with pytest.raises(ValueError, match="filename"):
        list(cli.requests(args))
