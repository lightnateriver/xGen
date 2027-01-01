"""Two-rank parity with Gloo or PyTorch's in-process distributed test backend."""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_release import (
    CPU,
    load_model,
    run_latents,
    tiny_config,
    tiny_weights,
    write_shards,
)
from x_diffusers.framework.magi2_482b.parallel import run_on_main


def _worker(rank, root, init_uri=None, store=None):
    backend = "gloo" if store is None else "threaded"
    try:
        dist.init_process_group(
            backend, store=store, rank=rank, world_size=2, init_method=init_uri, timeout=timedelta(seconds=60)
        )
        payload = run_on_main(lambda: {"rank": rank, "text": torch.ones(2)}, CPU)
        assert payload["rank"] == 0 and payload["text"].sum() == 2
        with pytest.raises(RuntimeError, match="rank 0 failed"):
            run_on_main(lambda: int("invalid"), CPU)
        model = load_model(tiny_config(), root, CPU)
        streamed = load_model(tiny_config(), root, CPU, block_prefetch=True)
        try:
            for mode in ("i2v", "r2v"):
                latents = run_latents(model, mode, steps=2)
                actual = run_latents(streamed, mode, steps=2)
                torch.testing.assert_close(actual, latents, rtol=0, atol=0)
                torch.save(latents, Path(root) / f"{mode}-{rank}.pt")
        finally:
            streamed.close()
    except BaseException as exc:
        if store is not None:
            from torch.testing._internal.distributed.multi_threaded_pg import (
                ProcessLocalGroup,
            )

            ProcessLocalGroup.exception_handle(exc)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _threaded(root):
    pg = pytest.importorskip("torch.testing._internal.distributed.multi_threaded_pg")
    stores = [dist.FileStore(str(root / "threaded-init"), 2) for _ in range(2)]
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(_worker, rank, str(root), store=stores[rank]) for rank in range(2)]
            for future in futures:
                future.result(timeout=60)
    finally:
        pg.ProcessLocalGroup.reset()
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)


def test_parallel_parity(tmp_path):
    write_shards(tmp_path, tiny_weights())
    model = load_model(tiny_config(), tmp_path, CPU)
    if sys.platform == "win32" or not dist.is_gloo_available():
        _threaded(tmp_path)
    else:
        mp.spawn(_worker, args=(str(tmp_path), (tmp_path / "gloo-init").as_uri()), nprocs=2)
    for mode in ("i2v", "r2v"):
        expected = run_latents(model, mode, steps=2)
        for rank in range(2):
            actual = torch.load(tmp_path / f"{mode}-{rank}.pt", weights_only=True)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
