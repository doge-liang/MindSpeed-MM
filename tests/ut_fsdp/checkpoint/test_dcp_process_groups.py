# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from mindspeed_mm.fsdp.checkpoint import dcp_checkpointer as ckpt


@pytest.fixture(autouse=True)
def reset_checkpointer_state(monkeypatch):
    cp = ckpt.DistributedCheckpointer
    for attr in ("_sync_process_group", "_async_process_group", "_process_group_world", "dcp_save_future"):
        monkeypatch.setattr(cp, attr, None)


def test_dcp_process_group_cache_and_world_reset(monkeypatch):
    cp = ckpt.DistributedCheckpointer
    monkeypatch.setattr(ckpt.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(ckpt.dist, "group", SimpleNamespace(WORLD=None))
    assert cp._get_dcp_process_group() is None
    assert cp._process_group_world is None

    created = []
    monkeypatch.setattr(ckpt.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ckpt.dist, "new_group", lambda backend=None: created.append(backend) or object())
    monkeypatch.setattr(ckpt, "IS_DEVICE_AVAILABLE", False)

    world1, world2 = object(), object()
    monkeypatch.setattr(ckpt.dist, "group", SimpleNamespace(WORLD=world1))
    g_sync = cp._get_dcp_process_group()
    g_async = cp._get_dcp_process_group(save_async=True)
    assert g_sync is not g_async
    assert cp._get_dcp_process_group() is g_sync
    assert cp._get_dcp_process_group(save_async=True) is g_async
    assert created == ["gloo", "gloo"]

    monkeypatch.setattr(ckpt.dist, "group", SimpleNamespace(WORLD=world2))
    monkeypatch.setattr(ckpt, "IS_DEVICE_AVAILABLE", True)
    monkeypatch.setattr(ckpt, "get_dist_comm_backend", lambda cpu=False: "cpu:gloo,npu:hccl")
    g_sync_2 = cp._get_dcp_process_group()
    assert g_sync_2 is not g_sync
    assert cp._async_process_group is None
    assert created[-1] == "cpu:gloo,npu:hccl"


def test_load_and_execute_save_pass_expected_process_groups(monkeypatch, tmp_path):
    cp = ckpt.DistributedCheckpointer
    sync_pg, async_pg, explicit_pg = object(), object(), object()
    calls = []
    group_lookups = []

    def fake_get_group(cls, save_async=False):
        group_lookups.append(save_async)
        return async_pg if save_async else sync_pg

    monkeypatch.setattr(cp, "_get_dcp_process_group", classmethod(fake_get_group))
    monkeypatch.setattr(ckpt, "IS_DEVICE_AVAILABLE", False)
    monkeypatch.setattr(ckpt, "get_parallel_state", lambda: None)
    monkeypatch.setattr(ckpt.dist, "is_initialized", lambda: False)

    empty_cache = MagicMock()
    sync_device = MagicMock()
    monkeypatch.setattr(ckpt, "empty_cache", empty_cache)
    monkeypatch.setattr(ckpt, "synchronize", sync_device)
    monkeypatch.setattr(ckpt.dcp, "save", lambda **kw: calls.append(("save", kw["process_group"])))
    monkeypatch.setattr(ckpt.dcp, "async_save", lambda **kw: calls.append(("async_save", kw["process_group"])) or MagicMock())
    monkeypatch.setattr(ckpt.dcp, "load", lambda **kw: calls.append(("load", kw["process_group"])))

    cp.execute_save(save_state={}, storage_writer=MagicMock(), save_async=False)
    cp.execute_save(save_state={}, storage_writer=MagicMock(), save_async=True)
    empty_cache.assert_not_called()
    sync_device.assert_not_called()

    ckpt_dir = tmp_path / "release"
    ckpt_dir.mkdir()
    (ckpt_dir / ".metadata").write_text("", encoding="utf-8")
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("release", encoding="utf-8")
    state = {"model": torch.nn.Linear(2, 1, bias=False)}
    cp.load(str(tmp_path), state, storage_reader=MagicMock())
    cp.load(str(tmp_path), state, process_group=explicit_pg, storage_reader=MagicMock())

    assert calls == [
        ("save", sync_pg),
        ("async_save", async_pg),
        ("load", sync_pg),
        ("load", explicit_pg),
    ]
    assert group_lookups == [False, True, False]
