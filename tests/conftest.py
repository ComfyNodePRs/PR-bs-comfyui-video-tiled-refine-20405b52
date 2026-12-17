# SPDX-License-Identifier: GPL-3.0-only
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.dirname(ROOT), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import _fake_comfy  # noqa: E402

_fake_comfy.install()


@pytest.fixture(autouse=True)
def _reset_logs():
    _fake_comfy.SAMPLE_LOG.clear()
    _fake_comfy.ProgressBar.instances.clear()
    yield


@pytest.fixture
def fake():
    return _fake_comfy
