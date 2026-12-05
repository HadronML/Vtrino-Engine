"""E-H18 実機（RTX 3060・RAM 31GiB）の回帰: N-gram 表と embedding の memmap は読取り専用（MAP_SHARED・PROT_READ）。

写し書き（mode="c"）は Linux の既定（vm.overcommit_memory=0）で写像全体が commit に数えられ、48GB の N-gram 表が
RAM 31GiB の host で ENOMEM（起動できない）になった。読取り専用の写像は commit に数えられない。
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np

from vtrino_engine.backends.reference import loader


def test_table_memmaps_are_read_only_not_copy_on_write() -> None:
    import re

    src = inspect.getsource(loader)
    assert not re.search(r'np\.memmap\([^)]*mode="c"', src)  # 説明文の中の mode="c" は除く
    assert inspect.getsource(loader._ngram_table).count('mode="r"') == 1
    assert inspect.getsource(loader._memmap_bf16).count('mode="r"') == 1


def test_readonly_tensor_wraps_without_the_not_writable_warning(tmp_path: object) -> None:
    from pathlib import Path

    path = Path(str(tmp_path)) / "t.bin"
    path.write_bytes(bytes(range(16)))
    arr = np.memmap(path, dtype=np.uint8, mode="r", shape=(4, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = loader._readonly_tensor(arr)
    assert not arr.flags.writeable
    assert t.shape == (4, 4) and int(t[1, 2]) == 6
