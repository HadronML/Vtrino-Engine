"""E-H19 5: OS の分（os_reserve）を固定の 6GiB でなく、起動時の実測か OS ごとの目安で決める。

- 明示の設定（os_reserve_bytes）があればそれを使う（従来どおり）。
- 実機の照会で「今使える RAM」が分かれば、installed − available ＋ 余裕 1GiB（今動いている OS とアプリの実使用＋余裕）。
- 設計の target（照会なし）は OS ごとの目安: NVIDIA（Linux）2GiB、Apple（macOS）4GiB。
- 「今使える RAM」の読み取り: Linux は /proc/meminfo の MemAvailable、macOS は vm_stat の free＋inactive＋speculative＋purgeable。
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from vtrino_engine.config import load_settings
from vtrino_engine.config.hardware import GiB, linux_mem_available, macos_mem_available, target_hardware
from vtrino_engine.config.memory import compute_plan, effective_os_reserve, target_geometry


def _os_item(settings: object, hw: object) -> int:
    plan = compute_plan(settings, target_geometry(), hw)  # type: ignore[arg-type]
    return next(i.bytes for i in plan.items if i.name == "os_reserve")


def test_design_targets_use_per_os_estimates() -> None:
    s = load_settings(None, {})
    assert effective_os_reserve(s, target_hardware("nvidia-32gb-12gb")) == 2 * GiB
    assert effective_os_reserve(s, target_hardware("nvidia-24gb-12gb")) == 2 * GiB
    assert _os_item(load_settings(None, {"backend": "mlx"}), target_hardware("apple-32gb")) == 4 * GiB


def test_explicit_setting_wins() -> None:
    s = load_settings(None, {"os_reserve_bytes": 3 * GiB})
    hw = replace(target_hardware("nvidia-32gb-12gb"), host_available_bytes=20 * GiB)
    assert effective_os_reserve(s, hw) == 3 * GiB
    assert effective_os_reserve(load_settings(None, {"os_reserve_bytes": 6 * GiB}), target_hardware("nvidia-32gb-12gb")) == 6 * GiB


def test_detected_available_memory_sets_the_reserve() -> None:
    hw = replace(target_hardware("nvidia-24gb-12gb"), host_available_bytes=19 * GiB)
    s = load_settings(None, {})
    assert effective_os_reserve(s, hw) == hw.host_ram_bytes - 19 * GiB + 1 * GiB
    assert _os_item(s, hw) == hw.host_ram_bytes - 19 * GiB + 1 * GiB


def test_meminfo_and_vm_stat_parsers() -> None:
    meminfo = "MemTotal:       32768000 kB\nMemFree:         1000000 kB\nMemAvailable:   20000000 kB\n"
    assert linux_mem_available(meminfo) == 20_000_000 * 1024
    vm = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                                4000.\n"
          "Pages active:                            100000.\nPages inactive:                           50000.\n"
          "Pages speculative:                         1000.\nPages purgeable:                           500.\n")
    assert macos_mem_available(vm) == (4000 + 50000 + 1000 + 500) * 16384
    with pytest.raises(ValueError):
        linux_mem_available("MemTotal: 1 kB\n")
