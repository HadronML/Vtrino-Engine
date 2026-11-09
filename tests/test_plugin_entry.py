"""プラグインの入口の最小テスト。"""
from vtrino_vllm.plugin import register


def test_register_is_callable_without_vllm() -> None:
    """vLLM が無い CPU 環境でも import と呼出しができる。"""
    assert register() is None
