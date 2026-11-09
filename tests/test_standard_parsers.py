"""標準 Qwen3 parser の CPU toy 検証。vLLM の import・インストール・GPU は不要。

実ソースが無ければ明示的に skip し、存在する場合の SHA 不一致は失敗させる。
VTRINO_VLLM_SOURCE_DIR は vllm パッケージのディレクトリを指定する。
実 template は VTRINO_CHAT_TEMPLATE で指定可能。同様に存在依存 skip と SHA 固定を行う。
抽出した標準 lexer/engine とメソッドを実行し、独自 tool/reasoning parser は実装しない。
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SOURCE_ROOT = Path(
    os.environ.get(
        "VTRINO_VLLM_SOURCE_DIR",
        "/Users/brulee/Documents/Vtrino-PRouter-Experiments/ga-v2/vllm-0.31.0-src/vllm",
    )
)
TEMPLATE_PATH = Path(
    os.environ.get(
        "VTRINO_CHAT_TEMPLATE",
        "/private/var/folders/n6/w0jg8b8d0135rl0w22gf26mm0000gn/T/qcfg/ct.jinja",
    )
)
SOURCE_SHA256 = {
    "parser/qwen3.py": "2fa80f910f0da453c2134027564a3859cb1f2ec01035198b40f11da37fe0ac0a",
    "parser/engine/events.py": "fc094827b5444dd7ec986a430fc26615f0b1a5de4fcd132a4d4e210a4c1c552d",
    "parser/engine/parser_engine_config.py": "20f6629cda81f6f42e27621561ff2091cdaaab4c14dad68cb2aa7fac209bb703",
    "parser/engine/incremental_lexer.py": "2bc1c24768cba2e13420dd0802ff98a4a4f83e3b7337c8c3c0dc49f198eb0cc6",
    "parser/engine/token_id_scanner.py": "5800a7db3ab9dd505f9f6dbdcdcda5b98a4c530e4417d2e0dfadc3b53a7c972e",
    "parser/engine/streaming_parser_engine.py": "57cbafdc8586a33fb45b2a0e22dd04dd73ed8bb3c3fe71591d785d120e9f8a6e",
    "parser/engine/parser_engine.py": "d1075deeb25b4872e92752d7ef0598a07a747afaf2afc56058ec30c6dc1da89a",
    "parser/engine/adapters.py": "7a77bcb86e2129762f4199ee726398a4850b9e207893fc4295f2b759bcfeeb36",
    "parser/engine/registered_adapters.py": "76ba5b45ddec1b85b3a1bb0543fb4b5cecaeca2013090e3df904fdda4ad5fde4",
    "tool_parsers/__init__.py": "dce4b4d6c68f3b3a0ec4ed6ae9dc5b07b55d1ce004530bc2d958a25170ff71a5",
    "tool_parsers/qwen3_engine_tool_parser.py": "3cf83a2a9408d72c79082825464b2c4dea1147ff390289dfb8936c5501114be9",
    "reasoning/__init__.py": "4406ac938655e6cc7282de26c7ae2431e07b9c9156e8ce008dfc3735bc00c624",
    "reasoning/qwen3_engine_reasoning_parser.py": "0a0038bf94ff7b77dffe1a5737c16208f37b06535e1876e2e085f9a63310c742",
}
TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"
TOOL_CALL = (
    "<tool_call>\n<function=lookup>\n<parameter=query>\n東京\n大阪\n</parameter>\n"
    "<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
)


def _verified_text(path: Path, expected: str) -> str:
    """存在依存 skip を明示し、ソース変更を失敗として扱う。"""
    if not path.is_file():
        pytest.skip(f"実ソース存在依存: {path} が無いため未検証")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected, f"固定ソース SHA-256 不一致: {path}"
    return raw.decode("utf-8")


class _ImportsOnly(ast.NodeTransformer):
    """vLLM import だけを除外し、抽出済み依存を同じ名前空間で解決する。"""

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom | None:
        """ネストされた遅延 import も除外する。演算や分岐は変更しない。"""
        return None if node.module and node.module.startswith("vllm") else node


def _exec_nodes(module: ModuleType, tree: ast.Module, filename: str) -> None:
    """抽出 AST を実行し、vLLM import の混入を拒否する。"""
    tree = _ImportsOnly().visit(tree)
    ast.fix_missing_locations(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("vllm") for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert not (node.module and node.module.startswith("vllm"))
    exec(compile(tree, filename, "exec", dont_inherit=True), module.__dict__)  # noqa: S102  # SHA 固定済み AST のみ実行する。


def _method_class(tree: ast.Module, name: str, methods: set[str], bases: list[ast.expr]) -> ast.Module:
    """選択メソッドのみ抽出し、依存の大きいコンストラクタを実行対象から外す。"""
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    cls.bases = bases
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    return ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])


@pytest.fixture(scope="module")
def standard() -> Any:
    """固定済み標準部品を抽出する。vLLM モジュール自体はロードしない。"""
    texts = {name: _verified_text(SOURCE_ROOT / name, sha) for name, sha in SOURCE_SHA256.items()}
    pytest.importorskip("regex", reason="標準 lexer の依存 regex が無いため未検証（uv run --with regex を使用可能）")
    module = ModuleType("_standard_qwen3_ast_toy")
    before_modules = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, module.__name__, module)
        for name in (
            "parser/engine/events.py",
            "parser/engine/incremental_lexer.py",
            "parser/engine/parser_engine_config.py",
            "parser/engine/token_id_scanner.py",
            "parser/engine/streaming_parser_engine.py",
        ):
            _exec_nodes(module, ast.parse(texts[name]), str(SOURCE_ROOT / name))
        qwen = ast.parse(texts["parser/qwen3.py"])
        qwen.body = [node for node in qwen.body if not isinstance(node, (ast.ClassDef, ast.If))]
        _exec_nodes(module, qwen, str(SOURCE_ROOT / "parser/qwen3.py"))
        base = _method_class(
            ast.parse(texts["parser/engine/parser_engine.py"]),
            "ParserEngine",
            {
                "_reset",
                "_preprocess_feed",
                "_feed",
                "extract_reasoning",
                "_strip_content_whitespace",
                "skip_tool_parsing",
            },
            [],
        )
        _exec_nodes(module, base, str(SOURCE_ROOT / "parser/engine/parser_engine.py"))
        _exec_nodes(
            module,
            _method_class(
                ast.parse(texts["parser/qwen3.py"]), "Qwen3Parser", {"extract_reasoning"}, [ast.Name(id="ParserEngine", ctx=ast.Load())]
            ),
            str(SOURCE_ROOT / "parser/qwen3.py"),
        )
        from contextlib import contextmanager

        module.__dict__["contextmanager"] = contextmanager
        _exec_nodes(
            module,
            _method_class(
                ast.parse(texts["parser/engine/adapters.py"]),
                "ParserEngineReasoningAdapter",
                {"_skip_tool_parsing", "extract_reasoning"},
                [],
            ),
            str(SOURCE_ROOT / "parser/engine/adapters.py"),
        )
        module.__dict__["source_texts"] = texts
        yield module
        assert not any(name == "vllm" or name.startswith("vllm.") for name in set(sys.modules) - before_modules)


def _reasoning_adapter(standard: Any, thinking: bool) -> Any:
    """コンストラクタの I/O を避け、抽出メソッドが読む toy 状態だけを設定する。"""
    parser = standard.Qwen3Parser()
    config = standard.qwen3_config(thinking=thinking)
    parser.thinking_enabled = thinking
    parser._engine = standard.StreamingParserEngine(config, tokenizer=None)
    parser._has_reasoning = thinking
    parser._tool_slots = []
    parser._strip_trailing_reasoning_ws = config.strip_trailing_reasoning_whitespace
    parser._strip_content_ws_with_tools = config.strip_content_whitespace_with_tools
    parser._drop_ws_only_content_before_tools = config.drop_whitespace_only_content_before_tools
    adapter = standard.ParserEngineReasoningAdapter()
    adapter._parser_engine = parser
    return adapter


def _values(events: list[Any], event_type: Any, index: int | None = None) -> str:
    """標準イベントの文字列を検証用に連結する。"""
    return "".join(event.value for event in events if event.type == event_type and (index is None or event.tool_index == index))


@pytest.mark.parametrize(
    ("text", "reasoning", "content"),
    [
        ("\n考察</think>\n\n回答", "\n考察", "\n\n回答"),
        (" \n<think>\n考察\n</think>\n回答", " \n\n考察\n", "\n回答"),
        ("\n\n", "\n\n", None),
        ("\n回答だけ", "\n回答だけ", None),
    ],
)
def test_reasoning_leading_whitespace(standard: Any, text: str, reasoning: str | None, content: str | None) -> None:
    """生成先頭の空白は reasoning を壊さないが、終了印無しの回答は reasoning に入る。"""
    adapter = _reasoning_adapter(standard, thinking=True)
    assert adapter.extract_reasoning(text, None) == (reasoning, content)
    assert adapter._parser_engine.skip_tool_parsing is False


@pytest.mark.parametrize("thinking", [True, False])
def test_reasoning_adapter_preserves_tool_markup(standard: Any, thinking: bool) -> None:
    """reasoning adapter が tool ブロックを後段へ渡す実メソッドを確認する。"""
    adapter = _reasoning_adapter(standard, thinking)
    assert adapter.extract_reasoning("\n" + TOOL_CALL, None) == (("\n", TOOL_CALL) if thinking else (None, "\n" + TOOL_CALL))
    assert adapter._parser_engine.skip_tool_parsing is False


@pytest.mark.parametrize("thinking", [True, False])
@pytest.mark.parametrize("chunk_size", [1, 2, 7, 1000])
def test_xml_tool_whitespace_and_text_streaming(standard: Any, thinking: bool, chunk_size: int) -> None:
    """標準 lexer/engine を text-only 分割入力し、空白・改行付き XML が解析されることを確認する。"""
    engine = standard.StreamingParserEngine(standard.qwen3_config(thinking=thinking), tokenizer=None)
    text = " \n\t" + TOOL_CALL
    events = []
    for offset in range(0, len(text), chunk_size):
        events.extend(engine.feed(text[offset : offset + chunk_size], []))
    events.extend(engine.finish())
    event_type = standard.EventType
    assert sum(event.type == event_type.TOOL_CALL_START for event in events) == 1
    assert _values(events, event_type.TOOL_NAME, 0) == "lookup"
    raw_args = _values(events, event_type.ARG_VALUE_CHUNK, 0)
    assert json.loads(standard._qwen3_arg_converter(raw_args, partial=False)) == {"query": "東京\n大阪", "count": "2"}
    assert _values(events, event_type.REASONING_CHUNK if thinking else event_type.TEXT_CHUNK) == " \n\t"
    assert any(event.type == event_type.TOOL_CALL_END for event in events)


def test_multiple_tools(standard: Any) -> None:
    """複数の標準 tool ブロックが別 index へ分離されることを確認する。"""
    engine = standard.StreamingParserEngine(standard.qwen3_config(thinking=False), tokenizer=None)
    events = engine.parse_complete("\n" + TOOL_CALL + "\n" + TOOL_CALL.replace("lookup", "other"))
    assert _values(events, standard.EventType.TOOL_NAME, 0) == "lookup"
    assert _values(events, standard.EventType.TOOL_NAME, 1) == "other"


@pytest.mark.parametrize(("value", "expected"), [("\n値\n", "値"), ("\n\n値\n\n", "\n値\n"), (" 値 ", " 値 ")])
def test_argument_wrapping_newlines(standard: Any, value: str, expected: str) -> None:
    """template の外側改行だけを一つずつ除き、値の内部空白は保存する。"""
    raw = f"<parameter=query>{value}</parameter>"
    assert json.loads(standard._qwen3_arg_converter(raw, partial=False)) == {"query": expected}


def test_partial_parameter_is_not_complete_validation(standard: Any) -> None:
    """未完 parameter は partial モードだけで値になり、厳密 XML 検証ではないことを明示する。"""
    raw = "<parameter=query>\n途中"
    assert json.loads(standard._qwen3_arg_converter(raw, partial=False)) == {}
    assert json.loads(standard._qwen3_arg_converter(raw, partial=True)) == {"query": "途中"}
    assert json.loads(standard._qwen3_arg_converter("<parameter=a>1<parameter=b>2</parameter>", partial=False)) == {"a": "1", "b": "2"}


@pytest.mark.parametrize(
    ("content", "tools_called", "expected"), [(" \n\t", True, None), (" \n回答\n ", True, "回答"), (" \n回答\n ", False, " \n回答\n ")]
)
def test_content_whitespace_policy(standard: Any, content: str, tools_called: bool, expected: str | None) -> None:
    """tool 併存時だけ content を strip する標準メソッドを確認する。"""
    parser = _reasoning_adapter(standard, thinking=False)._parser_engine
    assert parser._strip_content_whitespace(content, tools_called) == expected


def test_registered_standard_parser_names(standard: Any) -> None:
    """公開名が同じ Qwen3 engine へ接続されることを静的に確認する。"""
    texts = standard.source_texts
    tree = ast.parse(texts["tool_parsers/__init__.py"])
    registry = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_TOOL_PARSERS_TO_REGISTER" for target in node.targets)
    )
    assert ast.literal_eval(registry.value)["qwen3_coder"] == ("qwen3_engine_tool_parser", "Qwen3EngineToolParser")
    assert '"qwen3": (\n        "qwen3_engine_reasoning_parser",\n        "Qwen3ParserReasoningAdapter"' in texts["reasoning/__init__.py"]
    assert ") = make_adapters(Qwen3Parser)" in texts["parser/engine/registered_adapters.py"]
    assert 'structural_tag_model = "qwen_3_coder"' in texts["tool_parsers/qwen3_engine_tool_parser.py"]


@pytest.mark.parametrize("thinking", [None, True, False])
def test_actual_template_and_standard_tool_format(standard: Any, thinking: bool | None) -> None:
    """実 template を描画し、generation tracking だけを無効化した標準 Jinja 出力を確認する。"""
    jinja2 = pytest.importorskip("jinja2", reason="実 template 描画に必要な Jinja2 が無いため未検証")
    template_text = _verified_text(TEMPLATE_PATH, TEMPLATE_SHA256)
    # generation タグは学習 mask 用で文字を出力しない。mask 機能の検証はこの toy の対象外。
    template_text = template_text.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    environment = jinja2.Environment()
    kwargs: dict[str, Any] = {} if thinking is None else {"enable_thinking": thinking}
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
    output = environment.from_string(template_text).render(
        messages=[
            {"role": "user", "content": "質問"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "",
                "tool_calls": [{"function": {"name": "lookup", "arguments": {"query": "東京\n大阪", "count": 2}}}],
            },
        ],
        tools=[tool],
        add_generation_prompt=True,
        **kwargs,
    )
    assert TOOL_CALL in output
    assert output.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n" if thinking is False else "<|im_start|>assistant\n<think>\n")
    assert ("Reasoning effort is set to xhigh." in output) is (thinking is not False)
