# Vtrino-vLLM project instructions

## Scope

このリポジトリは Vtrino-V1-Flash 用の vLLM プラグイン（`vtrino-vllm`）のコード・設定・小規模の決定的 fixture だけを扱う。モデル重み、raw trace、raw dataset、secrets、ローカルの run 出力は保存・commit しない。研究・学習側のコードと記録は `HadronML/Vtrino-V1-Flash`（GitHub）にある。

## Runtime and quality

- Python 実行は `/etc/profiles/per-user/brulee/bin/uv run python` を使う。依存管理は uv。CPU のテストに vLLM・CUDA を必須にしない（GPU 依存は `gpu` extra）。
- vLLM 0.31.0 に版を固定する。正式な拡張点（general plugin・register_backend・register_quantization_config・worker_extension_cls・endpoint plugin）を優先し、無い箇所だけ対象ファイルの SHA 一致を条件に差し込む。不一致は起動時に BLOCK。
- vLLM の標準機能で足りるものは自前で作らない（例: OpenAI 互換サーバ、streaming、tool/reasoning parser、既定 sampling）。
- 型注釈を付け、docstring は日本語。設定は schema と fail-closed で検査し、黙った fallback（長さ・配置・KV mode の暗黙変更）をしない。
- 新機能はテストを先に追加し、toy/synthetic fixture で検証する。CPU の PASS を GPU の PASS に昇格しない。
- GPU を使う前に、理論メモリ（重み・KV・作業領域・graph）と時間の見積もりを出す。

## Reuse first (user decision)

- 既存の実装・環境・成果物は、使い回せるものは全部使い回す。同じ機能を新しく作り直さない（ユーザー: 「作り直すのは無駄でしかない」）。
- 新しい作業の前に、repo内の既存部品（例: G-A1の `real_layer_ga1`・`packed_step_ga1`、教師の取得・pack・公開経路、`gb2_*` の学習部品、ops・台帳・watchdog）と、実績のある環境（固定lock v2のruntime、FLA sdist）を探し、足りない部分だけを足す。サブエージェントへの依頼にもこの方針を明記する。
- 既存部品で足りない・使えないと判断した場合は、その理由（file:line）を報告に残してから作る。

## GPU rental operation (user decision)

- GPUレンタル当日のhost作業（runtime構築、重み取得、preflight、各stage実行、回収）は、手動の段階実行で行う。購入から削除までを1コマンドで自動化するwrapper（例: `ga2_teacher_rental_day.py run`、`day-go.sh`→`run` の連結）を新規に作らない・拡張しない・当日の実行経路に使わない。
- 理由: 1コマンド化は失敗原因を汎用BLOCKへ畳んで自動削除し、「借りる→原因不明で削除→手元修正→再購入」を繰り返した（2026-11-01、6回連続でhost準備段の失敗）。ユーザーは不具合をレンタル中に現場で直して続行することを望む。以前にも手動へ戻した後に1コマンド化へ逆戻りしたため、ここに固定する。
- 自動のまま残すのは安全装置だけ: 購入直後の独立deadline watchdog（購入UTC+上限時間で削除）、Macのcaffeinate、費用上限の事前計算。各段は個別コマンドで実行し、失敗時はログ・例外本文を読んでその場で修正・再実行する。成果物の回収とSHA照合、削除、provider readback、台帳への実費追記は親が手順として行う。
- 既存のstage単位CLI（`ga2_teacher_cpu`、stage worker、compare等）と検証・SHA照合は引き続き使う。自動化の提案は、ユーザーが明示的に求めた場合だけ行う。

## Paid rental discipline (user decisions, 2026-11-08)

- **成功済みの段・stepをやり直さない**: 有料hostで途中失敗したら、最後に成功した単位を確かめ、失敗した単位から再開する。ツールが途中再開・部分実行できないなら、再起動の前にその機能を足すか、前回の計測を再利用する。成功済み部分の全再実行は無駄（回復前評価の86問の再実行、64K D3 probe の step 1〜8 の2回再実行で繰り返した）。
- **購入前に上限・容量の変更を検証する**: 長さ・容量・上限を変えた run は、購入前に (1) 学習・評価経路の全ての長さ検査・番地検査が設定上限を受け取ることを静的に検査し（例 `tests/test_gb2_64k.py` のAST検査）、(2) 最長requestの実設定で容量（Selection cache 128MiB等）を計算する。CPU toy（≤256行）はこれらに届かず、サブエージェントの「端から端まで伝播済み」報告は証拠にならない（64K化で2か所の漏れをGPU上で見つけ、約$10を失った）。
- **削除前に全checkpoint世代を退避する**: 保存した全世代（step別の更新重みとoptimizer込みdurable）をHF Privateへ送ってSHAをreadbackし、`check-coverage` で確認するまでinstanceを削除しない。退避対象は決定記録（Publicは最終のみ、Privateに全世代保管）に従い、聞き直さない。ユーザーへの未回答の問いを既定値で埋めて不可逆操作に進まない。迷いがあれば削除せず `vastai stop`（diskが残る）。2026-11-08 に step 25/50/75/100 を未退避のまま削除して失った。
- **削除の順序**: `vastai destroy instance <id> -y` → provider一覧0件を確認 → watchdog・caffeinateを停止。watchdogを先に止めない。

## Git and publication

- コメントとcommitは日本語。形式は `<type>: <概要>`。
- stagingはallowlistで行い、`git add .`を使わない。
- GitHub repository は現在 Private。外部公開操作は明示許可と secret/large-file scan 後に行う。配布重みは Hugging Face `HadronML/Vtrino-V1-Flash`（重み以外を先に置いて Public 化、その後に重みを置く予定。実施時に確認する）。
- `.env`、auth/token、API key、password、credential fileの内容は決して読まない。
- Qwenの下流重量ライセンスとVtrinoコードApache-2.0を混同しない。

## Technical note maintenance

- `technical_note.md` はrepository全体の現状、検証済み証拠、未検証境界、次のgateをまとめる正本として扱う。
- 総覧は現状だけに保つ。作業記録・古くなった状態は総覧へ積み増さず、分野別noteへ書くか、`technical_note/archive/` へ原文のまま移す（2026-11-02 に 556KB の総覧を整理した）。
- `technical_note/` 以下は、設定・P2T・配置（routed/N-gram）・KV kernel・API・配布物・検証の分野別 note として保つ。
- technical noteは、少なくとも各検証済みmilestone、schema/config/adapter/CLIの変更、実験runの開始・完了・失敗時に更新する。commit/push前に、コード・tests・docsの現状と一致しているかreadbackする。
- 各記述は `implemented`、`toy-verified`、`metadata-verified`、`real-model-pending` の境界を明示し、未実行のGPU/cloud/paid API/full-weight runや未検証数値を完了扱いしない。
- technical noteへsecret、`.env`内容、raw trace/dataset、model weight、credential、個人設定を記載しない。更新後は`git diff --check`と関連quality gateを実行し、実行結果・commit SHA・remote状態を捏造しない。
