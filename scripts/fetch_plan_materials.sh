#!/bin/bash
# E-H15-4 段 2d: 組立ての材料を role ごとに取得する（既存 `fetch_weights.sh` と同じ形。1 コマンド化しない）。
#
# 使い方（host、ssh から切り離して nohup setsid で流す）:
#   fetch_plan_materials.sh <role>      role = recovery | routed | source-ngram | router | calibration | assets | drafter | d1
#
# 方針（親の判断 5・6）:
# - 取得は元 plan（collect-small.tgz の s4a/dist-plan.json）の files（pin）だけ。全 shard は取らない。
# - source は N-gram の shard（parts 個）と index だけを取る（shard 名は index の weight_map から決める。下の段 source-ngram）。
# - 既存 `gb2_fetch_verified.py` を呼ぶ（curl・固定 revision の URL・pin・`.part` の途中再開・取得後の全 file 照合）。
# - 成功済み（rc=0 かつ VERIFIED）は SKIP。HF_TOKEN は既存の R/.hf.env から読む（値は表示しない）。
# - 出力: R/fetch/<role>.{json,err,rc,start,end}。
set -u
ROLE=${1:-}
R=${A22E_R:-/workspace/dev2}
PLAN_TGZ=${PLAN_TGZ:-$R/collect/collect-small.tgz}
[ -n "$ROLE" ] || { echo 'usage: fetch_plan_materials.sh <role>'; exit 2; }
. "$R/env.sh" || exit 2
. "$R/.hf.env" || exit 2
umask 077
mkdir -p -m 700 "$R/fetch" "$R/payload/pins"

# 元 plan の role → (repo, revision, 取得先, pin の名前)。pin は元 plan の files（sha256・size）から作る。
case "$ROLE" in
  recovery)     REPO=HadronML/Vtrino-V1-Flash-Recovery;                              REV=9de7705bb3046b366944de2d3e327652302a9a5e; SUB=;   DEST=$R/recovery ;;
  routed)       REPO=brulee-1/Qwen3.8-Flash-Next-self-mse-nvfp4-cache-v1;            REV=8eb273f44ed1e35d025e5a3e60649acb23cd7026; SUB=;   DEST=$R/routed ;;
  router)       REPO=HadronML/Vtrino-V1-Flash-Recovery;                              REV=9de7705bb3046b366944de2d3e327652302a9a5e; SUB=prompt_router; DEST=$R/router ;;  # 2026-11-28 親: repo では prompt_router/ の下（HF metadata で 2 file の SHA を照合）
  calibration)  echo 'BLOCK calibration is not on HF (k-calibration.json is absent from Recovery@9de7705b); copy the Mac file d-k-calibration.json (sha d93703cf…) to R/calibration/k-calibration.json and verify its SHA'; exit 2 ;;
  assets)       REPO=HadronML/Vtrino-V1-Flash-NonRouted-20261113;                    REV=d92e88aac57a65c0426b6da28ab1c56bd298930c; SUB=;   DEST=$R/assets ;;  # 2026-11-28 親: 元 plan の assets 8 file は第 4 段の host で作ったもので Recovery repo には無い（4 file が不一致・不在）。公開した部分配布 d92e88aa に同じ SHA の 8 file がある（HF metadata と内容の SHA で照合）。pin は元 plan の files のまま。2026-12-04 に repo 名を Vtrino-V1-Flash から -NonRouted-20261113 へ変更（revision は同じ。Vtrino-V1-Flash は完成した配布の置き場にする）
  source-ngram) REPO=Qwen/Qwen3.8-Flash-Next-FP8;                                    REV=970c569adaca6b35532111fd6b27351b2baefe50; SUB=;   DEST=$R/source ;;
  drafter)      REPO=HadronML/Vtrino-V1-Flash-Recovery-Checkpoints;                  REV=711b499284f9ba64b940945db99aed18021a5bc3; SUB=weights/dflash2-drafter-a22a1744-nvfp4qdq-vllm; DEST=$R/drafter ;;
  d1)           REPO=HadronML/PromptRouter-D1;                                       REV=da254c3236bad0f07ce866db59ce283c92c3f9ce; SUB=;   DEST=$R/d1 ;;
  *) echo "BLOCK unknown role: $ROLE"; exit 2 ;;
esac

if [ -f "$R/fetch/$ROLE.rc" ] && grep -qx 'rc=0' "$R/fetch/$ROLE.rc" && grep -q '"status": "VERIFIED"' "$R/fetch/$ROLE.json" 2>/dev/null; then
  echo "SKIP $ROLE already VERIFIED ($R/fetch/$ROLE.json)"; exit 0
fi
[ -n "${HF_TOKEN:-}" ] || { echo 'BLOCK HF_TOKEN missing (R/.hf.env)'; exit 2; }
if [ ! -f "$R/.curl-hf.conf" ]; then
  printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" > "$R/.curl-hf.conf"
fi
BASE=https://huggingface.co/$REPO/resolve/$REV${SUB:+/$SUB}
PINS=$R/payload/pins/$ROLE.json
# 段 source-ngram は 2 段: (a) index（model.safetensors.index.json、17,410,140 B・pin 0419e2c2…）だけを取る、
# (b) index の weight_map から N-gram の shard（ngram_embedding.shard_*）と、その他の必要名だけの pin を作ってから取る。
# 全 shard は取らない（判断 5）。(b) の pin 作成は `scripts/make_source_ngram_pins.py`（index を読む）。
if [ "$ROLE" = source-ngram ] && [ ! -f "$PINS" ]; then
  echo "BLOCK source-ngram pins missing: run the index step first, then make_source_ngram_pins.py ($PINS)"; exit 2
fi
[ -f "$PINS" ] || { echo "BLOCK pins missing: $PINS (make from the plan with the role's files)"; exit 2; }
cd "$R/repo" || exit 2
date -u +%FT%TZ > "$R/fetch/$ROLE.start"
PYTHONPATH=src:. "$PY" scripts/vastai/gb/gb2_fetch_verified.py --root "$DEST" --public-base "$R" \
  --pins "$PINS" --pins-sha256 "${PIN_SHA256:?BLOCK PIN_SHA256 (external pin of the pins file) required}" \
  --url-base "$BASE" --curl-config "$R/.curl-hf.conf" --workers 40 > "$R/fetch/$ROLE.json" 2> "$R/fetch/$ROLE.err"
rc=$?
date -u +%FT%TZ > "$R/fetch/$ROLE.end"
echo "rc=$rc" | tee "$R/fetch/$ROLE.rc"
exit $rc
