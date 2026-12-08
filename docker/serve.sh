#!/bin/bash
# Launcher inside the container: every knob is an environment variable (.env), defaults are the measured ones.
set -e
MODEL=${MODEL:-/models/${CHECKPOINT:-q4-gptq-asym-c4-rot128}}
SEQS=${SEQS:-16}                   # requests decoded together (they share the KV pool; one may use nearly all of it)
SPEC=${SPEC:-dflash}               # mtp1 | mtp2 | mtp3 | dflash | none
# 4-bit KV cache (patch 0013, tested with dflash) or fp8; longest request (prompt + output) that fits the pool
[ "$SPEC" = dflash ] && KV=${KV:-rtx_kv4} || KV=${KV:-fp8}
[ "$KV" = rtx_kv4 ] && LEN=${LEN:-491520} || LEN=${LEN:-262144}
# bytes of KV cache: ~505k tokens with rtx_kv4, ~265k with fp8 (one 256k request: 3.2 GiB with mtp2, 3.08 GiB with dflash, whose drafter takes the rest)
[ "$SPEC" = dflash ] && KVMEM=${KVMEM:-3350000000} || KVMEM=${KVMEM:-3500000000}
DRAFTER=${DRAFTER:-/models/dflash2-int8}             # SPEC=dflash: quant/drafter_int8.py output
DRAFT_SCHEDULE=${DRAFT_SCHEDULE:-[[1,3,4],[4,$SEQS,2]]}   # SPEC=dflash: [from, to running requests, draft tokens]
NBT=${NBT:-2048}                   # max tokens per scheduler step (prefill chunk); lower = smoother decode under prefill
WATERMARK=${WATERMARK:-0.1}        # share of the KV pool kept free when admitting next to running requests: fewer preemptions
VISION=${VISION:-host}             # host: vision tower in pinned host RAM (costs no KV) | gpu (~0.9 GiB less KV) | 0 text-only
IMAGE_PIXELS=${IMAGE_PIXELS:-1622400}   # images are resized to at most this many pixels (~1,600 tokens)
IMAGES=${IMAGES:-50}               # images per request (agents resend all earlier screenshots)
ALIASES=${ALIASES:-qwen4-35b-a3b}

ARGS=(--served-model-name $ALIASES --trust-remote-code --host 0.0.0.0 --port 8000
      --max-model-len "$LEN" --max-num-seqs "$SEQS" --max-num-batched-tokens "$NBT"
      --kv-cache-dtype "$KV" --kv-cache-memory "$KVMEM" --mamba-ssm-cache-dtype bfloat16 --watermark "$WATERMARK"
      --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
      --max-logprobs 64 --disable-access-log-for-endpoints /health,/metrics,/v1/models)
case "$VISION" in
  0) ARGS+=(--language-model-only) ;;
  host|gpu)
    ARGS+=(--limit-mm-per-prompt "{\"image\":$IMAGES,\"video\":0}"
           --mm-processor-kwargs "{\"size\":{\"longest_edge\":$IMAGE_PIXELS,\"shortest_edge\":65536}}")
    [ "$VISION" = host ] && ARGS+=(--cpu-offload-gb 2 --cpu-offload-params visual) ;;
  *) echo "unknown VISION=$VISION" >&2; exit 2 ;;
esac
case "$SPEC" in
  none) ;;
  mtp*) ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC#mtp},\"index_share_for_mtp_iteration\":true}") ;;
  dflash) ARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFTER\",\"num_speculative_tokens\":4,\"num_speculative_tokens_per_batch_size\":$DRAFT_SCHEDULE,\"kv_cache_dtype\":\"bfloat16\",\"attention_backend\":\"TRITON_ATTN\"}") ;;
  *) echo "unknown SPEC=$SPEC" >&2; exit 2 ;;
esac
DEFAULT_EFFORT=${DEFAULT_EFFORT-low}   # reasoning_effort when a request sets none; empty = model default
[ -n "$DEFAULT_EFFORT" ] && ARGS+=("--default-chat-template-kwargs={\"reasoning_effort\":\"$DEFAULT_EFFORT\"}")
[ "$VISION" != 0 ] && python3 /opt/qwen4-rtx3090/warmup.py ${ALIASES%% *} &   # compile the image path before users
echo "vllm serve $MODEL ${ARGS[*]} $EXTRA_ARGS"
exec vllm serve "$MODEL" "${ARGS[@]}" $EXTRA_ARGS
