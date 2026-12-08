# Qwen4-35B-A3B on one RTX 3090: the official vLLM qwen4 image + our sm86 patches.
ARG BASE=vllm/vllm-openai:qwen4
FROM ${BASE}
COPY patches/ /opt/qwen4-rtx3090/patches/
RUN set -e; SP=$(python3 -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))"); \
    cd "$SP"; for p in /opt/qwen4-rtx3090/patches/*.patch; do \
      echo "applying $p"; patch -p1 --forward --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    python3 -m compileall -q vllm/models/qwen4_exp
# frequent-token list for the MTP draft head (patch 0004); missing file = full-vocab drafts
COPY docker/draft_vocab.pt docker/draft_vocab_multi.pt /opt/qwen4-rtx3090/
COPY docker/serve.sh docker/warmup.py /opt/qwen4-rtx3090/
