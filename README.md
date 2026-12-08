# Qwen4-35B-A3B on one RTX 3090

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active, 20B hashed n-gram table, MTP head)
served from **one 24 GB RTX 3090** with **491k context** (4-bit KV cache), **images**, **16 concurrent requests**, prefix caching and
speculative decoding (DFlash2 or MTP): the official `vllm/vllm-openai:qwen4` image plus thirteen small sm86 patches, and a single-card
checkpoint quantized here (GPTQ-calibrated asymmetric INT4 experts on Hadamard-rotated inputs, INT8 dense, NVFP4
n-gram table in host RAM).

- OpenAI-compatible API: chat, completions, tool calls (`qwen4` parser), reasoning parser, strict JSON schema,
  streaming with usage. Model `qwen4-35b-a3b`. Default `reasoning_effort: low` (per request overridable).
- One request up to 491,520 tokens; 16 requests decode together and share a 505k-token pool with a 4-bit KV cache (patch 13).
  `KV=fp8` goes back to 8 bits: 265k tokens, requests up to 262,144.
- Images (up to 50 per request, resized to at most ~1.6 MP / ~1,600 tokens): the vision tower lives in host RAM, so
  it costs no KV; a new 1560x1040 image adds ~0.6 s, a repeated one is a prefix-cache hit.
- Prefix caching for multi-turn, shared system prompts, partial prefixes and returns after eviction.
- Speculative decoding (lossless): a DFlash2 drafter (INT8, draft length by load), or the built-in MTP head.

All numbers below were measured on one machine: RTX 3090 at its 370 W default, i7-4770S (4 cores, 2013), 32 GB DDR3,
PCIe 3.0, SATA SSD.

## Speed

| | `SPEC=dflash` (default) | `SPEC=mtp2` |
|---|---|---|
| one request, unseen prompts (`bench/fresh_decode.py`, mean of 5): prose / code / JSON / agentic | 225-235 / **370-378** / **373-383** / **299-312** tok/s | **238** / 297-298 / 302-307 / 281-286 tok/s |
| one request, returning a file with one small change (`bench/edit_decode.py`, mean of 6) | **511-513** tok/s | - |
| everyone sends at once, ~2k prompts, 512 tokens (`bench/burst.py`, incl. prefill): 1 / 2 / 4 / 8 users | **222-271** / **355-358** / **463-475** / 515-546 tok/s | 233 / 346 / 429\* / 545\* tok/s |
| the same with 12 / 16 users | 486-533 / 513-536 tok/s | **599** / 525\* tok/s |
| everyone keeps sending (`bench/sustained.py`): 8 / 12 / 16 users | 565 / 531-586 / 533 tok/s | **586** / **613** / **583** tok/s |
| 8k prompt: prefill / decode | 6,032 / **245** tok/s | 5,567 / 243 tok/s |
| 131k prompt: prefill / decode | 5,802 / 220 tok/s | 5,405-5,552 / **209-227** tok/s |
| 237k prompt: prefill / decode | 5,503 / 237 tok/s | - |
| decode total, 6 x 8k / 8 x 2k / 16 x 2k | 735 / 886 / not all 16 at once | **818 / 946 / 1,211** tok/s |
| prefix-cache hit, time to first token (follow-up turn, shared system prompt, partial prefix, after eviction) | 0.09-0.18 s (cold 1.4 s) | 0.17-0.19 s |
| new image, time to answer (512x512 / 1024x768 / 1560x1040) | 0.22 / 0.35 / 0.63 s | 0.39 / 0.39 / 0.62 s |
| needle in a 243k-token prompt | 3/3 depths, 40-45 s to first token | 3/3 depths, ~47 s |
| needle in a 481k-token prompt (4-bit KV) | 6/6 depths, 90-95 s to first token | - |
| soak: 16 x 8k chats + a 200k prompt + a prompt_logprobs request + images, all at once | 18/18 ok | 18/18 ok |

\* and, for `mtp2`, all rows from "8k prompt" down: before the last kernel changes (GEMV/HC settings, patches 11 and 12), so on the low side; so is
"decode total" for `dflash`. `mtp2` was measured with the fp8 KV cache. The 4-bit cache does not change the speed: `dflash` ranges include both.

`dflash` drafts 4 tokens with up to 3 running requests and 2 above that. Each request holds more recurrent-state copies, so
about a dozen users at once is where `mtp2` wins. Text quality is the same: 96 chat answers judged by BF16 give NLL 0.212
(dflash) against 0.216 and 0.223 (two mtp2 runs). Switch with `SPEC`, `KVMEM`, `KV` and `LEN` in `.env` (`mtp2`: `KVMEM=3500000000 KV=fp8 LEN=262144`).

### Compared on the same machine

| engine / checkpoint | single decode | 6 x 8k | 8 x 2k | 243k prefill | KL vs BF16 | top-1 |
|---|---|---|---|---|---|---|
| **this recipe** (vLLM + patches, GPTQ asym INT4, Hadamard), `mtp2` | **238-307** | **820** | **970** | **5.1-5.9k** | 0.060 | 92.9% (served: 92.5%) |
| stock `vllm/vllm-openai:qwen4`, RTN INT4, no MTP | 121 | - | - | - | 0.093 | 91.1% |
| ExLlamaV3 1.7.0 + TabbyAPI, turboderp EXL3 4.17 bpw, MTP | 79-119 | 155 | 152 | 3.8k | **0.051** | 92.8% |
| NInfer (C++/CUDA), unsloth UD-IQ4_XS, MTP2, 4 slots | 196-276 | 271 (4 x 8k) | - | - | 0.053 (experts only) | 93.3% |
| llamAmpere v0.8.1 (llama.cpp fork), ATX 4.6 bpw GGUF, DFlash2 (1 slot) / MTP (4 slots) | 151-206 | 264 (4 x 8k) | 278 (4 x 2k) | 1.7k | - | (gen. 95.8%) |
| Morrowmake TensorFold, FITQ 3.20 bpw + DFlash2 (text only) | 50-157 (unseen prompts); up to 405 repeated | 323 (4 x 8k) | 398 (4 x 2k) | 3.4-6.7k | - | (gen. 91.3%) |

KL / top-1: the same 40k-token eval set (prose, code, math, chat, JSON; every position), against an exact BF16
reference (see Quality); "gen." = generated-text agreement (see Quality), a different, noisier measure.
Single-request speed on prompts the server had never seen, after three warm-up rounds (`bench/fresh_decode.py`, mean of 5
per kind, prose / code / JSON / agentic): **this recipe 225-235 / 370-378 / 375-383 / 299-312 tok/s** (dflash), Morrowmake 50 / 94 / 157 / 81.
Read the Morrowmake numbers as "on this host": they rise when the same prompts are sent again (57 / 181 / 246 / 118; in an
earlier session up to 405 on code, more than this recipe), and its author reports far higher speeds. The likely but
unproven reason is its 20 GB n-gram table, which stayed file-backed here (SATA SSD) instead of resident in RAM. It reads
131k prompts faster (7.2k vs 5.5k tok/s), is slower with several requests, and has no image support.

**bonellisystems' recipe is the closest for a single request with a short prompt.** Best mode against best mode, this recipe is
ahead on code and JSON (370-383 against 336-339 tok/s), about level on agentic text (299-312 against 297), and 2-6% behind on
prose with the default `dflash` (225-235 against 240 with its MTP mode); `SPEC=mtp2` is level there (238). Strata v0.2.27 + PRs 7927, 7929, 7936, 7916,
UD-IQ4_XS, raised to 256k as its README suggests for headless Linux, images on, same prompts and client:

| | this recipe (`mtp2`, other rows before the last kernel changes) | bonellisystems, DFlash2 | bonellisystems, MTP |
|---|---|---|---|
| unseen prompts: prose / code / JSON / agentic (tok/s) | 238 / 298 / 304 / 283; `dflash`: 225-235 / **370-378** / **375-383** / **299-312** | 233 / 336 / 339 / 297 | **240** / 286 / 321 / 280 |
| 8k / 131k prompt, prefill (tok/s) | **5.6k / 5.6k** | 3.5k / 3.5k | - |
| decode after an 8k / 131k prompt (tok/s) | 238-246 / 209-227 | 248 / 209 | - |
| 243k-token needle, time to first token | **~47 s** | 66-71 s | - |
| new 1560x1040 image | **0.6 s** | 5.3 s (CPU) | - |
| follow-up turn / new chat, same 8k system prompt | 0.18 / **0.19 s** | **0.09** / 2.4 s | - |
| 4 requests x 2k / 8k, decode total (tok/s) | **671 / 645** (16 slots, 256k; 16 x 2k: ~1,200) | - | 350 / 347 (4 slots, 64k) |
| generated text judged by BF16 (32 chat answers, 8,191 tokens): top-1 agreement / NLL | 93.9% / 0.182 | 94.5% / 0.183 | - |

[Mia-AiLab EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB) does not load in released ExLlamaV3 1.7.0; with the
loader from its author's [one-click kit](https://github.com/MiaAI-Lab/Qwen4-35B-NVIDIA-GPUs-one-click-install)
it does. It has the **best quality measured here (KL 0.047, top-1 93.5%)** and writes 88 / 109 / 119 /
101 tok/s on the unseen prompts above (TabbyAPI, MTP, 4-bit KV, n-gram table read from a SATA SSD).

## Quick start

```bash
git clone https://github.com/ChriZzn/Qwen4-35B-A3B-RTX3090.git qwen4-rtx3090 && cd qwen4-rtx3090
cp .env.example .env              # MODELS_DIR, CHECKPOINT, BIND, PORT, SEQS, LEN, ...
# the finished checkpoint and drafter, 33.5 GB (or make them yourself, see Model preparation)
hf download chrizzn/Qwen4-35B-A3B-RTX3090-GPTQ-INT4 --local-dir models/q4-gptq-asym-c4-rot128
mv models/q4-gptq-asym-c4-rot128/dflash2-int8 models/
docker compose build              # official image + patches/ (about a minute)
docker compose up -d              # first start 6-8 min (weights from disk, CUDA graphs)
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}]}'
python3 bench/api_checks.py       # tools, strict JSON, reasoning, streaming, multi-turn
```

Needs: an NVIDIA driver recent enough for the `vllm/vllm-openai:qwen4` image (tested: 595.112 / CUDA 13.2 and 620.70 / CUDA 13.5, same speed), Docker with
the NVIDIA container runtime, 32 GB RAM (11.5 GB of it pinned for the n-gram table), ~34 GB disk for the checkpoint.

### Settings (`.env`)

| variable | default | |
|---|---|---|
| `SEQS` | 16 | requests decoded together; they share the KV pool |
| `KV` | rtx_kv4 | KV cache format: `rtx_kv4` = 4 bits (505k-token pool; tested with `SPEC=dflash` only), `fp8` = 8 bits (265k). Default for other `SPEC`: fp8 |
| `LEN` | 491520 | longest request (prompt + output); 262144 with `KV=fp8` |
| `KVMEM` | 3350000000 | KV cache bytes. Set 3500000000 for `mtp2` |
| `WATERMARK` | 0.1 | share of the KV pool kept free when a request is admitted next to running ones: fewer preemptions with 10+ users |
| `NBT` | 2048 | prefill chunk per step: smaller keeps other requests decoding while a long prompt is read |
| `SPEC` | dflash | `dflash`, `mtp1`, `mtp2`, `mtp3` or `none` (none: 143 tok/s single, 314k-token pool) |
| `DRAFTER` / `DRAFT_SCHEDULE` | /models/dflash2-int8 / [[1,3,4],[4,16,2]] | `dflash` only: drafter path; [from, to running requests, draft tokens] |
| `DEFAULT_EFFORT` | low | `reasoning_effort` when a request sets none (`xhigh`, `high`, `low`, `off`) |
| `VISION` | host | `host`: images, vision tower (0.83 GiB) in pinned host RAM, costs no KV; `gpu`: on the GPU (needs ~0.9 GiB lower `KVMEM` and a smaller `LEN`); `0`: text-only |
| `IMAGE_PIXELS` / `IMAGES` | 1622400 / 50 | largest image after resizing (pixels) / images per request |
| `BIND`, `PORT` | 127.0.0.1, 8000 | set `BIND=0.0.0.0` and `VLLM_API_KEY` to serve other machines |
| `ALIASES` | `qwen4-35b-a3b` | served model name; several separated by spaces |

GPU memory is tight by design (24.0 of 24.5 GB in use after the full benchmark suite). Do not raise `KVMEM` above 3.5e9
with MTP on (4.3e9 fails during CUDA graph capture) or 3.35e9 with `dflash` (7 draft tokens at 3.6e9 crashed under load).

## Model preparation

Only if you want to make the checkpoint yourself; the result is on Hugging Face:
[chrizzn/Qwen4-35B-A3B-RTX3090-GPTQ-INT4](https://huggingface.co/chrizzn/Qwen4-35B-A3B-RTX3090-GPTQ-INT4). It works only with the patched image from this repository.
Needs ~150 GB of disk.

From the BF16 release (`Qwen/Qwen4-35B-A3B`, 114 GB), on the serving machine, with the server stopped (the conversion
uses ~12 GB of GPU, ~8 GB of pinned host RAM for activations and 11.5 GB for the NVFP4 table). ~1.5 h on the machine above.

Environment: Python 3.12 with torch 2.9.1+cu128, transformers 5.26.0 (Qwen4 support), safetensors 0.8, numpy 2.5,
pyarrow 26 and the `hf` CLI. Inputs: `models/tokenizer/` = `tokenizer.json`, `tokenizer_config.json` and
`chat_template.jinja` copied from the release; `--corpus` = a directory of plain-text books (we used 36 books from the
PG19 test split, `deepmind/pg19`); `build_eval.py --fetch` downloads GSM8K (test) and UltraChat (test_sft) once.

| part | params | stored as | where |
|---|---|---|---|
| routed experts (40 layers + MTP) | 33.0B | INT4 asymmetric group 128 of W·H (H: 128x128 Hadamard blocks over the input), **GPTQ** (per-expert Hessians from 477k calibration tokens, ~10k routed tokens per expert) | GPU, Marlin MoE |
| attention, Gated DeltaNet, shared experts | 1.4B | INT8 per channel | GPU, split-K W8A16 kernel (patch 0003) |
| hyper-connections | 0.34B | INT8, converted at load | GPU, fused kernels (patch 0002) |
| lm_head / token embedding | 2 x 0.51B | INT8 per row | GPU / pinned host RAM |
| n-gram (PLE) table | 20.5B | **NVFP4** (E2M1 + FP8 block scales), 11.5 GB | pinned host RAM, read by the GPU over UVA |
| routers, norms, conv, indexer, small projections | ~0.1B | BF16 | GPU |

```bash
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
python quant/ngram_nvfp4.py  --model models/Qwen4-35B-A3B --out models/ngram-nvfp4
python quality/build_eval.py --tokenizer-dir models/tokenizer --corpus books/ --fetch --n 8 --len 1024 --out eval.jsonl
python quality/build_eval.py --tokenizer-dir models/tokenizer --corpus books/ --n 56 --len 2048 --seed 4242 \
       --book-offset 12 --exclude eval.jsonl --out calib.jsonl
python quant/gptq_convert.py --model models/Qwen4-35B-A3B --calib calib.jsonl --asym --rotate 128 --holdout 10 \
       --calib-ngram-nvfp4 models/ngram-nvfp4 --out models/q4-gptq-asym-c4-rot128   # ~1 h
python quant/merge_ngram.py  --ckpt models/q4-gptq-asym-c4-rot128 --ngram models/ngram-nvfp4
python quant/heads_int8.py   --ckpt models/q4-gptq-asym-c4-rot128 --lm-head --embed
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/dflash2              # drafter for SPEC=dflash
python quant/drafter_int8.py --src models/dflash2 --out models/dflash2-int8
```

## What the patches do (`patches/`, applied to `vllm/vllm-openai:qwen4` by `docker/Dockerfile`)

1. `0001` INT8 lm_head / embedding through compressed-tensors; the MTP head shares the target's (no 2 GB BF16 copies).
2. `0002` fused INT8 hyper-connection kernels for sm86: down + SiLU + inject, and up + gate + stream mix, one launch
   each (16 us instead of 37 us per site at batch 1).
3. `0003` INT8 weight-only linear kernel for the 8-bit layers (split-K GEMV for decode at ~780 GB/s, dequant GEMM for
   prefill) instead of Marlin, and a one-launch GEMV for the small BF16 linears (routers, `in_proj_ba`, indexer,
   shared-expert gate) where cuBLAS took 18 us each.
4. `0004` MTP draft logits over the 65,569 most frequent tokens (99.8% coverage); verification uses the full head,
   so outputs are unchanged.
5. `0005` the INT8 embedding table in pinned host RAM (`RTX_EMBED_HOST=1`): +0.5 GiB of KV.
6. `0006` DFlash2 drafter taps, adapted from tonyd2wild (Apache-2.0); inactive unless a DFlash drafter is configured.
7. `0007` prompt log-probs computed 128 positions at a time instead of 1024: the 1024-row logits ran the card out of
   memory and killed the engine on a single `prompt_logprobs` request.
8. `0008` Hadamard-rotated experts: the converter quantizes W·H (and folds H into the router and shared expert); the
   server rotates the MoE input and the experts' intermediate with one fused Triton kernel each (exact ±1 H,
   tensor cores). Held-out output error -7 to -26% (gate/up) and -14 to -44% (down) per layer; KL 0.065 -> 0.060.
   Cost: 2-7% of single-request decode (code 262 vs 281 tok/s, prose and 131k decode ~5%), multi-user within 3%.
   For maximum speed serve the unrotated checkpoint instead (`CHECKPOINT=q4-gptq-asym-c4`, KL 0.065).
   Inactive for checkpoints without `rtx_hadamard` in their config. A rotated checkpoint on an image without this
   patch would load and serve wrong answers silently: always build the image from this `patches/` directory.
9. `0009` vision tower in host RAM without the PCIe penalty: with plain UVA offloading every GEMM tile re-reads the
   weights over PCIe (7.3 s per new 1560x1040 image); each ViT block and merger now copies its weights to the GPU once
   per call (<= 61 MB at a time): 0.62 s. The container sends two warm-up images at start (first image 4-7 s otherwise).
10. `0010` DFlash2's two selector tables (254 MB) in pinned host RAM: with the INT8 drafter this leaves room for 256k.
    The drafter's own KV must be bf16 with Triton attention (`docker/serve.sh`): with FP8 KV each step is ~30% slower.
11. `0011` DFlash2 candidates scored over 73,924 frequent tokens (English, code, German) instead of 248k, reading those INT8
    head rows in place: 3-4% shorter steps, no extra memory. Verification keeps the full head.
12. `0012` QSA indexer in one kernel: upstream's fused prepare kernel is off below SM89 because of the FP8 main cache; the
    BF16 indexer part is launched on its own (48 -> 4 us per sparse-attention layer, 4-5% shorter steps). `RTX_QSA_FUSED=0`
    turns it off.

13. `0013` 4-bit KV cache (`KV=rtx_kv4`): vLLM has no 4-bit cache for this model's sparse attention below SM89. K and V are rotated (random
    signs and a 256-point Hadamard transform), stored as 16 levels placed for a Gaussian with the best of five BF16 scales per vector, and
    stay rotated in the cache; Q is rotated once per row and the output once per head. 260 instead of 512 bytes per KV head and token. The
    read kernel is faster than the fp8 one (27 instead of 37 us per layer for 5 rows, 3.4 instead of 4.7 ms for a 2,048-token chunk).

Each kernel can be switched off (`RTX_HC_INT8=0`, `RTX_W8A16=0`, `RTX_SMALL_LINEAR=0`, `RTX_MTP_VOCAB=`).
Effect on single-request decode (prose / code / JSON / agentic), measured on the earlier 64k / 8-slot configuration:
stock + INT8 heads 164/229/239/217 -> +0002 167/236/249/223 -> +0003 183/253/261/236 -> +0004 209/274/280/257 tok/s.

## Quality

`quality/ref_logits.py` runs the original BF16 model layer by layer from disk (the 41 GB n-gram table is read
row by row from the safetensors files), deterministically, and stores top-1000 log-probs per position for a
40k-token eval set (prose, code, math, chat, JSON). Calibration text shares no 32-token span with it, except the
synthetic JSON domain, whose records follow one template (7.7% of its spans recur; the filter exempts JSON). Any weight set can be
swapped in (`--override-ckpt`, `--ngram-nvfp4`, `--override-gguf`) and compared exactly (`quality/compare_ref.py`);
EXL3 models are scored with their own engine (`quality/score_exl3.py`), a running server with `quality/score.py`.

| | KL | top-1 | dNLL | top-1 flips where BF16 is >90% sure |
|---|---|---|---|---|
| **this checkpoint** (GPTQ asym INT4 on Hadamard-rotated inputs, 477k calib tokens + INT8 dense + NVFP4 table) | **0.0599** | **92.91%** | -0.0037 | 0.26% |
| same without the rotation | 0.0648 | 92.65% | -0.0031 | 0.30% |
| GPTQ symmetric INT4, 108k calib tokens | 0.0712 | 92.26% | -0.0004 | 0.27% |
| RTN INT4 instead of GPTQ | 0.0927 | 91.05% | +0.0122 | 0.37% |
| EXL3 4.17 bpw (turboderp) | 0.0512 | 92.84% | +0.0026 | 0.20% |

Generated text, judged by the BF16 model (`bench/gen_judge.py`: 16 prompts x 256 greedy tokens per engine, share of
generated tokens that BF16 would also pick, and their BF16 NLL). Engine-neutral, so it also covers GGUF engines the
harness cannot load, but noisier (each engine writes different continuations; ~0.4 points statistical error alone):

| | BF16 top-1 agreement | BF16 NLL |
|---|---|---|
| this recipe (Hadamard-rotated checkpoint) | 94.0% | 0.271 |
| this recipe, asym checkpoint (before rotation) | 93.6% | 0.260 |
| this recipe, symmetric checkpoint | 94.3% | 0.256 |
| llamAmpere v0.8.1, ATX 4.6 bpw GGUF | **95.8%** | **0.215** |
| Morrowmake TensorFold, FITQ 3.20 bpw (text re-tokenized, no token ids from the server) | 91.3% | 0.323 |

### 4-bit KV cache

Same harness, this checkpoint, K and V replaced by what each cache format returns (`quality/kv_sim.py`). Change against the fp8 cache, in
points of top-1 agreement with BF16 (standard error about 0.1 per column):

| KV cache | pool | 40 texts x 1k tokens | 6 texts x 8k tokens | KL |
|---|---|---|---|---|
| fp8 | 265k | 0 | 0 | 0 |
| **`rtx_kv4`** | **505k** | -0.34 | -0.22 | +0.003 |
| 4 bits, evenly spaced levels | 505k | -0.56 | -0.57 | +0.005 to +0.007 |
| 5 bits (not included here) | 409k | -0.22 | -0.25 | +0.001 to +0.003 |

Positions where BF16 is >90% sure flip as often as with fp8. On the served model: NLL of the same 240k-token text 2.2916 against 2.2906 with fp8, no
growth with depth (`bench/long_quality.py`); passages repeated up to 463k tokens later are predicted with 99.6-100% top-1; single values
(ports, paths, versions, ids) asked from 12 realistic texts of 40k-220k tokens: 236 of 240 right against 239 with fp8, and 39 of 40 at 440k (`bench/lookup.py`).
One artificial test was worse than with fp8: 300 near-identical records hidden in novels (235k tokens), thinking off, whole record at once: 12 of 100
right against 18, mostly because the model refused to answer more often. If exact recall matters more to you than length, use `KV=fp8`.

Decode path (measured on the first, symmetric checkpoint): greedy tokens from the server were judged by the BF16
reference (`bench/decode_vs_ref.py`): where the
decode and prefill paths disagree (2.5% of tokens, uncertain positions only), BF16 sides with each path equally
often (51 / 51), and the decode path's tokens score the same BF16 NLL (0.256 vs 0.258).

## Running it as a service

The container restarts by itself after a crash or reboot (`RESTART=unless-stopped`); a start takes about 6 minutes. To serve
other machines set `BIND=0.0.0.0` and `VLLM_API_KEY`. After changing `.env` run `docker compose up -d`, after changing
`patches/` or `docker/` run `docker compose build` first. `reasoning_effort` can be `off` (or `none`), `low`, `high` or `xhigh`;
`medium` is not a level of this model and returns an error.

## Benchmarks

The scripts in `bench/` talk to `http://127.0.0.1:8000`. Most need only Python; those that send long texts read `.txt` files from
`books/` (or `BENCH_CORPUS`), see Model preparation.

| script | measures |
|---|---|
| `api_checks.py`, `vision_check.py` | API features and images work |
| `fresh_decode.py`, `edit_decode.py` | one request: unseen prompts; code edits |
| `burst.py`, `sustained.py` | several users: all at once; steady load |
| `serve_bench.py`, `needle.py`, `soak.py` | prefill, cache hits and long contexts; recall at 243k; everything at the same time |
| `lookup.py`, `long_quality.py`, `endurance.py`, `gsm8k.py` | exact values from realistic long texts; text and recall up to the full context; growing conversations under load with a check for mixed-up answers; math |
| `decode_check.py`, `decode_vs_ref.py`, `gen_judge.py` | correctness of the decode path; text quality judged by the BF16 model |

`kernels/` holds the correctness tests and launch-setting sweeps of the patched kernels. Run them inside the built image with the
server stopped, e.g. `docker run --rm --gpus all -v ./kernels:/k:ro --entrypoint python3 qwen4-rtx3090 /k/test_qsa_fused.py`.

## Prior art

[bonellisystems/Qwen4-35B-A3B-1x-RTX3090](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090) (Strata,
single stream), [syv-ai/HyperQwen `qwen4-35b-a3b-sm86`](https://github.com/syv-ai/HyperQwen/tree/qwen4-35b-a3b-sm86)
(the sm86 kernel ideas: W8A16 split-K, small-linear GEMV, fused HC, pruned draft vocabulary, host embedding),
[tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) (DFlash2 taps),
[Mia-AiLab EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB) and turboderp's EXL3 quants (the quality
bar), NInfer (baseline).

## License

Apache-2.0 (see `LICENSE`). The patches modify [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0, Copyright contributors to
the vLLM project); patch `0006` is adapted from tonyd2wild/Qwen4-35B-A3B-RTX3090 (Apache-2.0). The weights on Hugging Face are derived from
Qwen/Qwen4-35B-A3B and RadixArk/Qwen4-35B-A3B-Dflash2 (both Apache-2.0).
