# The Q5_K quality tier for the split engine (TP2, 2× 2080 Ti 22G)

How to build and run the Q5_K quality-tier `split-native` model for `strata-split-2`
(tensor-parallel TP2 over NVLink). Verified in production on 2× RTX 2080 Ti 22 GB
(NVLink `NV2`): highest accuracy of all tested tiers (20/20 on the 20-question
multi-domain set), at the cost of ~45% slower decode than the IQ4_NL tier.

The engine binary is the same one the IQ4_NL tier uses (README build:
`-DSTRATA_SPLIT_MODEL=q4lite -DSTRATA_SPLIT_HOSTRING=OFF`); the quantization tier
is a property of the `split-native` model file, not of the binary.

## Tier spec (measured, tensor-level)

| Part | Type | Notes |
|---|---|---|
| dense (attn QKV/O, ssm_*, shexp, output) | Q8_0 | ~4.5% of tensors but on every token path; full precision keeps attention quality |
| router (ffn_gate_inp) | F32 | routing decisions stay full precision |
| gate/up experts, blk.0-31 | Q5_K | the tier's core: 5.5 bpw on the most precision-sensitive part |
| gate/up experts, blk.32-39 | Q8_0 | "deep layers get more" — these are Q6_K in the source and are requantized to Q8_0 (see below) |
| down experts (all 40 layers) | Q4_0 | least quantization-sensitive part; saves ~5.4G + ~10% speed vs Q8_0 |
| hyper-connection down/up | Q8_0, LR padded 256→288 | done by the converter |
| PLE (per_layer_token_embd.weight) | Q8_0 | appended from the separate PLE GGUF |
| MTP layers (blk.40.*) | dropped | block_count set to 40; the MTP draft is supplied separately via `--mtp` |

## Conversion

Tool: `terminal/tools/qwen4_split_native.py` (in this repo; needs `qwen4_split_gguf.py`
and `_paths.py` alongside it — `_paths` resolves the GGUF library itself: the bundled
`strata_gguf.py`, or llama.cpp's gguf-py when `STRATA_GGUF_PY` names a folder).

Inputs:

- shard 1 of the source trunk GGUF (e.g. unsloth `UD-Q5_K_XL` for Qwen4-35B-A3B)
- a PLE GGUF holding `per_layer_token_embd.weight` (Q8_0 recommended; the converter
  warns otherwise)

```sh
python3 terminal/tools/qwen4_split_native.py \
    --gguf  /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
    --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
    --down-type q4_0 \
    --out /path/to/split-native-q5k-q8ple.gguf
```

**Q6_K caveat**: the split engine has no Q6_K expert kernel. The converter therefore
requantizes every Q6_K expert tensor (gate/up/down) to Q8_0 unconditionally — that is
how the blk.32-39 gate/up end up Q8_0. Non-Q6_K down experts follow `--down-type`
(default `q4_0`; use `keep` to leave them as-is).

Full-Q8 variant (all experts Q8_0, "never downgrade" accuracy variant): let the Q6_K
branch cover the deep layers and keep the rest of the experts at source quality; the
result is ~52.7G and needs `FNX_EXPERT_RAM_GIB=16` to keep 1M context. Measured
accuracy was indistinguishable from the standard tier on the 20-question set — the
Q4_0 down experts are the cheap part, not the accuracy part.

## Runtime (verified production config)

Engine args:

```
--native /data/Qwen4-35B-A3B/split-native-q5k-q8ple.gguf
--mtp /data/Qwen4-35B-A3B/mtp-bf16/rt-lr288-v2
--max-context 1048576
--spec 2
--lookup 15
--conversation-cache-mib 4096
--batch 1
--vision
```

Environment:

```
FNX_EXPERT_RAM_GIB=10.0          # 16.0 for the full-Q8 variant at 1M ctx
FNX_PFX_ATTN_I8=1                # Turing sm_75 INT8 tensor-core attention
FNX_PF_PASS=4
FNX_PF_HCSPLIT_F16=1
FNX_MTP_EXPERTS=q4_0
FNX_EXPERT_PROFILE=/data/Qwen4-35B-A3B/expert-profile-q4lite-uniform-raw.bin
FNX_SKIP_BAR1_CHECK=1
```

Both GPUs (`gpu: [0, 1]`), tokenizer dir alongside the model, vision encoder on CPU
(`mmproj-F16.gguf`, so VRAM stays free for 1M KV + experts). Set the server's
`api_key` to your own — it is not shared.

## Monitor telemetry

The PP progress line this tier emits (`PP <done> <total> <ms> <rate>`, rate over the
freshly read tokens only) is what the monitor's live prefill value and telemetry
curves sample; on builds without the ms/rate fields the live value stays "-" and
cache-reused prompts report an inflated rate. The companion patch in this PR
(`split/session`) adds those fields to the split engine's PP line.
