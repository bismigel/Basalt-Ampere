# HANDOFF — Muse Glimmer 1.5 on the A4500 (`sm_86`) via Basalt

**Status:** fork created, branch created, research done. No code changes yet, no model
downloaded, production untouched.

## Goal

Owner asked to replace the Qwen4 lane on the A4500 (`.85`) with “Glimmer 1.6”, research
best engine/settings first, with downtime accepted. **There is no public Glimmer 1.6**
— Meta's latest is **`meta-models/Muse-Glimmer-1.5-30B`** (Dec 18 2026, Apache 2.0).
Treat the target as Muse Glimmer 1.5 unless the owner supplies another checkpoint.

We are trying **Basalt** on the A4500 first because its Ada fork supports Muse Glimmer
1.5 with STQ packs that fit 20 GB and has a more direct serving stack; **llama.cpp CUDA
remains the fallback** if the sm_86 port cannot pass quality/speed.

## Fork / branch

- Fork: <https://github.com/bismigel/Basalt-Ampere> (fork of
  <https://github.com/Cybertiron/Basalt-Ampere>)
- Local worktree: `/mnt/dev/projects/basalt-ampere`
- Branch: `sm86-museglimmer`, based on `ampere-sm86-v011` at `affcbd444`
- Remotes: `origin` = fork, `upstream` = `Cybertiron/Basalt-Ampere`
- `HANDOFF.md` is a local branch note — delete it before any upstream PR (repo
  `CONTRIBUTING.md` says no notes/scratch files in the repo).

## Target hardware / environment

Host `.85` `malunggay-ai`:

- **GPU 0:** NVIDIA RTX A4500, **20,470 MiB**, compute capability **8.6 (Ampere
  `sm_86`)**, 200 W power limit, driver **620.85.02**, CUDA UMD **13.5**
- **GPU 1:** GTX 1660 SUPER 6 GB (`sm_75`) — not the target; if testing directly
  pin `NVIDIA_VISIBLE_DEVICES=0` / `--gpu 0`
- NixOS 27.05 unstable, kernel 7.3.9, 32 GB RAM; `/mnt/models` has ~639 GB free
- Currently **18.8 GB of the A4500 is used by `inference/llm-qwen4`** on port 8000.
  Stop/scale that deployment (`kubectl --kubeconfig ~/.kube/malunggay-ai.yaml -n
  inference scale deploy/llm-qwen4 --replicas=0`) to free VRAM for Basalt testing.
  Downtime is accepted; restore it if the Basalt test fails.
- Tools in `.85` PATH: `python3`, `uv`, `nix` 2.35.6. **`nvcc`, `cmake`, `ninja`,
  `gcc` are not in PATH.** Use a Nix shell with CUDA 13.x toolkit + GCC 13/CMake
  3.24+ (3.30 for presets) + Ninja, or a CUDA 13 build container. Driver supports
  CUDA 13.5; cuBLAS 13 (`libcublas.so.13`/`libcublasLt.so.13`) is needed at runtime.
  Linux archive baseline glibc 2.38+ is fine on this NixOS (2.44).
- `llm-qwen4` production manifests are elsewhere (`/mnt/dev/projects/bakuran-gitops`
  `manifests/base/ai-platform/llm-qwen4.yaml` + `ai-gateway/litellm-config.yaml`).
  **Do not touch production or the gateway in this repo** until Basalt passes;
  cutover is a separate `bakuran-gitops` PR.

## Why Basalt here (and what is already in this branch)

`Cybertiron/Basalt-Ampere` `ampere-sm86-v011` is **Basalt-Ada v0.11.0-ada.1** with
Ampere `sm_86` main-card fallbacks ported from `whiteh4cker-tr/Basalt-Ampere`:
FP16-MMA `gemm_kernel86` for MXFP8 prompt GEMM, software E4M3 conversion, cuBLAS
BF16 prompt products, sm_86 guards, and FP8-KV attention routed to the plain rows
kernel on sm_86. It already contains the **103 `museglimmer` files** and the
Muse Glimmer adapter, but the fork's README says **only Mistral 5 Nano was built
and tested on `sm_86`**; all other families are untested. Known limits:
`--gpu-mode tensor` does not work on sm_86; dense Muse Glimmer cannot use
`--gpu-mode peer` (no experts).

Other forks checked:
- `KurrynDev13/Basalt-Ada` — Ada `sm_89` main card only (`PEER_AMPERE` is expert
  peer tiers only; not for dense Glimmer).
- `whiteh4cker-tr/Basalt-Ampere` — older v0.7.2/0.9, no `museglimmer` adapter.
- `Nevern1y/Basalt-Ampere-Next` — Muse Glimmer 1.5 listed as planned, not native.

## Model packs

Basalt model docs in this repo:
- `docs/models/museglimmer.md` (memory, slots, chat/tools, quality, speed, exact
  serve commands)
- `docs/precision/museglimmer.md`
- `docs/model-file/museglimmer.md`
- `docs/building.md`, `AGENTS.md`, `CONTRIBUTING.md` — **read these first**.

Packs from Hugging Face:
- Official NVFP4 pack: `jesdga/Muse-Glimmer-1.5-Basalt` →
  `Muse-Glimmer-1.5-30B-NVFP4.basalt` (17.98 GiB)
- STQ-Trellis packs: `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`
  - `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` — 15.32 GiB (target 24 GB)
  - **`Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` — 13.86 GiB (target 16 GB
    all-in with DFlash + vision + 128K KV; best first pick for 20 GB A4500)**
  - 2.50bpw 12.39 GiB, 2.00bpw 10.93 GiB
  - Each `.basalt` bundles DFlash 2 (1.74 GiB) and the vision tower (1.61 GiB)

Download to `/mnt/models/basalt/` on `.85` (never commit weights):
```sh
mkdir -p /mnt/models/basalt
uv tool run --from huggingface-hub hf download \
  florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt \
  Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt \
  --local-dir /mnt/models/basalt
```
Text-only first: skip `--vision` / `--vision dynamic` (saves RAM/VRAM); use
`--kv int8`, **not** `--kv fp8`/`nvfp4` on sm_86.

## Build and run (first attempt)

```sh
cd /mnt/dev/projects/basalt-ampere
cmake -S . -B build-sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=museglimmer \
  -DBUILD_TESTING=ON
cmake --build build-sm86 -j"$(nproc)"
uv sync --python 3.12
bin/basalt doctor
```
If `nvcc`/cuBLAS are absent, enter a Nix shell/container with CUDA 13.x, GCC 13,
CMake + Ninja and expose `CUDA_PATH`/`CUDACXX`; do not lower the architecture to 89.
Check `BASALT_CUDA_ARCH_A` in `CMakeLists.txt`/`cmake/` actually becomes 86.

Serve (after stopping `llm-qwen4` so VRAM is free):
```sh
bin/basalt serve \
  /mnt/models/basalt/Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt \
  --gpu 0 --kv int8 --max-context 131072 --spec 16 --port 18080
```
Then optionally test `--max-running 2` and `--vision dynamic`; keep `--max-context`
at least 126,976 (the production `local-a4500` floor). Basalt OpenAI API:
`/v1/chat/completions`, `/health`, `/v1/status`; server logs show `loaded`, `kv`,
`slots`, prompt/decode rates.

## Most likely code areas / blockers

- `src/models/museglimmer/museglimmer.cmake` — `museglimmer_stq_mxfp8` and
  `museglimmer_kernels` are built with `${BASALT_CUDA_ARCH_A}`; check target arch
  plumbing for 86.
- `src/models/museglimmer/kernels/attn_prompt_sm89.cuh` — name says Ada-specific
  prompt attention; likely needs an sm_86 path.
- `stq_prompt_mxfp8.cu`, `stq_prompt.cu`, `stq_dense.cu`, `stq_dense_ws.cu`,
  `kv_fp4.cuh`, `attn_mma.cu`, `attn.cu`, `attn_prompt.cu` — look for
  `sm_89`/E4M3/FP8/FP4/TMA/`cp.async.bulk` dependencies and reuse the
  `gemm_kernel86` FP16-MMA fallback.
- `model.cpp`, `native.cpp`, `pack.cpp`, `prompt.cpp`, `session_*.cpp`,
  `split*.cpp` — runtime registration and fallback dispatch.
- Find existing am86 patterns with:
  - `git log --oneline --all --grep='sm_86\|Ampere'` (key commits: `bb9f5e31c`,
    `7fa6fc00a`, `36bc6717c`, `aa5364f56`, `4e8d37d07`)
  - search for `gemm_kernel86`, `__CUDA_ARCH__`, `PEER_AMPERE`, `hc_fp8`,
    `mxf8f6f4`, `prefill fp8`.
- Start by compiling `-DBASALT_MODELS=museglimmer` and reading the first error(s);
  then run `bin/basalt serve` and capture `engine.log` at
  `~/.cache/basalt/<id>/engine.log` for crash/NaN details.

## Acceptance tests before production

1. Build succeeds on Linux with `-DCMAKE_CUDA_ARCHITECTURES=86` and
   `-DBASALT_MODELS=museglimmer`; `bin/basalt doctor` passes.
2. STQ 3.0bpw pack serves on `.85` GPU 0, peak VRAM **< 20,470 MiB**, no OOM/NaN/
   garbled output; `kv`/`slots`/`loaded` logs clean.
3. Smoke: chat, streaming, tool call/schema, `reasoning_effort` `low` and `high`,
   126,976-token prompt/needle, greedy reproducibility, 2 concurrent requests if
   `--max-running 2` fits.
4. DFlash acceptance (`--spec 16` vs `--spec 0`) and prefill/decode numbers at
   200 W limit, 1 and 2 streams; compare to the llama.cpp reference in
   `docs/reference/llm-lane-*.md` and to this repo's Muse Glimmer Ada numbers
   (note those are RTX 5090 numbers; do not quote them as A4500 results).
5. Quality: run the repo's quality suite (`basalt-bench --quality` / as documented
   in `docs/precision/quality-suite.md`) against the BF16 Muse Glimmer 1.5
   reference; record mean KLD, top-1 agreement, PPL; compare with
   `docs/precision/museglimmer.md`. Follow the parity/profile/ABBA evidence rules
   in `CONTRIBUTING.md` if opening a PR.
6. Soak stable for at least ~1 hour; restore the production Qwen lane if Basalt
   fails. If Basalt passes, report numbers here before touching production.

## Fallback plan (llama.cpp, if Basalt sm86 fails)

Official GGUF `meta-models/Muse-Glimmer-1.5-30B-GGUF`:
`INT4-Q4_K` 14.61 GiB + `dflash-…` 1.75 GiB (skip `mmproj` 1.55 GiB, text-only).
Use llama.cpp CUDA latest (`server-cuda`), build `sm_86` with
`GGML_CUDA_FA_QUANTS` including `q4_1-q4_1`; hybrid SWA KV needs upstream PR
#35154 (`-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`);
official sampling `temp 1.0 / top_p 0.95 / top_k 64`, `reasoning_effort low` as
gateway default. Reference numbers and patch options: RTX 4090 recipe
<https://github.com/lucataco/Muse-Glimmer-1.5-RTX-4090> and
<https://github.com/weizx208/muse-glimmer-1.5-30b-benchmarks>.

## Upstream contribution

Owner wants an upstream patch if this works. Read `AGENTS.md`,
`CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`; follow parity tests,
microbench, `basalt-bench` ABBA evidence, and quality results. Do not amend or
force-push shared branches. Check open PRs/issues first (`Cybertiron/Basalt-Ampere`,
`KurrynDev13/Basalt-Ada`, `whiteh4cker-tr/Basalt-Ampere`, `Nevern1y/Basalt-Ampere-Next`).
PR should target `Cybertiron/Basalt-Ampere` first; then upstream/generalize only
if clean. Before opening any public PR, confirm with owner per repo rules.

## Current production context (do not change from this repo)

A4500 lane is Qwen4-35B-A3B IQ3_XXS in `inference/llm-qwen4` (`local-a4500` /
`local-pool` member); `.86` is offline/AMD and out of scope. Gateway is on `.85`
standalone k3s (`~/.kube/malunggay-ai.yaml`); production cluster is separate
(`~/.kube/config`). Production cutover after Basalt passes: separate
`bakuran-gitops` PR replacing `llm-qwen4` service/model with Glimmer + updating
sampling (`1.0/0.95/64`) and `reasoning_effort: low` in `litellm-config.yaml`,
with no client changes.

## Next command

```sh
cd /mnt/dev/projects/basalt-ampere
git status -sb
# 1) set up CUDA 13 / GCC 13 / CMake 3.30 / Ninja toolchain, then run the build command above
```
