# Architecture

## Scope

The project is a local-first orchestration toolkit for four Gemma 4 MTP pairings. It has two strict boundaries:

1. **Publication path**: build official Google assistant/drafter GGUF files and produce Hugging Face-ready assistant repositories.
2. **Deployment/test path**: acquire a selected full target GGUF from Bartowski, compile/detect a suitable `ik_llama.cpp` runtime, benchmark MTP pairing, and expose the best measured pairing as a local API endpoint.

## File boundaries

```text
outputs/                  # assistant-only Hugging Face upload source
work/sources/             # official Google assistant snapshots
work/benchmark-targets/   # local full target GGUFs; never uploaded
benchmarks/               # local plans/results/logs/API recommendation
~/.cache/ik-mtp-formatter/ik_llama.cpp/  # default WSL runtime checkout/build when project is on /mnt/c
```

## Modules

| Module | Responsibility |
|---|---|
| `hardware.py` | Detect WSL/Linux, GPU name, VRAM, CUDA driver capability, compute capability, toolkit and `libcudart`. |
| `runtime.py` | Produce/execute safe dependency plans and compile `ik_llama.cpp` for CPU or detected CUDA architecture. |
| `recommend.py` | Query remote target sizes and select model/quant recommendations using conservative VRAM budgets. |
| `models.py` | Canonical four-family assistant/target/Bartowski repository registry. |
| `targets.py` | Remote GGUF enumeration, file sizes, quant parsing, split-shard handling and downloads. |
| `pipeline.py` | Assistant conversion, target acquisition, benchmark preparation/execution and assistant-only upload. |
| `benchmark.py` | Generate Gemma MTP profiles, run warmed multi-prompt measurements, retain diagnostics and select the fastest MTP serving profile. |
| `server.py` | Start a chosen or measured-best plan as a local OpenAI-compatible endpoint with binding safety checks. |
| `ui.py` | Guided hardware-aware TUI and manual expert workflow. |
| `cli.py` | Scriptable commands: `doctor`, `setup`, `runtime-build`, `recommend`, `auto-run`, `run`, `bench-run`, `serve`, `verify`, `upload`. |

## Runtime setup safety

In WSL, GPU access comes from the Windows NVIDIA driver. The toolkit installer must not install or replace a Linux NVIDIA driver. `runtime.py` therefore:

- detects WSL separately from native Linux;
- reads the driver-advertised CUDA maximum from `nvidia-smi`;
- selects only a matching `cuda-toolkit-X-Y` package;
- never installs `cuda`, `cuda-drivers` or `nvidia-driver-*` under WSL;
- detects toolkits even when `/usr/local/cuda*/bin` has not yet been added to `PATH`;
- compiles CUDA code for the detected compute capability, for example `sm_120` on an RTX 5090.

Native Linux package/driver combinations vary, so CUDA toolkit installation is advisory outside WSL; CPU runtime compilation still remains available.

## Automatic recommendation strategy

Recommendations are derived from the live GGUF file metadata exposed by the Bartowski repository for each target family. A conservative budget reserves VRAM for runtime workspaces, KV cache and the MTP assistant. The recommender exposes three policies:

- `quality`: largest capable family and highest-preference quant within estimated full-GPU fit;
- `balanced`: practical quality/throughput selection;
- `speed`: smaller full-GPU-oriented target selection.

The model picker never claims a final performance result. The benchmark step determines the best measured profile.

## Benchmark and serving lifecycle

```text
Hardware detection
→ dependency installation (optional/safe)
→ ik_llama.cpp runtime compilation
→ assistant GGUF publication build
→ selected target GGUF download
→ baseline + MTP profile generation
→ warmed multi-prompt benchmark execution
→ recommended_serve_profile.json
→ localhost API serving of selected profile
```

For Gemma 4, profiles use external MTP assistants:

```bash
--spec-type mtp -md ASSISTANT.gguf -ngld 99 --draft-max N --draft-p-min 0.0
```

This project deliberately does not present recurrent-model CUDA checkpoint modes as Gemma 4 conversion optimizations.
