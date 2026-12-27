# GUI-153 — Strict accelerator probe

## Why

Prove that the OpenVINO NPU plugin actually compiles and executes a small graph
on the selected accelerator before attempting the draft LLM. Device enumeration
alone is insufficient. Neither a simulated result nor a CPU smoke run is a
successful NPU hardware validation.

## Setup

Use the Intel driver matched to the physical machine, operating system and
OpenVINO version. See the [official NPU device guide](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)
and [device properties](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/query-device-properties.html).

In a dedicated Python environment, install a compatible release of OpenVINO
and NumPy; record the exact installed versions before running. For example:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install openvino numpy
pip freeze > requirements.actual.txt
python3 benchmarks/npu_probe.py --device NPU --width 256 --output results/npu-probe.json
```

The same probe can explicitly target CPU or GPU (including GPU.0) for controls.
It never uses AUTO, MULTI, or HETERO. A reported CPU fallback or an unavailable
execution-device property cannot pass. It checks outputs against NumPy FP32
reference computations with tolerance for FP16 inference, and preserves compile
latency, samples, device inventory and optional NPU memory/driver properties.

## Limitations

This is a fixed batch-1 FP16 synthetic MatMul, not a language model, memory
bandwidth benchmark, or proof of MoE or quantization support. Timing includes
synchronous request overhead; input transfer and driver scheduling may affect
results. Device DDR allocation properties are not DRAM traffic counters and
do not establish on-chip SRAM residency. Real deployment validation is pending
access to the Intel Core Ultra 7 255H.

The fake runtime unit tests cover successful and failing control-flow and
numeric validation. They must never be reported as actual accelerator execution.

## Gates after hardware access

- Save explicit NPU, CPU and iGPU probe JSON; record driver/runtime versions.
- If NPU compilation succeeds, try a compatible small draft-model export
  with fixed context, explicit NPU, and inspect token output and latency.
- Compare sequential and concurrent streaming/inference under controlled
  thermal and power conditions. Obtain genuine DRAM counters where available.
- Until then, implement the verifier, traffic model and draft interface with
  deterministic offline tests. Modelled results remain labelled as such.
