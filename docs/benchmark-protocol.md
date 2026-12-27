# M0 memory baseline

## Question

How much useful streaming throughput can the 255H sustain, and how much is lost
when other accelerators contend for shared DRAM?

## Scope of the first prototype

The C++20 microbenchmark measures a CPU sequential unsigned reduction or
copy over disjoint contiguous chunks, with workers created and parked before
the timed pass. Allocation, warmups, copy validation and process startup are
outside the reported timing. Synchronization and thread completion overhead
are included. The Python standard-library runner builds natively and records
raw samples and machine metadata as JSONL.

Read counts input bytes; copy counts input plus output. These are **logical
bytes**, not physical DRAM traffic. Cache hits, write allocate, non-temporal
stores, prefetching, and kernel implementation can change the relationship.
Small working sets are useful controls, not DRAM bandwidth estimates. Even large
sets only approximate sustained sequential CPU bandwidth; MoE expert access
may achieve much less.

## Run on the target laptop

Requirements: Linux, Python 3.10+, C++20 compiler and standard library.
No accelerator SDK is required for this first experiment.

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_memory.py --sizes 1,32,256,1024 --threads 1,2,4,8,16 \
    --repeat 7 --warmup 2 --output results/cpu-ac-idle.jsonl \
    --note "AC power; performance profile; other workloads closed"
```

Record CPU affinity, power profile, power source, thermal conditions, RAM rate,
OS and driver version. Repeat on battery and under sustained loads separately.
Use taskset to constrain cores for controlled P/E-core comparisons, after
identifying the CPU topology. Run several independent sessions; compare
medians and dispersion, not just the highest sample. Keep raw results.
Avoid running memory-heavy inference simultaneously unless the test is
explicitly a contention experiment. Check swap and temperatures.

## Follow-up gates

1. Confirm real CPU and actual memory topology. Measure external DRAM traffic
   using available, validated platform counters; report unavailable counters.
2. Add iGPU streaming and NPU inference workloads independently. Verify actual
   device execution, not CPU fallback. Characterize each alone and concurrent.
3. Build matched target model benchmarks. Record total accepted/emitted token
   counts, model revision, context, quantization, TTFT, p95 inter-token latency,
   and memory pressure.
4. Only then add speculative verification and compare total DRAM bytes (or
   clearly labeled estimates) per emitted token.

Do not extrapolate laptop performance from runs on remote CI machines.
