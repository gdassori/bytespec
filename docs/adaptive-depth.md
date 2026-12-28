# GUI-160: Pre-draft depth policy

Choose K before drawing the current block's proposal tokens. Forecasts must
come from past observations or prefix-only features, never the sampled future
proposal itself: conditioning depth on sampled proposals can invalidate the
reference verifier's sampling contract. This policy does not alter routing or
sampling distributions.

For K conditional acceptance probabilities a_i, expected emitted tokens are
1 + sum of prefix products of a_i. The extra token is the correction or bonus.
This assumes no EOS and room for K+1 tokens; larger depths are excluded near
the generation limit. Costs cover the entire block, including rejected work,
correction/rollback and transfer overhead. Use GUI-162's expert union estimate
or unshared estimate according to the actual kernel, not whichever is smaller.
Each stage has its own effective bandwidth: draft, target expert and other
traffic. Estimated serialized seconds equal sum(bytes / effective bandwidth)
plus fixed seconds. Rates are effective calibration parameters, not hardware
peak bandwidth or measured DRAM counters. Concurrent execution, EOS, prediction
uncertainty and non-additive contention require a later calibrated model.

Select minimum estimated seconds per emitted token; ties prefer smaller K.
Require a K=0 matched baseline and at least 5% modeled speedup by default;
otherwise return K=0. Also report modeled bytes per token, since reducing bytes
can still reduce throughput if effective kernel bandwidth falls. This is a
forecast guard, not a guarantee of actual performance. No measured gains.

Related research: Lan, *Speculative Decoding for Mixture-of-Experts Models:
Expert Bytes, Kernel Bandwidth and the Best Draft Length* (Oct 25, 2026),
https://arxiv.org/abs/2610.34440. This motivates separate effective bandwidths.

Run `python3 -m unittest discover -s tests -p test_depth.py -v`.
Next: calibrate per-depth forecasts on training traces and evaluate fixed K,
adaptive K and matched baseline on held-out workloads, including actual
latency/traffic and fallback behavior. GUI-160 stays open until then.
