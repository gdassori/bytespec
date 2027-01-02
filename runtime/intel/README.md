# Native Intel inference on Linux

## T-Qwen4 target and verification

The hosted build concatenates mat.cl, router.cl, ops.cl, attention.cl and
io.cl in that order, compiles offline for ARL-H B0 and embeds the IR-free ZeBin
in bytespec-intel-target.so. The C11 launcher
initializes Level Zero in GPU-only mode. Python records fixed programs
for the pinned checkpoint. The active workload submits the single-position
list containing the embedding, all 40 text blocks, the complete 248,320-row
head and greedy selection. The paired list remains available for FP32 checks. Separate KV16
experiments use up to four positions with perfect or causal proposals.

The host packs weights once, tracks token history, reads sparse compressed
inputs and submits the list. The GPU keeps the model, recurrent state and KV
cache across all steps. The intel-decode workload uses the standard Python
library. Both arms use the fused gate/up graph on the same allocations.
Two ABBA cycles compare the mat66 control with specialized U27_1 kernels
for SSM, attention, channel mixers and shared experts. Each of eight trials resets
state, warms once and emits 64 greedy tokens with FP32 KV. All 65 IDs must
match the six-thread CPU digest. Report the median of four whole-trial rates
per arm and the ratio of those medians. Queue time includes synchronization.

The tuned path handles 201 products with dense66, interleaving two independent
SIMD16 vISA dot products per row. For 211 small-row products wide66 spreads
each row over eight subgroups. The first subgroup combines the partial dots
in the original FP32 order after a shared-memory barrier. Each path retains
1,585 commands per token and the original packed matrices.

A separate ABBA diagnostic compares the tuned path with and without binary16
storage of private, immediately consumed Hadamard outputs. Only eligible
projection inputs are rounded. Accumulators, KV and recurrent state remain
FP32. Require repeatable token sequences and publish a speed ratio only on
a match with the CPU digest. Equality on this prefix is not a quality study.

The supervisor samples GT clocks and memory availability outside the worker
and reports which IMC events are advertised. After the replays a streaming
kernel reads 256 MiB of packed output weights four times for warmup and
eleven times for measurement. Check all 524,288 output words against the
CPU after the last launch. Divide input bytes by median device or synchronous
host duration to report logical GB/s. No physical DRAM counters are sampled.

The optimizer checks that maps, transforms, inputs and live scratch ranges
allow one shared computation. A SIMD16 group selects one physical tier,
loads each activation once and accumulates gate and up along independent
vISA MAD chains before the existing SwiGLU. Other layouts keep their split
commands. The skipped group count covers unmapped work in the previous
gate and up projections only. It is calculated from dispatch geometry.
The additional saving from computing two outputs per group is separate.

After all throughput trials, replay the first eight positions in each arm
on dedicated command lists with GPU timestamps surrounding every dispatch.
Each stage sample sums timestamp deltas, including synchronization overhead.
The gate/up stage begins after selection and ends before SwiGLU, including
its input transforms. Replay times help locate costs and are excluded from
token rates. The single-position lists share the same model allocations.

Keep the raw first and last GPU ticks of each replay step. Stage ticks must
sum exactly to that device interval, accounting for wrap. Check chronological
ordering and the host and device budgets over each eight-step replay.
The nominal GPU clock conversion can exceed one host queue sample. Preserve
those indices in replay_clocks instead of treating the clocks as identical.
Reject a replay if cumulative device time exceeds cumulative host queue time
or if its first-to-last GPU span exceeds the enclosing host interval.

The T3_2 probe compares a direct unpack with a lossless 2-bit layout and
inline SIMD16 vISA multiply-adds for two positions over 4,096 expert rows.
It verifies every output bit across arms, checks 128 values against a scalar
reference and times five ABBA cycles after 16 warmups. Its ratio includes
both layout and arithmetic changes. Physical register allocation and final
instruction selection are handled by Intel's compiler.

## FP16 key and value storage

The single-position decoder defaults to KV16. After normalization and
RoPE, op11 rounds K and V into contiguous binary16 arrays using ties-to-even.
Op12 expands on load and retains FP32 score, softmax and value accumulation.
The 30 recurrent layers and every projection input stay FP32. Ten attention
layers with two KV heads of width 256 use 1,331,200 active bytes at 65 slots
instead of 2,662,400. The shared arena still reserves room for the control.
The paired command list and its bootstrap remain FP32.

The version 8 receipt preserves the earlier version 7 FP32 controls and
adds two tests. First, reset state for each arm of two FP32/FP16 ABBA cycles.
Process seed 248044 outside the timer. Feed exactly the first 64 predictions
from the CPU-matched control, computing all logits and a winner at each step.
This measures the same workload even if outputs change. Record every
prediction and the first difference with the seed prediction at index zero.
Then measure two independent FP16 greedy trials with actual feedback.

The optional kv-match controller runs a separate pinned Vulkan reference
after the Intel process exits. Its build changes only the llama-bench
generation routine on top of the existing Qwen4 Vulkan patch. Both
implementations evaluate exactly the same seed and 64 inputs from the
same two GGUF files, one position per submission. Both time the full
vocabulary and selection. The reference selects on the host and the Intel
target selects on device. Only the inner 64-step interval is compared.
The outer llama-bench timing includes setup for the seed and logging.
The four fixed-prefix trials per implementation run sequentially on the
same machine. The previous random-input tg64 figure is historical only.
The Intel library has no link to the reference executable or its runtime.

## Perfect-draft verification with four positions

The intel-decode session writes oracle4.json and a separate oracle4 summary.
Use the first serial FP16 greedy run to supply perfect predictions. Both
arms start with one untimed seed and consume the same 64 tokens. Each quad
contains the current input and three perfect successors. One synchronous
list computes four outputs, including all logits and four greedy winners.
All positions commit in this control. This measures verifier throughput
at perfect acceptance with zero proposal cost.

For every dense row one SIMD16 subgroup reuses each decoded coefficient
across four FP32 accumulators with inline vISA MADs. Routed projections
use 32 position/expert slots. The recurrent and convolution kernels advance
in causal order. The FP16 attention mask includes only the current position
and its prefix. Sparse gathers also advance one position at a time.

Measure two ABBA cycles, count full 64-token trials and report the ratio of
median rates. Check every prediction against the serial greedy run. Separate
timestamped replays compare the exact bytes of all 64 hidden vectors and
all final recurrent, convolution, PLE and KV state, including reserved
padding. Hashes and timestamps stay outside throughput trials. Use the
sum of stage ticks divided by clock frequency and 64 for seconds per
position in either replay. A quad sample represents four positions.

## Reuse of routed experts within a four-position block

The separate reuse4.json measurement keeps the same perfect FP16 prefix,
routing, original slot order, immutable packed weights and argmax. The quad
control launches the original 1,585 commands. The down, gate_up and both
arms add a grouping kernel after top-8 selection in each of 40 layers.
Their timing includes all 1,625 commands per block. A balanced four-block
order gives each arm four trials, each with the same 64 timed positions.
Compare whole-trial medians against the interleaved quad control.

Each of 32 slots checks for the same expert in the other positions. The
first occurrence owns the projection. Its four descriptor bytes hold the
one-based slot indices in ascending order, with zero padding. SIMD16 lanes
decode a weight once and accumulate one FP32 result per member, writing
each output to its original address. This preserves the existing reduction
order and works with either gate/up quantization tier.

The supervisor compares every prediction and separate hidden and state
hashes to the serial-checked quad run. Only the fully grouped replay
copies routing records to the host. Reconstruct every descriptor from
the recorded IDs and count distinct experts independently within each
layer and block. The byte counts describe useful packed coefficients
and scales. They exclude cache effects, activations, descriptors and
traffic from other parts of the model. They do not measure DRAM bandwidth.

## Exact causal proposals and rollback

The separate lookup4.json benchmark alternates normal KV16 greedy decoding
and causal prefix lookup in two ABBA cycles. For the latter, match the last
2 to 8 emitted tokens against earlier text. Prefer the longest match, then
the most recent one with three known successors. Submit the current token
and those successors to the original quad list. Without a match or with
fewer than four positions left, use one KV16 step. The host searches its
own emitted prefix only. There is no second model or NPU. The 64-token
wall time includes lookup, gathering, verification, rejection and serial
fallback. Count only committed outputs. This short fixed seed cannot
establish acceptance rates on other prompts.

After the seed, bs_verify4 always consumes one known input. Each matching
proposal extends the committed prefix until the first mismatch. The last
committed winner supplies the next input. Drop uncommitted tokens from
the host gather history. KV and PLE rows past the cursor are masked and
overwritten. Four FP32 recurrent slots preserve every possible committed
state. Six convolution rows preserve the three needed by the next step
even when a block writes four and commits only one. The arena grows from
256 to 264 MiB. No additional GPU copy or dispatch is needed for rollback.

Separate replays check all committed winners, hidden bytes and final state
against serial KV16. One repeats causal lookup. A second uses the reference
to force commits of one, two, three and four in rotation. Its inputs and
times are never used for the throughput comparison.

## Native MTP drafting on the same iGPU

The mtp4.json study keeps four balanced arms resident on one Intel GPU.
Compare serial KV16, causal lookup with the original quad, identical lookup
with both expert projections grouped, and three trained MTP proposals with
the grouped verifier. Every trial processes one untimed seed and measures
64 committed greedy outputs. The benchmark leaves the default path intact.

A second Level Zero engine runs the checkpoint's unrotated block 40 with
its own FP32 cache. It packs 987,115,520 bytes of matrices including a
private copy of the high vocabulary tier. The target keeps all 248,320
rows. Only the proposer restricts scoring to the 40,960 high physical
rows, using the inverse permutation and logical IDs for tie-breaking.
Dense attention covers the entire bounded prefix. The 41-command draft
list pairs the U27 token with four residual lanes, normalizes both inputs,
and applies the Q8 projection twice with two lanes per invocation. The
remaining mix, attention, top-eight experts and head use the same native
operators as the target. mat8 uses SIMD16 vISA multiply-adds.

For each block, start with the true previous target residual. Each of the
next two calls uses its predecessor's draft residual. Check the three
proposals in a single four-position target pass. Preserve the first draft
KV row. For each accepted successor, replace its tentative row using the
corresponding verified predecessor's residual. This needs only the first
12 commands, through the key and value writes. Mask discarded rows and
resume at the committed cursor. The last one to three positions, if any,
use serial KV16. Proposal, queue, host gather, residual transfer, cache
repair and fallback all contribute to end-to-end wall time.

The supervisor reconstructs acceptance and dispatch counts, verifies every
greedy token, compares committed hidden and state hashes on separate
replays and checks the first proposal of every block against a clean
64-step MTP replay driven exclusively by verified residuals. That replay
measures one-step agreement on the same continuation. It supplies no
inputs to the timed decoder. Report it separately from the fraction of
all three proposals accepted. Setup and correctness replays are untimed.

### Measuring the number of proposals

The depth study in the same receipt compares serial FP16 KV with one,
two and three proposals (mtp2, mtp3 and mtp4 respectively). The suffix
counts verifier positions, including the current token. All four arms
share the resident engines. Run a four-arm balanced crossover and its
reverse for eight complete trials per arm. Reset the relevant caches
before the seed of each trial. Replay each width separately and require
the same greedy tokens, hidden vectors, state and clean teacher results.

The pair uses existing matrix kernels with FP16 KV. The triple decodes
a shared weight tile for exactly three positions in SIMD16 vISA. The
three widths group exactly 16, 24 and 32 expert slots per layer. Measure host frame gathering separately from
proposal generation, target queue time and draft cache repair. All of
these costs remain in the 64-token wall clock.

### Verifier campaign scope

The `causal_mtp3_delta_mixer_fp16` receipt retains the serial and grouped
controls, real MTP depth study, four-arm B3 crossover, prefix checks,
GPU replays, route checks and post-timing draft ranks. All four arms use
serial KV16 for the final one or two positions. The controller limits are
unchanged. The supervisor rejects mixed schemas, including any archived
side section in the new receipt.

### Archived final-pair study

The first matched comparison on the ThinkPad rejected the extra proposal.
Across four ABBA cycles it added 22.02 ms to the median tail (165.92 vs
143.90 ms), losing six of eight trials. The final pair still has separate
offline checks for acceptance, rollback and discarded predictions.

The last archived panel compared `fixed2` against `down4_pair` with the same
final pair. Both use direct input, delta16 and FP16 KV. With exactly
two positions left, each makes one real MTP proposal and submits
the existing grouped two-position list with its original recurrence.
The two lists share the same persistent arena and four recurrent slots.
A rejection commits one position and leaves one serial KV16 step. An
acceptance commits both and includes the usual cache repair. With zero
or one position left the tail policies are identical.

The supervisor checks every full B3 block against the depth control,
including discarded winners. It checks the optional pair against the
clean one-step teacher, independent replay, committed hidden states
and serial final state. Even a discarded second winner must match across
the two lists. The queue total includes any final pair. Keep
that mixed total separate from the full-width B3 profile.

### Relating B3 trial costs to GT clocks

After validating a private controller archive and the complete Intel
session, use its trusted native-decode.json digest to join passive GPU
samples to the actual TG64 windows.

    python3 -m benchmarks.native_runtime.intel_mtp_clocks native-decode.json mtp4.json --sha256 "$NATIVE_SHA256"

The offline report checks the link to mtp4.json and reconstructs the
scheduled trials and their queue costs. Each window includes its start
and excludes its end. The default threshold is 800 MHz. Counts below
it are sample counts. Slower trials can contribute more readings.
The output distinguishes missing readings from zero and retains every
trial in the medians, including trials without telemetry. Queue time per
full block excludes serial steps. End-to-end rates include them. Clock
correlation alone cannot identify a power limit or a thermal cause.

### Archived MTP hidden normalization comparison

The active MTP path normalizes each 2,048-element residual lane separately.
The paired and quad variants change how the projection is scheduled. Both
use the same normalization for proposals and KV repair.

Revision `686ba39fe4e0dc71ded6aa8268d2615cffc4b9a2` also tested a single
8,192-element RMS reduction before splitting the residual into lanes.
The extra panel compared the two normalization axes with paired ingress
and the same QKV verifier in four ABBA cycles. Each arm had to reproduce
its own drafts, including discarded proposals, and match the same greedy
target and final state. On the pinned T-Qwen4 TG64 workload the global
variant needed more verification blocks and lost all eight pairs. The
result is specific to this checkpoint and workload.

For that revision, use its original session validator for the full receipt.
The current offline diagnostic still reads the archived `norm` section
with `--arm qkv_planes` or `--arm qkv_global`. The three recorded FP32
gain digests identify those vectors only. They cannot establish the origin
of the entire prediction head.

### Archived correction of the second MTP input

The `correction` study uses the same B3 verifier, 123 tiled projections,
compact experts, shared frames and FP16 target KV in both arms. Four
ABBA cycles compare the usual `both` drafter with `corrected`. Each
trial starts from the seed with an empty correction history. Block zero,
the first proposal of every block and all cache repairs use ordinary MTP.

After verification the first input of the block has always committed.
Its true residual and the corresponding first draft residual are a
matched pair even when the first proposal failed. Preserve that pair
for the next block only. At its second proposal, the GPU normalizes
each of the previous pair's four 2,048-element lanes, then updates a
running mean of verified minus predicted residuals. Add that mean to
the current normalized draft residual and normalize again before the
original gain. The first update overwrites the entire mean. The shared
draft allocation reserves three FP32 vectors after the token bytes,
two for the previous pair and one for the GPU-owned mean.

The timed interval includes saving the previous draft, uploading both
vectors, correction in the existing ingress kernel and any change in
the number of full blocks, repairs or tail steps. The corrected arm
may propose different tokens. Its complete rollout must repeat across
all eight trials and an independent replay. Require first-block parity,
the same clean teacher predictions, and exact serial target token,
hidden and final state agreement. No teacher or future target values
are inputs to the timed drafter.

### Draft ranks after timing

After the last timestamped replay, reconstruct the three- and four-position
rollouts from a clean draft cache. Start each block with the previous
verified residual and feed tentative residuals to later predictions. Require
every proposal to match the original rollout. Repair accepted rows as in
causal decoding. Only after a prediction finishes, read its scores and rank
the verified token among the 40,960 physical rows. Break ties by ascending
logical token ID. Check the entire permutation and reproduce the device's
winning ID and score. Rank zero denotes a token outside the shortlist.

Record ranks through the first rejection only. Later proposals in that
block use a different prefix. Require identical ranks where the two widths
share a block start and prediction depth. The supervisor reports the number
of eligible predictions and cumulative top-1, top-2, top-4, top-8 and
out-of-shortlist counts by depth. These describe candidate coverage on the
recorded prefix. They cannot measure acceptance or speed of a branching
verifier. Neither the score reads nor the reference tokens enter timed runs.

### Decision on matched B4 verification

Keep B3 for optimization on this checkpoint and device. In the matched
T-Qwen4 TG64 experiment on the ThinkPad 255H at revision
`d16b0f2f178d49a3b772f19c9e616cdcd5a0f35f`, both widths used real MTP,
direct input, tiled projections, compact experts, delta16 and FP16 KV.
Across four ABBA cycles B4 lost seven of eight paired trials.

| Width | Median tok/s | Median queue ms per block | Accepted proposals | Full passes | Serial steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| B3 | 23.94 | 75.00 | 33 of 58 | 29 | 2 |
| B4 | 20.82 | 83.94 | 33 of 87 | 29 | 2 |

Only one of nine reachable third proposals matched. The extra position
increased verification time without reducing submissions. These results
cover a single continuation. Retain the existing width checks and revisit
the matched comparison if the proposer or verifier cost changes materially.

### Archived four-position recurrence comparison

Four ABBA cycles in `mtp4.json` under `delta4` compare the grouped
four-position verifier (`op9`) with `delta16` on all 30 recurrent layers.
The two lists use the same 1,625 commands per full block, KV16, three real
MTP proposals, buffered input and cache repair. Only the recurrent kernel
binding changes. The original depth, lookup and perfect-proposal studies
keep the 128-lane control. Report eight whole-trial rates per arm and the
queue time for full blocks separately from any serial tail.

The fourth state write wraps to the starting slot after its previous
contents have been loaded. Since the first input always commits, no
rejected suffix can require the overwritten snapshot. Each timed trial
must reproduce all proposals and winners from the original four-position
MTP replay, including discarded predictions. Separate replays also check
the committed hidden vectors and final state against serial KV16.

### Three-position verification costs

All three-position MTP arms now use delta16. It maps each 128-element
recurrent state row to 16 lanes with eight register values each, preserving
the original reduction tree and all four rollback slots. The slower
wide3 experiment has been removed. The single-token wide66 is unchanged.

The B3 baseline uses dense3 on 415 U27_1 products, router3 on 80 FP32
and FP16 router projections, and delta16 on 30 recurrent updates. Use
a four-arm Williams square and its reverse for eight trials per arm.

| Arm | Dense projections | Dispatches |
| --- | --- | --- |
| base | dense3 with sparse expert groups | 1,625 |
| delta_mixer | fixed B3 recurrence and mixer block loads, lists 66 and 67 | 1,625 minus shared transforms |
| qkv_quad | signed planar QKV control, lists 54 and 55 | 1,625 minus shared transforms |
| mixer_reads | block activation loads for mixer up only, lists 64 and 65 | 1,625 minus shared transforms |

Compare mixer_reads against qkv_quad, then delta_mixer against
mixer_reads. All compact arms use quad draft ingress, identical signed
planar weights and the same FP32 accumulation order. Only delta_mixer
uses the fixed three-position delta16 recurrence. Each SIMD16 subgroup
in the mixer candidates reads three 128-float activation blocks with
intel_sub_group_block_read8. For each position, component j of lane i
reads column 128*b + 16*j + i. Relative to qkv_quad, mixer_reads changes
81 dispatch bindings per full block and delta_mixer changes 111 (81
mixer plus 30 recurrence). The target-only traces exclude draft savings.
The sparse base supplies reference routes and predictions. Lists 60-63
remain available for the earlier isolated recurrence and QKV read trials.
This panel does not measure a full factorial interaction: the isolated
recurrence was measured in the preceding campaign.

In the preceding study, selective4 beat siblings across all eight paired
TG64 trials. Its QKV stage took 9.51 vs 9.31 ms in a single replay per
arm. Earlier comparisons of those QKV layouts showed the opposite sign.
A replay contains multiple blocks along one continuation. Their timings
may share clock or memory conditions. Repeat the compact profiles in
reverse order to check whether the difference persists.

In an earlier comparison, specializing both QKV and mixer up increased
the median full verification time from 71.61 to 72.20 ms, losing seven of
eight TG64 trials. The active comparison excludes those fixed kernels.
Archived lists 46 and 47 use the same weights,
transforms and dispatch grids as lists 44 and 45. They specialize the
30 recurrent QKV projections (2,048 inputs and 12,288 outputs) and
81 mixer up projections (256 inputs and 8,192 outputs). Both shapes
have an even row count and an even number of 128-column blocks. Compile
the plane offsets and input strides as constants and unroll two blocks
at a time. Keep the scale FMA sequence and all six FP32 accumulators
in the original order. The other 12 tiled products use tile3_planes.

Adjacent projections of a common input can consume one signed Hadamard
transform when their block size,
sign pointer, input range, shape and output allocation all agree.
Keep the last transform buffer and redirect only the matrix inputs.
The projection outputs and the surviving transform cover all previous
temporaries. The source and sign vector must stay outside that area.

The scheduler can remove up to 40 shared expert transforms, 30 recurrent
transforms, 20 attention transforms and one PLE transform. Unmatched
commands keep their original order. The receipt checks the actual count
against the full-block dispatch budget and the separate timestamped
replay. A count of zero means the pass left the graph unchanged.

The tile3 kernel maps two SIMD16 subgroups to four rows in a 32-lane
workgroup. Each subgroup applies one load of the three input activations
to two consecutive rows. It updates six independent MAD chains and keeps
the original FP32 order of weights, scales and reductions for each row.
An odd final row in tile3 uses the dense3 row function. The 123 large products
have 256 or 2,048 input columns and at least 8,192 output rows. This mapping
halves logical activation requests on complete pairs. The change in
physical memory traffic depends on cache behavior.

The archived `siblings` and `fused3` arms use the same paired experts.
Their transforms, dense input loads and weight encodings differ. The
signed layout precomputes centered U27
digits in the range −13 through 13 and stores eight consecutive signed
five-bit fields per lane. The first six fit in the low word, the seventh
spans the word and the high byte, and the eighth occupies the remaining
five bits. This replaces the separate high-bit lookup and subtraction
for each digit. Scales and total bytes per projection are unchanged.

Each signed tiled matrix uses three contiguous planes. For N
blocks the first 64N bytes store low words, the next 16N bytes store
high bytes, and the final 2N bytes store binary16 scales. Every SIMD16
low-word load starts at a 64-byte boundary. An unpaired final row
reuses its own addresses and stores only its three live outputs.
All signed projections share a cache regardless of recording order.

For the QKV comparison both encodings remain resident. The extra copy for
81 mixer up matrices (108,822,528 bytes) and 30 QKV matrices (483,655,680
bytes) occupies 592,478,208 bytes, recorded as `signed_bytes`.
It is built once during command list preparation and shared with the
timestamped replay. This allocation is separate from the logical bytes
read by a single verification block. The throughput clock excludes setup
for every arm. The draft, serial tail, correction study, expert weights
and router projections keep their original layouts.

The compact variants scan the 24 candidate slots into a dense prefix
of membership words. The low byte holds the original leader slot.
A fixed grid has 512 gate/up rows or 2,048 down rows and twelve Z
groups. Each group checks ranks Z and Z+12 independently. Zero entries
skip only their own rank. This halves the expert workgroup count and
preserves the number of live dot products. Command counts stay fixed.

In the earlier eight-arm experiment the down2 arm used lists 25 and 29. Only the down projections change
relative to both. Each SIMD16 subgroup loads one 512-element activation
per member, then accumulates two adjacent P5 rows with independent scales
and reductions. X drops from 2,048 to 1,024 while Z stays at 12. This
halves logical down activation reads. The packed weights, live outputs
and 512 gate/up rows are unchanged. The archived tile arm used sparse
descriptors. All current B3 variants except base use compact descriptors.

Archived lists 48 and 49 keep the same signed weights, shared transforms and
projection kernels as 46 and 47 except for the 40 expert down calls.
Each SIMD16 subgroup in reuse_down4 consumes one activation tile for
four adjacent P5 rows. The two pairs use offsets (0, 1) and (2, 3) with
their own scales and reductions. The grid changes from 1,024 to 512 X
groups per rank. A block has 40 layers with three tokens and eight slots
each. For the down stage this reduces logical activation reads from
2,013,265,920 to 1,006,632,960 bytes. Neither figure measures DRAM traffic.
Keep all 24 routes, including followers sharing one expert, and check
the folded descriptors against the sparse replay.

The gu2 kernel in all three compact variants reads one activation for
two gate and two up coefficients.
Each output retains its own scale, accumulator and SIMD16 reduction. Both
tiers keep the packed row layout. The X grid drops from 512 to 256.
The tile3_block kernel uses three subgroup block reads of eight words per lane
for each full tile of 128 inputs across three positions. The number of
logical activation bytes stays constant. The final odd row uses dense3.
Measure any benefit using the stage clocks and the end-to-end trials.

Before the MTP study the worker runs a known three-token prefix on
all four timed and all four timestamped B3 lists. Require matching greedy
winners and bitwise agreement across all three hidden rows. Reset the
engine before each replay or trial. No timed trial uses these test inputs
as proposals.

Each arm has eight timed continuations with two MTP proposals, followed
by a separate correctness replay. Compare every proposed token, winner
and accepted prefix with the depth study, including the discarded suffix.
After all timing and state checks, replay the same real proposal blocks
on four separately recorded lists with device timestamps. Record the base
once, then delta_mixer, qkv_quad and mixer_reads in `profiles`. Repeat the
three compact lists in reverse order in `mirror_profiles`, resetting each
list and its state first. The supervisor checks timestamps, dispatches,
cursors, routing digests and every winner in both passes. It reports the
second pass separately under `triple.profiles.mirror`. Report stage times
for full blocks only. The eight throughput trials per arm include draft
generation, cache repair and any serial tail, with no timestamp writes.

The parallelism study fills each packed input directly in the existing
Level Zero shared allocation with positional file reads. The worker
borrows views only between synchronous submissions. It writes one
1,280-byte embedding for the draft engine and up to three 3,456-byte
token and PLE frames for the target. This eliminates input staging in
Python and the final frame copy. Residual transfers, file reads and
driver synchronization still cost time. No DRM command buffers are
constructed by the application. Previous receipts can include `memory_trials`.
Both arms in that study selected the same direct input buffers through
the same list number. Exclude its ratio from staging speedup claims.

The base profile records selected expert IDs and membership words for
all 40 layers. For every block the supervisor checks the other profiles
against a digest reconstructed from these records, including zero-filled
tails on compact variants. It counts packed
matrix bytes once per unique expert per layer plus the resident dense
matrices. This estimate excludes activation traffic, cache effects and
the drafter. Only hardware counters can establish actual DRAM traffic.
The render node driver comes from its PCI driver symlink when available.

## Locating FP16 decode costs

The Intel session keeps the original throughput results and adds a nested
bottleneck receipt. All four alternatives share a single resident model,
the FP16 caches and FP32 projection inputs. Run four balanced blocks on the
same seed and 64 fixed inputs. The current arm uses the production schedule.
The shared arm restores 120 original mat66 shared-expert products, the mixer
arm restores 81 mat66 channel-mixer up products, and the both arm restores
all 201. Keep the optimized SSM and mixer down kernels throughout. Every
trial must match all 65 predictions from the existing fixed FP16 control.
The four alternatives are diagnostic and do not change the default path.

Each full replay has an independent command list with device timestamps.
The 64 samples per arm include synchronization and timestamp overhead.
Do not add medians to infer wall time. For stage shares, divide the sum of
stage ticks by all device ticks over the same prefix. The queue interval
includes submission and waiting. Its complement covers host work outside
that call. The launch control uses 1,585 tiny dependent marker kernels and
the same barrier count. It measures the cost of a minimal list in isolation.
Do not subtract this synthetic control from end-to-end timings.

Six separate working-set probes run after decode. Hold the vector, row
shape, launch count and barriers fixed. Use one real layer repeatedly or
cycle through distinct layers. Cross both patterns with mat66 and the
specialized kernel. Each projection has its own output range. Check that
all results are finite, that the repeated matrix matches its last distinct
occurrence, and record bitwise equality between implementations. A speed
difference indicates sensitivity to weight reuse. Cache residency is not
guaranteed, and these timings are not token rates.

If permitted by Linux, read aggregate data_read and data_write events on
both free-running IMCs for a one-second idle interval and a separate
64-step control. They include the entire system. Preserve raw counters and
their advertised scales. A missing, denied or multiplexed event disables
the estimate. No change to host permissions or configuration is needed.

## U27_1 projection experiment

This is a single GPU kernel experiment, not a decoder. The test uses all 207,360
physical rows of the pinned Qwen4 low vocabulary shard, one fixed nonzero
2048-element FP32 input, and no shortlist. It does not apply the inverse token
permutation, run the high shard, generate text or use the NPU.

Both entry points have the same row mapping, lossless packing, activation,
FP32 accumulation and SIMD16 subgroup reduction. The source 80-byte U27_1
block becomes 64 bytes of low nibbles, 16 bytes of high bits and a 4-byte
scale widened exactly from binary16. Each lane reads columns spaced 16
elements apart. Only the multiply-add chain changes. The control uses the
compiler's fma and the other arm spells out Intel vISA mad. The compiler
still generates the physical EU instructions and allocates registers.
The two arms may compile to equivalent machine code.

The hosted workflow builds a device-specific, IR-free zebin for 8086:7d51
PCI revision 3 using Intel's offline compiler. It checks the embedded product
configuration against ARL-H B0 (IP 12.74.4) before embedding the binary in a C11
Linux executable. Level Zero loads the native module and handles memory,
submission and timestamps. There is no OpenCL runtime call, Vulkan, CUDA,
llama.cpp or CPU fallback. The private controller checks the master revision,
build and artifact digests before running the experiment on the ThinkPad.

After one warmup per arm the launcher measures five ABBA cycles. Each sample
covers one projection. Global kernel clock ticks and the synchronous launch
wall clock are distinct. Preparation, readback checks, file I/O and warmups
are excluded. Each launch must reproduce its warmup output. The supervisor
requires bitwise parity across all rows and checks 128 evenly spaced rows
against a scalar CPU projection before publishing medians. A speed ratio
applies only to this projection and must not be reported as a token rate.

Offline packing, measurement and parity checks:

    python3 -m unittest discover -s tests -p 'test_intel*.py'

## Memory probe

`cold.c` is a standalone program that times the mixer and expert kernels with
synthetic weights. It needs no model files. It compares separate allocations
with one 2 MiB aligned pool, in shared and in device memory. Each case runs on
distinct matrices and on a set that fits in the 8 MiB cache. The results show
whether the allocation causes the slow first read of small matrices, and how
much of the expert time is arithmetic.

It allocates about 2.0 GB, writes JSON to standard output and exits with an
error if an output is missing or differs between allocations. The synthetic
sets are smaller than the real model, so the times are not decode throughput.

Three more cases project 48 positions through eight 2048 by 2048 U27_1
matrices: `wide_b3` runs `dense3` in sixteen windows of three positions,
`wide_w8` and `wide_w16` run the wide prompt kernels once per matrix. All
three must write the same bits. Each list holds 1.61e9 multiply-adds and
21.5 MB of distinct weights, or 2.7 MB in the cached case, so the cached
times give the arithmetic rate of each kernel with the weights out of the way.

Two further cases, `wide_r2w8` and `wide_r2w12`, run `dense_r2w8` and
`dense_r2w12` over the same matrices and positions, with 1,024 row groups
and 6 or 4 Z groups per launch. They are appended after `wide_w16` with the
same fields and must write the same bits as the other three. The fields and
the order of the earlier cases do not change.

## Overlapped feed-forward schedule

In each layer, the shared expert and the routed experts read the same hidden
vector and meet only in the final reduction. `overlap.rs` reorders the lowered
B3 program so that both branches run together, with 9 barriers per layer
instead of 17. Two opt-in lists use it:

- `overlap` gives every input transform its own buffer.
- `overlap_once` also shares transforms that apply the same block size and
  signs to the same input.

The default schedule reuses one scratch address for all transforms, so
reordering it directly would corrupt data. The recorder therefore checks the
arena spans of every command that skips a barrier. It stops if the command
depends on anything launched since the last one.

## Block loads for matrices with few rows

The mixer down projection has 260 rows and the router 256, so one SIMD16
subgroup per row runs about two threads per execution unit, and a thread
that waits for a load leaves its unit idle. The opt-in `narrow_block` list
is the `overlap` list with two other kernels. Grids, weights, buffers and
barriers stay the same:

- `dense3_block` replaces `dense3` for mixer down and for the shared gate
  and up. It reads the activations and the packed codes with subgroup block
  reads, and loads the codes and scales of the next block pair before the
  arithmetic of the current pair.
- `router3_block` replaces `router3` for the binary16 router. One block
  read supplies the 128 weights of a block, two blocks ahead of their use.

Both keep every multiply-add, scale and reduction in the order of their
control, so the outputs are bitwise identical. `tests/test_intel_narrow.py`
checks that on the CPU. No device has run these kernels yet, so there is no
timing. The hosted build prints the load messages of all four kernels. A
gain needs fewer gathers than the control in the inner loop and no spills.

### One subgroup per position for mixer down

Mixer down is the only one of these projections that launches alone: the
router and the shared gate and up already overlap each other and fill the
hardware threads. The three positions of a row are separate outputs with
separate sums, so they can run in different threads without any exchange
of values. The opt-in `narrow_split` list is the `narrow_block` list with
`dense3_split` on the 81 mixer down projections. Its grid has three Z
layers, one per position, so 780 subgroups run instead of 260. Each one
reads one input vector and repeats, for its position, the multiply-adds,
scale order and reduction of `dense3`. The outputs are bitwise identical,
and `tests/test_intel_narrow.py` also checks that seven injected faults
are caught.

The cost is that every subgroup unpacks the row again, so a launch
requests each weight three times and decodes it three times. The kernel
can only win if the 260 threads of the control leave execution units idle
while they wait for loads. No device has run it. A split of a row by
column blocks is not implemented: the scales must be applied in block
order by one thread, and handing it the block sums of the other threads
moves more bytes through shared local memory than the row has weights.

## Wide prompt projections

A prompt window reads every dense matrix once for three positions.
`dense_w8` and `dense_w16` are the first kernels for wider windows. The
opt-in wide prompt list below used them until `dense_r2w8` replaced both.
They remain as the controls of the memory probe.

One SIMD16 subgroup owns one U27_1 row for 8 or 16 consecutive positions.
X and Y select the row as in `dense3`, and Z selects the group of positions,
so a window of `p[4]` positions needs `p[4]/8` or `p[4]/16` Z groups. The
window must be a multiple of that count, at most 256. The codes of a block
are decoded once and the codes of the next block are loaded before the
arithmetic. Each position reads its 128 activations with one subgroup block
read and keeps its own accumulator.

For every position the multiply, the seven multiply-adds, the scale and the
reduction follow the order of `mat66`, the serial projection. The result of
a position therefore does not depend on the window width or on its place in
the window. `tests/test_intel_wide.py` compares both kernels on the CPU with
the serial projection, `dense3` and `triple`, checks wrong shapes and runs
them between inaccessible pages. The hosted build
compiles both for the target GPU with 128 registers and no spill. No device
has run them, so the timing is unknown. The memory probe times them against
`dense3`.

### Two rows per subgroup

The probe of run 53272001099 gives `dense_w16` 2.82 to 2.85 ms and
`dense_w8` 2.78 to 2.80 ms for 1.61e9 multiply-adds, with cached and
distinct weights alike. That is 0.57e12 multiply-adds per second, about
30 % of 1,024 FP32 lanes at 1.9 GHz. `dense_w8` decodes every weight twice
as often per multiply-add as `dense_w16` and is not slower, so decoding and
arithmetic do not set the time. What both share is one eight-word
activation read per eight multiply-adds of a subgroup: 6.4 GB per list, or
about 150 bytes per cycle and Xe-core. The 48 input vectors take 393 KB,
and Intel documents 160 KB of L1 cache per Xe-core for this GPU family.
Whether the reads are bound by their count, by their bytes or by L1 misses
is not known.

`dense_r2w8` and `dense_r2w12` (GUI-248) test this. One SIMD16 subgroup owns
two adjacent rows for 8 or 12 consecutive positions. X and Y select the row
pair, so a launch needs half of the row groups, rounded up, and Z selects
the positions as before. Each activation read feeds both rows, which halves
the reads per multiply-add, and each weight is still decoded once for all
positions of the subgroup. The weight layout, the parameters and the guard
are those of `dense_w8`. The two chains of a position advance together, and
each keeps the multiply, the seven multiply-adds, the scale and the
reduction of `mat66`. With an odd row count the last subgroup computes its
row twice and stores it once.

A subgroup holds `2*count` sums, 16 decoded weights, 8 activation words, 2
partial sums and 4 code words of the next block as SIMD16 values of two
registers each: 92 registers for 8 positions and 108 for 12, before
addresses and counters, of 128. Three rows or 16 positions for two rows do
not fit. The hosted build prints the register count, any spill and the
instruction, MAD and load counts of all four wide kernels. A kernel that
spills is not a candidate.

`tests/test_intel_wide.py` compares both kernels with the serial
projection, `dense3`, `dense_w8` and `dense_w16`, bit for bit, for the
shapes of the wide list, odd row counts, one row and overflowing sums. It
checks wrong shapes, the load counts and reads between inaccessible pages,
and that eight injected faults are caught. No list selects the kernels and
no device has run them. Limits set before the probe run, for the median of
the cached case of one list (1.61e9 multiply-adds), against 2.8 ms today:

- at most 2.1 ms for either kernel: the reads do set the time. Continue
  with a selection in the wide list and with the same change for the
  routed experts.
- 2.5 ms or more for both: the reads do not set the time. Remove both.
- in between: keep the kernels only if a timed prompt gains with them.

By instruction count alone, with free reads, the estimate is 1.5 to 1.7 ms:
decoding two rows costs as many instructions as six positions of
multiply-adds. It is an estimate, not a measurement.

The probe of run 53281328441 measured, per list of 1.61e9 multiply-adds:

| Kernel | Cached weights, ms | Distinct weights, ms |
| --- | --- | --- |
| `dense_w16` | 2.81 to 2.92, both cases | |
| `dense_w8` | 2.83 to 2.96, both cases | |
| `dense_r2w8` | 2.06 to 2.14 | 2.12 to 2.22 |
| `dense_r2w12` | 1.91 to 1.96 | 1.97 to 2.05 |

Both meet the first limit, so the reads were part of the bound, but the
gain is 26 and 33 %, less than the estimate, and the two-row kernels are
the first whose time depends on the weights. The wide list now uses
`dense_r2w8` for every dense U27_1 matrix: half of the row groups, rounded
up, and two Z groups of 8 positions. That includes the matrices of at most
512 rows, which ran `dense_w8` in two Z groups. Mixer down, with 260 rows,
now starts 260 subgroups instead of 520 for about 1,000 hardware threads.
The probe has 2,048 rows and does not cover that case, so only a timed
prompt and the `dense` share of the profile below can tell whether those
matrices gain. `dense_r2w12` needs a window that is a multiple of 12.

## Wide prompt experts

`expert_items`, `wide_gu` and `wide_down` are the routed experts of a window
wider than four positions. Only the opt-in wide prompt list below uses them,
and no device has run them.

`expert_items` groups the `8*batch` slots of one layer, sixteen lanes per
group. A slot leads an item if the number of earlier slots with its expert is
a multiple of eight. Its four words then hold up to eight one-based slot
numbers of that expert, sixteen bits each, in ascending order and zero
padded. Every other slot gets zeros. An expert that serves more than eight
positions therefore has several items, and each one decodes the weights again.

`wide_gu` takes the parameters and buffers of `reuse_gu`, and `wide_down`
those of `reuse_down`, with 1 to 256 positions in `p[4]`, the tag 2 in
`p[20]` and the items in place of the membership words. X and Y select the
row. A group with Z index z visits the slots z, z+G, z+2G and so on, where G
is the number of Z groups of the launch, so the recorder chooses G freely and
the grid does not depend on the routing. A kernel rejects an item unless its
first member is the visited slot, the members belong to later positions in
ascending order and all of them select the expert of the leader.

One SIMD16 subgroup owns one row of one expert for all members of an item.
It loads the codes of a block with block reads of sixteen bytes, one block
ahead, and decodes each weight once. All members advance together through
the eight multiply-adds of a block, and each reads its sixteen activations
per step with one block read. Every member keeps the multiply, multiply-add,
scale and reduction order of `route_gu` and `mat64` and stores at the address
of its own slot, so the reduction over the slots is unchanged. The code exists
for 1, 2, 4 and 8 members: an item of three runs the code for four, and five
to seven the code for eight, with the spare chains repeating the leader and
storing nothing.

`tests/test_intel_expert_wide.py` compares the kernels on the CPU with the
serial projections for windows of 1 to 64 positions, with every item size,
experts split into several items, both tiers, overflowing sums and several
values of G. It also checks the items against an independent grouping,
malformed items, wrong shapes, load counts, and runs between inaccessible
pages. The hosted build reports the load messages and registers of both
projection kernels.

The only routes of consecutive positions on record are the 64 positions of
one greedy continuation in `reuse4.json`, which repeats a phrase. A layer
there uses 16 distinct experts in a window of 3 (of 24 slots), 29 in 8,
45 in 16, 65 in 32 and 95 in 64, which makes 48, 76 and 125 items for 16, 32
and 64 positions. These counts are a single sample, not a property of prompts.

## Wide prompt list

A prompt is read in windows of three positions, 51 to 58 ms each. The
opt-in wide list (`WIDE16` in `target.c`) reads 16 positions in one window.
It is headless: the decoder layers up to the last injection, without the
output head. `Session::generate` uses it only after `Session::record_wide`
and with `Session::wide` set, on the `narrow_block` arm, for every full
window of 16 that leaves at least one prompt position. The rest of the
prompt, at most 16 positions, and the window with the first prediction stay
on today's lists, so the tokens and the draft rows do not change. No
default or existing list selects it. Only the milestone benchmark runs it.

`Target::load_wide` records a third program for 16 positions. It shares
every constant, state and position row with the other programs, which keep
their offsets. Its 16 hidden and n-gram rows follow the last constant. Its
scratch holds 16 positions of a layer. With the shapes of the checkpoint
the recorder takes 856,400 floats of scratch for it, against 801,792 for
the output head of three positions today, and 163,840 floats of rows. That
leaves 1.72 million floats of the arena free at 1,256 positions. The shapes
are those of the test fixtures, without basis transforms or tiered experts.
The model was not loaded here. The loader fails with a message naming the
list if the arena has no room. `Target::schedule` lowers it for 16 positions, and
`bs_record_wide` records it with one barrier before every launch:

| Operation | Window of 16 |
| --- | --- |
| `embed`, `op0` to `op7`, `op10` | same kernel, one Y group per position |
| dense U27_1 | `dense_r2w8`: two rows per subgroup, half of the row groups and two Z groups of 8 positions; `dense_w8`, one row per subgroup, for at most 512 rows |
| router, FP32 and binary16 | new `router_wide`, one Z group per position |
| routed experts | `expert_items`, `wide_gu`, `wide_down`, 32 Z groups |
| `op8` history | same kernel, 16 steps: a step only reads rows that no later step has replaced |
| `op9` memory | new `delta16_wide`: `delta16` with up to 16 steps through the four slots |
| `op11`, `op13`, `op14` | same kernel: a position reads the rows that earlier positions of its window wrote |
| `op12` attention | `attention_scores_wide`, a barrier, `attention_values_wide`: the kernels of the attention list for 16 positions |
| frames | 16 frames of 3,456 bytes fit the shared input buffer of 99,584 bytes |
| commit | `bs_prefill_wide` commits 16 rows and returns 16 hidden states for the draft rows |

`delta16_wide` rotates through the four rollback slots, so they end with the
last four states, as after narrower windows. The draft still gets one row
per prompt position from the returned states. Mixer up reads the original
weights, because its pooled copy is in the signed layout of the B3 lists.

The two attention kernels share their code with `attention_scores` and
`attention_values`, whose limit of three positions and scratch layout are
constants of each kernel, so list 92 keeps its kernels. A wide window keeps
48 rows of scores per position as well: 768 rows of 2,048 floats, 6 MiB
outside the arena. `tests/test_intel_attention.py` compares both kernels
with `op12` for every position of a window, bit for bit, in both cache
layouts, from the first window to the last one of the context, with the
scratch and the arena ending at inaccessible pages.

`tests/test_intel_window.py` runs the operations that keep state on the CPU:
the recurrent history and memory, the attention caches and the PLE rows. One
window of 16 must leave the same bits as the same positions in windows of
three and one, in the outputs of every position and in the state, from four
different cursors, and two injected faults must be caught.
`tests/test_intel_router.py` compares `router_wide` with the serial
projection and `router3`. `tests/wide_record.c` records the list with driver
stubs and runs its windows on a stub queue. No test runs a whole window of
40 layers on the CPU: the stateless operations are covered only by their
own kernel tests.

The milestone benchmark loads the target with `Target::load_wide` and
records the list before any timing. Each of its three trials then reads the
prompt once more on this list, after the control and in the second trial
before it. The first token, the 256 tokens and every block must equal those
of the control. Each trial adds one line, `wide trial=... position=...`,
with the wait for the first token, the queue time of the prefill and the
speed. The other lines do not change: the memory record keeps its number of
samples, and a wide run lowers the sample before it if it used more.

### Draft rows of a window in one submission

Every prompt position also primes one row of the draft cache: a row gather
and the 12-command prime list of the draft, submitted and awaited alone.
Run 53276693850 measures 1.09 to 1.10 s of `draft_ns` for 997 rows, 1.1 ms
per position, on the wide list as on the others.

A primed row depends on three inputs only: the token row of the next prompt
token, the verified state of its position and the position. The prime
commands normalize both, project them and append one key and one value row
at that position. They read no other row and no state of an earlier
prime, and with a zero update `mtp_pair` writes nothing that persists. The
rows of a window are therefore independent, and only the shared input
buffers force one submission each.

`Session::rows` (GUI-248), off by default and used only with `Session::wide`,
primes the 16 rows of a wide window with one submission.
`bs_mtp_record_rows` records one more draft list, which repeats the
launches of the prime list 16 times with the same kernels, parameters and
weights. The token rows and states of the window are staged in their own
buffers. Before the commands of each row the new kernel `mtp_stage` copies
that row's state to the place where `bs_mtp_step` uploads it and writes its
position and a zero update, and `mtp_pair` reads that row's token row.
`bs_mtp_prime_rows` fills the buffers and submits the list. Afterwards the
cursor, the token row in the frame buffer and the arena are as after 16
calls of `bs_mtp_step`, so the rows, and a chat that continues, do not
change. Rows outside a wide window, the seed and the tail keep today's path.

The rows are query-free. Run 53290460363 has 0.895 ms per row, and 0.352 ms
of it is command 8, the query projection (8,192 rows of 2,048 weights). A
prime ends at command 11 and never attends, so nothing uses its queries.
Where `mtp_prime_layout` holds, the condition of the query-free prime
list, the rows list omits command 8 and gives command 11 to `mtp_kv_prime`,
which runs the two KV groups of `op11` with the same code. Every row then
has 11 launches, and its keys and values are the same bits. Two scratch
spans now keep older floats: the 8,192 query outputs of command 8 and
the 4,096 rotated queries of command 11. Only command 12 reads them, and
only in a full draft step, after commands 8 and 11 of that step have
written both; `mtp_prime_layout` requires that they meet no input of the
key and value projections, no norm gain, cache, hidden row or winner.
Otherwise the list keeps the query. `draft.rs` checks the readers of both
spans in the program, and `tests/test_intel_kv.py` the kernel against `op11`.

Commands 1 and 4 take 0.158 and 0.169 ms a row for 33.5e6 and 2.1e6
multiply-adds. They are the ingress (`mat8_quad`, 2,048 rows of 4,096
weights for four lanes) and the attention mixer down (`mat8`, 260 rows of
8,192). The Q8 kernels gather one byte and one activation per lane for
every 16 columns, and every command of the prime fits about 0.3 us per such
step and subgroup, times the waves of 1,024 threads: command 1 has 256
steps in two waves, command 4 has 512 steps and leaves 764 threads idle
(derived from the ticks of one run). A prime lowered for 16 rows would
fill them: about 43 us a row for command 4 and half of the 46 us of the
key and value projections, but nothing for command 1, which is full.
It is not written: `mat8` takes one or two positions, so it needs a
draft program lowered for 16 rows, 16 sets of scratch, and a Q8 kernel
over positions with its CPU test. The estimate is 0.2 ms a row.

The arithmetic and the launches of a row are unchanged, and each row gains
one launch, so this saves only the 15 submissions and waits of a window
and their host work. The shapes of the prime give 57e6 multiply-adds per
row, about 0.1 ms at the measured dense rate (derived). How the remaining
1.0 ms divides between the 11 launches with their barriers and the
submission is not measured. The gain is a guess: 0.2 to 0.5 ms per
position. If the launches dominate, it is near zero, and the next step is
a prime program lowered for 16 rows, with one launch per command. Priming
the rows after the first token would only move their cost to the decode
clock, which needs them before its first block.

`tests/mtp_host.c` records the list with driver stubs and checks every
launch, the staged inputs and the engine state after a window.
`tests/test_intel_mtp_kernel.py` runs `mtp_stage` on the CPU, and
`b3_tests.rs` checks that a prompt and a chat make the same draft calls in
the same order with and without it. The milestone benchmark reads the long
prompt three more times on the wide list with batched rows, after all other
trials. Each adds one line, `rows trial=... prefill_wall_ns=...
prefill_queue_ns=... draft_ns=... prefill_tok_s=...`, with the fields of
the `prefill` line. The tokens and every block must equal those of the
control, which also compares the proposals that read the rows. Compare
`draft_ns` with that of the `prefill` lines. No other line changes.

### Profile of a wide window

Run 53276693850 reads the long prompt at 9.7 ms of queue time per position
on this list, 1 to 2 ms more than the budget below explains, and no part
inside the queue is measured. `bs_record_wide` therefore records a twin of
the list (GUI-248) with the same launches and a global GPU timestamp
before every command and after the last one. No timed run submits it.
`Session::profile_wide` reads a prompt once with every wide window on the
twin and sums the ticks between consecutive timestamps by the class of
the command that follows the first of them:

| Class | Commands |
| --- | --- |
| `dense` | `dense_r2w8`, `dense_w8` |
| `router` | `router_wide` |
| `experts` | `expert_items`, `wide_gu`, `wide_down` |
| `attention` | `op11`, and the two launches in the place of `op12` |
| `state` | `op8`, `delta16_wide`, `op13`, `op14` |
| `small` | `embed` and every other operation |

The windows compute and commit the same rows, so the pass returns the
first token of an ordinary one. The milestone benchmark runs it last, after
every trial, and checks that token. It adds one line, `wide_profile
windows=... positions=... queue_ns=...`, followed by `<class>_ticks=...`
and `<class>_launches=...` for the six classes. `queue_ns` is the queue
time of the profiled windows only, the ticks are sums over all of them in
the unit of the GPU timestamp, and the launches are those of one window.
No other line changes, and the memory record keeps its samples.

Read the ticks as shares of their sum, not as times of the timed list.
A timestamp is written when the commands before it have finished, so the
twin has two barriers per command in the place of one and a store between
them. Each interval thus holds one command with its launch and wait, and
a class of many short launches looks larger than it is in the timed list.
`queue_ns` per position against the 9.7 ms of the `wide` lines shows how
much the timestamps add. Time outside the GPU, before the first timestamp
and after the last, is in `queue_ns` but in no class. The counters wrap at
the width the device reports, which the sums take into account.
`tests/wide_record.c` checks the twin, the classes and the sums with driver
stubs. No device has run it.

### Shapes of a wide window and the draft rows

Run 53285117473 puts 4.07 ms per position in the `dense` class and 3.76 ms
in `experts`, and neither says which launches cost it. The twin of the
wide list therefore also sums its ticks by a finer class, printed as one
more line, `wide_shapes arm=... windows=... queue_ns=...` with `<class>_ticks=...` and
`<class>_launches=...`. The `wide_profile` line does not change.

| Class | Commands |
| --- | --- |
| `qkv` | 2,048 by 12,288 |
| `mixer_down`, `mixer_up` | 8,192 by 260 or 256, and 256 by 8,192 |
| `ssm` | 4,096 by 2,048 |
| `shared` | the 2,048 by 512 and 512 by 2,048 projections between the routed down of a layer and its reduction |
| `attention` | the other 2,048 by 8,192 and 2,048 by 512 projections |
| `rest` | every other U27_1 projection |
| `router` | `router_wide` |
| `items`, `expert_gu`, `expert_down` | `expert_items`, `wide_gu`, `wide_down` |
| `op<N>` | every other command by its operation number, if the list launches it |

The batched draft rows cost about 0.9 ms per row in the same run, far
more than their arithmetic. `bs_mtp_record_rows` now also records a twin
of the rows list with a timestamp before every launch, and
`Session::profile_rows` reads the prompt once with every window of rows on
it. The line `rows_profile windows=... rows=... queue_ns=...
stage_ticks=... c0_ticks=... ... c11_ticks=...` holds the ticks of the
stage launch and of each of the twelve prime commands, summed over all
rows. Command 2 is folded into command 1 by the quad ingress and stays at
zero, and so does command 8 of query-free rows. Both passes run after every trial. `tests/wide_record.c` and
`tests/mtp_host.c` check the classes, the twin and the sums with driver
stubs. No device has run them.

### Dense kernel by shape

Run 53285117473 reads the prompt no faster with `dense_r2w8` than with
`dense_w16` (91.6 to 92.7 against 92.2 tok/s), although the probe has it
at 2.1 against 2.8 ms. The probe uses 2,048 rows of 2,048 weights. In the
list, 162 of the 412 dense launches are mixers. One hardware thread runs
one SIMD16 subgroup and the GPU has 1,024 threads, so the subgroups of a
launch at 16 positions say how much of it a shape can fill:

| Shape | `dense_r2w8` | `dense_w16` | `dense_w8` |
| --- | --- | --- | --- |
| mixer down, 260 rows | 260 | 260 | 520 |
| shared gate and up, attention K and V, 512 rows | 512 | 512 | 1,024 |
| every shape of 2,048 rows or more | at least 2,048 | at least 2,048 | at least 4,096 |

Mixer down has as few subgroups with two rows as it had before, so it did
not lose threads, but it leaves three quarters of them idle with either
kernel. Only `dense_w8` doubles them. Mixer up fills the threads with any
kernel, and each subgroup has only two blocks of weights for 4,096
multiply-adds, so its cost is the start of 8,192 subgroups and no kernel
here lowers it.

Run 53290460363 compared three arms of the list, which differed only in
the dense kernel and wrote the same bits. Medians of three prompt
readings, and ms per position on the twin:

| Dense kernels | tok/s | mixer down | QKV | mixer up | shared |
| --- | --- | --- | --- | --- | --- |
| `dense_r2w8` everywhere | 92.4 | 0.70 | 1.31 | 0.67 | 0.32 |
| `dense_w8` for at most 512 rows, `dense_r2w8` otherwise | 95.3 | 0.43 | 1.30 | 0.67 | 0.30 |
| `dense_w16` everywhere | 92.4 | 0.61 | 1.41 | 0.73 | 0.34 |

The wide list now records the second choice only, and the arms, their
trials and the `wide_arm` lines are gone. The `wide_shapes` line keeps its
format with `arm=1`. Eight-position verification does not change.

The list of a group of 128 positions keeps `dense_r2w8` for every shape.
`dense_w8` won where two rows per subgroup left threads idle, and a group
has 16 groups of positions: 2,080 subgroups for mixer down and 4,096 for
512 rows, so no shape leaves a thread idle. Where the threads were full
at 16 positions, `dense_r2w8` was 7 to 8 percent faster than `dense_w16`
for QKV and mixer up, and `dense_w8` reads every activation twice as often
per row. No run has compared them at 128 positions: the `layers_shapes`
line is the check.

A kernel for mixer up is not written. It would give one subgroup eight
rows for eight positions: the 16 activation words of a position are read
once for eight rows, and 1,024 subgroups of 32,768 multiply-adds replace
8,192 of 4,096. The sixteen code words of the rows and the eight
accumulators per row do not fit in 128 registers at once by estimate, so the rows
would run in two halves of four, each with the order of `mat66`.

### Prompt groups in layer-major order

At 16 positions a layer reads about 102 distinct routed experts, 263 MB
per position over the 40 layers, and that read alone takes 3.5 ms of the
3.76 ms that the experts cost (run 53285117473). Only more positions per
expert read can lower it. The opt-in group list (GUI-248) therefore sends
128 positions, eight windows, through layer 0, then layer 1, and so on.

**Data flow.** The group list is the program of the wide list lowered for
128 positions (`Target::load_layers`, `bs_record_group`). Every command of
a layer is launched once for the whole group, with the kernels of a window
and `dense_r2w8` for every dense projection:
the grid of a dense projection has 16 groups of eight positions in the
place of two, the router one Z group per position, the small operations
128 Y groups. `expert_items` groups the 1,024 slots of the layer, and
`wide_gu` and `wide_down` read an expert once for every eight positions
that select it: about 257 items per layer under uniform routing, where
eight windows have 816. The item format holds up to 2,048 slots, so no
expert kernel is new. Only two things differ from a window:

- `attention_scores_group` and `attention_values_group` are the code of the
  wide attention kernels with 128 score slots, on a scratch of their own.
- `delta16_wide` takes at most 16 steps, and after 16 steps its state is
  back in the rollback slot it started from. A recurrence therefore runs
  as eight launches of 16 steps on consecutive rows.

**What persists.** Nothing is kept per window: between the router and the
reduction of a layer the rows of all 128 positions stay in the scratch of
the group program, as those of 16 do today. The program has 128 hidden and
n-gram rows (1.31 M floats) and eight times the scratch of a window plus
a margin (about 6.9 M floats), all above the position rows of the arena,
so no offset of another program moves. With the attention scratch (12.6 M
floats), the items, parameters, frames and the host rows this is about
90 MB, against a peak of 16.2 GB in the long test.

**Order.** The state of a position depends on earlier positions in three
places, and each keeps its order. The history (`op8`) takes 128 steps in
one launch, in position order. The memory takes the eight launches above,
each behind a barrier. The K/V rows of all 128 positions are appended
before the scores launch, and position `t` reads only the rows up to its
own, as in a window. Everything else is computed per position from rows
of that position, by the same kernel and chain as in a window, and the
eight experts of a position are summed by the same reduction over its own
eight slots. So every float has the same operands in the same order, and
the rows are the same bits. `tests/test_intel_window.py` runs the history
and the memory of a group against eight windows, `tests/test_intel_attention.py`
the group attention against `op12`, and `tests/group_record.c` checks that
the list repeats the wide list command by command.

**Tail and chats.** A group is read while 128 positions and one more
follow. The rest of the prompt goes through windows of 16 and the B3
lists as before, so a prompt below 130 tokens never uses the list. Chats
keep windows of 16: `resume` ignores the option. The draft rows of a
group are primed in its eight windows, in the same order.

`Session::layers` is off by default. The milestone benchmark runs three
trials after everything else and prints `layers trial=... prefill_wall_ns=...
prefill_queue_ns=... draft_ns=... prefill_tok_s=...`, then one untimed pass
on the twin of the list: `layers_shapes groups=... positions=...
queue_ns=...` with the classes of `wide_shapes`, per group. No device has
run the list. The eight-position build does not record it.

### Profile of a decode block

Full verification takes about 60 ms of queue time for a block of three
positions (run 53282916932), and no part of it is measured on the list
that decode uses: the attention list with the narrow kernels. That list
joins sibling launches without a barrier, so a timestamp before every
command would change it. The recorder therefore gives the attention list
a twin (GUI-165) with the same launches and joins, where every barrier that
opens a level becomes a barrier, a global GPU timestamp and a barrier. A
level is what runs between two such barriers, and takes the class of its
heaviest launch:

| Class | Levels |
| --- | --- |
| `small` | transforms, selection, grouping, activations and every other operation |
| `state` | `op8`, the recurrence, `op13`, `op14` |
| `dense` | other U27_1 projections, such as the 4,096 by 2,048 ones and attention Q, K and V |
| `router` | the router and the scalar gate, with the shared gate and up of their level |
| `mixer` | mixer down and mixer up |
| `qkv` | the 2,048 by 12,288 projections |
| `attention` | `op11`, and the two launches in the place of `op12` |
| `expert_down` | the routed down projections |
| `expert_gu` | the routed gate and up, with the shared down of their level |
| `head` | everything after the last injection |

`Session::profile_block` decodes twice. The first pass runs the plain list
and only sums the queue time of its verified blocks of three. The second
runs those blocks on the twin and sums the ticks between consecutive
timestamps by class. Prompt windows and serial steps are never traced.
The milestone benchmark runs both after every trial and after the wide
profile, on the long prompt, and checks their tokens like those of any
trial. It adds the line `block_profile blocks=... queue_ns=...
plain_blocks=... plain_queue_ns=...`, followed by `<class>_ticks=...`,
`<class>_levels=...` and `<class>_launches=...` for the ten classes. The
levels and launches are those of one block. The two queue times per block
show what the timestamps add. Read the ticks as shares of their sum.

`bs_launch_cost` then measures the fixed cost that the shares cannot
separate. Two lists launch `dispatch_marker`, one thread that adds one to
a word of its own, as often as a block launches any kernel: one with the
barriers of the block at the same places, one with a single barrier at the
end. They alternate for eleven samples each after two warm-up rounds. The
line `launch_cost launches=... barriers=... barrier_list_ns=...
free_list_ns=...` holds the samples, then the median of each list per
launch. The second median is the cost of a launch, and the difference of
the medians over the barriers is the cost of a barrier. Both are lower
bounds for the decode list, whose launches bind more arguments and start
thousands of threads.

`tests/attention_record.c` checks with driver stubs that the attention
list is unchanged launch by launch, that the twin repeats it with one
timestamp per level, the classes, the sums and the control lists. No
device has run any of this.

### Decode time outside the verification (GUI-165)

Run 53292652264 decoded 256 tokens in 7,212 ms: 6,047 ms of block queue
time, 772 ms of draft wall time, and 393 ms that no line reported. The
decode wall time of the `best` line is the decode loop plus the time
between the first token and the end of the prompt loop. Inside a block it
holds, in order: the search for a copy, the draft steps or the row of a
copied block with their row gathers, the frame gathers, the verification
call, the checks of its winners, the primes of the accepted rows with
their row gathers, and the bookkeeping. Until now no line carried the
primes, the frame gathers, the host part of the verification call, the
single positions at the end or the time before the loop.

Each `best` line is now followed by `split trial=... decode_wall_ns=...
late_ns=... late_draft_ns=... steps=... draft_wall_ns=... full_steps=...
full_queue_ns=... row_primes=... row_queue_ns=... gather_ns=...
verify_wall_ns=... verify_queue_ns=... prime_wall_ns=... primes=...
prime_queue_ns=... remainder_ns=...`, from the same run. `late_ns`,
`draft_wall_ns`, `gather_ns`, `verify_wall_ns`, `prime_wall_ns` and
`remainder_ns` add up to `decode_wall_ns`. `late_draft_ns` lies inside
`late_ns`, the full steps and the rows of copied blocks inside
`draft_wall_ns`, and each other queue time inside the wall time before
it. The sums cover every step, also the single positions that
`block_queue_ns` leaves out. The split adds one clock reading per block
to the timed loop and stores one return value that was dropped.

`Session::profile_steps` then decodes once more with the options of the
best path, with every draft step of the decode on a twin of its list:
`bs_mtp_record_steps` records the full step and the prime again with a
global timestamp between two barriers before every launch, and
`bs_mtp_step_profile` selects the twins from the first decode position
on. The lines `draft_full steps=... wall_ns=... queue_ns=... c0_ticks=...`
to `c40_ticks` and `draft_prime steps=... wall_ns=... queue_ns=...
c0_ticks=...` to `c11_ticks` hold the steps, the host time of the code
around them, their queue time with the timestamps, and the ticks of each
draft command. `c2_ticks` is always zero, because the quad ingress folds
command 2 into command 1. The pass is timed by nothing and its tokens are
checked like those of a trial. `tests/mtp_host.c` checks the twins with
driver stubs. No device has run them.

#### Exact changes of the draft steps

Run 53299519507 put 0.36 ms of each single prime of 1.02 ms into command
8, the query projection, which no prime reads. `Session::kv_primes`, off
by default, runs those primes on `MTP_POOL_KV_PRIME`, the list without
command 8 that the batched rows already use under the same layout
condition: the accepted rows of a block and the row of a copied block.
Where the layout does not allow it the run keeps the pooled prime.

The full step spent 1.88 ms of 6.08 ms in command 12, the attention on
op12. `attention_scores` and `attention_values` of the long-context list
take the parameters and the caches of op12 and give its bits; the draft
passes the same layout check (256 wide, 16 heads on 2 KV heads, FP32
caches, one position, the same context limit). `Session::draft_attention`,
off by default, runs the full steps on `MTP_POOL_ATTENTION`: the pooled
step with those two launches in place of op12, on a scratch of 144 floats
per context position that the draft engine allocates on the first use.
The step gains one launch and one barrier.

Run 53311767816 compared both changes with the best path in the same run,
three trials each. Every block and every token stayed the same.

| Time in the 256-token answer | Trial 1 | Trial 2 | Trial 3 |
| --- | --- | --- | --- |
| primes, without the query | -35% | -38% | -32% |
| draft steps, attention kernels | -23% | -22% | -20% |
| whole decode, both | -3.0% | -2.1% | -3.0% |

So the best path of the long run, its chat included, uses both, and the
comparison is gone: the `best`, `split` and `best_chat` lines keep their
fields. The run stops if a change does not run in a `best` trial. Both
stay off by default in `Session`. After `draft_prime`, a second untimed pass
with both changes gives `draft_full_exact` and `draft_prime_exact` with
the same fields; the twin of the query-free prime has no command 8, so
its `c8_ticks` is zero, and `c12_ticks` of the full step holds both
attention launches.

No prompt has been timed on this list, so the numbers below are a budget,
not a result. Per position of a 1,000-token prompt, from run 53263507484,
the run of PR 219 and the memory probe of run 53272001099:

| Part | ms per position | Source |
| --- | --- | --- |
| attention | 0.3 to 1.3 | guess: `op12` costs 2.3 at a mean context of 500, and the estimate for the attention list below saves 3 to 6 of its 7 ms per window of three |
| draft rows and host | 1.0 | 20.2 s for the prompt minus 333 windows of 57.6 ms |
| routed experts | 3.4 | guess: 4.9 today, 45 instead of 85 distinct experts per 16 positions |
| dense projections | 3.5 | derived: the probe ran `dense_w16` at 2.8 to 2.9 ms per list of 8 matrices and 48 positions, `dense3` at 4.5 to 4.8 |
| launches, barriers, small operations | 0.5 | guess |

The table dates from the list with `dense_w16` and `dense_w8`. Run
53276693850 then measured 10.8 ms per position, 9.7 of them queue time.
With `dense_r2w8` the probe ratio of 2.1 to 2.85 ms would take 0.9 ms
from the dense row (derived, not timed on a prompt).

That is 8.7 to 9.7 ms per position, 103 to 115 tok/s, and about 3 % less with the seed
and the tail on today's lists. The draft rows and the host do not shrink
with the window. With `op12` in the place of the attention kernels it
would be 10.7 ms. The list
has a barrier before each of its about 1,600 launches, without the joined
levels of the `overlap` schedule, and the
Z grouping of the experts and of the narrow matrices is untuned.

## Prefetch of the next fixed matrix

The graph fixes the order of the mixer matrices. Mixer down reads 1.36 MB
in 260 rows and leaves memory bandwidth unused, and the mixer up matrix of
1,343,488 bytes is always the next projection. Mixer up cannot start
earlier, because it consumes the result of mixer down. Its weights can.

The opt-in `prefetch` list (91) is the `narrow_block` list with one more
launch beside each of the 81 mixer down projections, with no barrier
between them. `prefetch_lines` loads one byte of every 64-byte line of the
mixer up matrix in the pool, in 165 SIMD16 subgroups with eight loads per
lane. It adds the bytes and stores the sums in a private sink of 128 KiB,
so the compiler keeps the loads. It reads no activation and writes nothing
in the arena, so every result is bitwise identical by construction.
`tests/test_intel_prefetch.py` checks on the CPU that each line of the
matrix is loaded, that no load or store leaves its buffer, and that a
mixer pair gives the same arena with and without the prefetch.
`tests/prefetch_record.c` records the list with driver stubs: it is the
narrow list, with the same barriers, plus the 81 launches.

No device has run this list, so there is no timing. A gain needs three
things that only the device can show: the loaded lines must stay in the L3
cache across the barriers before mixer up, the extra launch must cost less
than the read time it saves, and mixer down must not slow down. The driver
programs each barrier to flush the HDC pipeline and the untyped data port,
and does not request an L3 flush. The size of the L3 cache is not recorded
here. The driver reads it from the kernel at run time, and
`zeDeviceGetCacheProperties` reports it.

## Long contexts

TG64 holds 65 context positions. `Target::load_context`, `Draft::load_context`
and `Session::prepare_context` take a capacity from 65 to 2048 instead. The
default of 65 records the same arena offsets and lists as before. No long
context has run on a device yet, so there is no timing.

Only the PLE rows and the attention keys and values grow with the capacity.
In a long context the target keeps them in extra floats above the 264 MiB
base arena, which keeps its size, scratch offsets and bounds checks. Ten attention layers need
`capacity * 18432` floats: 90 MiB at 1280 positions. The draft keeps its own
`capacity * 1024` floats inside its base arena. `bs_context` sets the
capacity and the extra floats once, before any list is recorded.

Attention `op12` stripes the visible positions over its 128 lanes. Up to 128
positions each lane still owns one, so the TG64 summation order is unchanged.
Attention stays dense. That is exact only while the whole context fits the
attention indexer, so the loader rejects a capacity above
`attention.indexer.top_k`.

`Session::generate` takes a prompt. `bs_prefill` commits every input of a
three-position window without comparing predictions, since prompt tokens are
known. Each verified prompt state then primes the draft cache together with
the next prompt token. Decoding continues as in TG64 from the last prompt
position. Prefill runs one verifier list per three prompt tokens.

Only the prediction after the last prompt token is used. Sessions above 65
positions therefore record a second, headless list with the narrow list (`narrow_mtp`):
the same commands up to the last decoder layer, without the output mixer,
the vocabulary projections and the winner selection. `bs_prefill` runs it
when the caller passes no array for the predictions. `Session::generate` does
so on that arm for every full window before the one that holds the
last prompt token. That window, the first `bs_step` and single positions run
complete lists. The head writes only scratch and the winner slots, and the
headless call never reads those slots. `schedule.rs` accepts only the exact
head layout, and the skipped commands still pass all recording checks.
The list has no number of its own in the ABI. TG64 sessions do not record it.
That arm also uses the pooled draft weights. They are packed before the clock starts.
The device ran this path with the `overlap` list. The narrow list has not run with a prompt yet.

## Shared memory rate

`bytespec-shared-rate` (`shared_rate.c`) asks one question: how fast do the
GPU and the processor read the same RAM when they run together? Splitting a
verification between them can only pay if the sum is clearly above the GPU
alone. The GPU reads 256 MiB with `stream_read`. Each of 1, 2, 4 or 6
processor threads reads its own 128 MiB with AVX2, on the fastest processors
first. The submitting thread has a processor of its own, the next
one in that order. With six fast cores that is a slow one, in every case and
in the GPU baseline too. The output lists the processors and their top clocks.

Nine cases run in eight rounds with a rotating order: the GPU alone, the
processor alone, and both. Every case lasts 250 ms, so the program takes
about 25 s. Both sides check what they read. The output is one JSON object
with `gpu_rate` and `cpu_rate` in GB/s for each round. It needs no model and
no runtime list uses it. No device has run it.

The rates are those of plain reading without arithmetic. They are an upper
limit for a split, not its speed.

## Expert probe

Run 53295735878 measured the gate/up launches of the wide lists: 2.05 ms
per position in windows of 16 and 2.61 ms in groups of 128, although an
expert then serves more positions. What one launch of `wide_gu` does,
from the code:

- The grid is 512 rows by 32 Z groups of one SIMD16 subgroup each: 16,384
  subgroups at either size. A subgroup visits every thirty-second slot, so
  4 slots at 16 positions and 32 at 128: 4,096 visits per position.
- An item is one expert with up to eight positions. Its codes are read and
  decoded once per row: 1,056 bytes for a ternary expert and 1,600 for a
  five-level one, 0.54 or 0.82 MB over the 512 rows.
- Each position of an item is a chain. Per row it reads its 2,048
  activations, 8 KB, in 128 block reads and does 4,096 multiply-adds, for
  gate and up. Per position that is 8 chains by 512 rows: 33.5 MB of
  activation reads and 16.8 million multiply-adds, whatever the size.
- Items of 3 run the code for 4 and items of 5 to 7 the code for 8. The
  extra chains read the input of the leader again and store nothing.

With uniform routing over 256 experts, which the real router does not
promise, 16 positions make about 102 items, 6.4 per position, and 2 %
extra chains. 128 positions make about 257 items, 2.0 per position, and
23 % extra chains. So the weight bytes per position fall to a third while
the measured time rises by 27 %, which rules out the weight reads as the
main cost unless routing is far more concentrated than uniform. The fixed
cost of a launch is ruled out too, since a launch of 128 positions lasts
ten times longer. With uniform routing the chains computed per position
rise by 20 %. That is close to the time but proves nothing, because it
depends on the routing: in a simulation where the expert of rank r has a
weight of 1/r, the items per position still halve (4.4 to 2.1) while the
chains do not rise at all. That leaves the activation
reads, the arithmetic of a chain, the extra chains, the slot visits and
the balance between Z groups. The code probe of GUI-247 (`codes.c`) times
`reuse_gu2` and `reuse_down4` of the decode list with distinct and cached
weights and with both code layouts. It answers what the weights and the
layout cost there, and nothing about items, extra chains or this grid.

`bytespec-expert-probe` (`expert_probe.c`) times single launches of
`wide_gu` on synthetic data with the grid of the wide lists:

- `placement=packed`, for ternary and five-level experts, distinct and
  cached weights, 16 and 128 positions, and 1 to 8 members per item. At
  16 positions the chains stay near 128 while the items fall from 128 to
  16, so only the weights and their decoding change. At 128 positions the
  items stay 128 and the chains grow from 128 to 1,024. One member at 128
  positions is the 16-position case with eight times the slot visits.
  Members 3, 5, 6 and 7 have extra chains, and 5 against 8 differ only in
  how many distinct inputs the same code reads.
- `one_z` and `spread_z`: 32 items of four members whose leaders all
  belong to one Z group or to 32 different ones.

Every timed launch follows an untimed one: for distinct weights a launch
over the 128 experts of the other format, which evicts the weights, and
for cached weights the case itself. Ten rounds rotate the cases. A last
untimed launch per case checks that exactly the live rows were written
and compares three rows with a scalar reference within 0.01.

Lines: `expert_probe version= rows= grid_z= subgroups= rounds= cases= low=
high=`, then 66 lines `gu levels= weights= positions= members= placement=
slots= items= live= computed= padded= idle_slots= weight_bytes=
activation_bytes= mads= repeats= min_ns= p10_ns= median_ns= p90_ns=
max_ns= wrong=`. The counts are per launch. `padded`, `idle_slots` and
`wrong` can be zero.

The probe cannot separate the activation reads from the arithmetic of a
chain beyond the comparison of 5 and 8 members: that needs a kernel
variant. It holds about 180 MB, should take a few seconds, and an alarm
ends it after 120 s. `tests/expert_probe_host.c` runs it on a driver stub
with the item rules of the kernel. No device has run it.

## 8-bit input probe

llama.cpp on Vulkan rounds the inputs of a matrix product to 8 bits with
one scale per 32 values and multiplies four of them per lane and
instruction. `bytespec-int8-probe` (`int8_probe.c`, GUI-252) asks what
that is worth for the gate/up product of the wide lists on this GPU. It is
a probe only: rounded inputs change the output, the engine and its kernels
stay exact, and no runtime list uses the kernels of `q8_probe.cl` and
`q8_matrix.cl`. The weights keep their bytes and their layout.

The data, the grid and the packed cases are those of the expert probe,
with distinct weights: ternary and five-level experts, 1, 4 and 8 members,
16 and 128 positions. Variants of each case, in the same run:

- `control`: `wide_gu` as it is.
- `dot`: `wide_gu_q8`. `q8_round` stores the four inputs of a lane as one
  word, and a lane multiplies it with four decoded weights by
  `dot_4x8packed_ss_int` of `cl_khr_integer_dot_product`. A lane's four
  columns lie in one half of a weight block, so a scale can cover 64 or
  128 inputs. One scale per 32 would need two products per word and has
  no kernel.
- `matrix`: `wide_gu_mm`, through
  `cl_intel_subgroup_matrix_multiply_accumulate`. By the extension text a
  SIMD8 subgroup multiplies M rows of 32 bytes, four per lane, with one
  column of 32 bytes per lane. Here a row is a position and a column a
  weight row, so a subgroup owns eight rows of an expert. The workflow adds
  the kernel to the module only if `ocloc` accepts the extension for device
  12.74.4, and the first line says `matrix=0` without it. Whether this GPU
  has it is not known before that build.

The rounding is a launch of its own and is timed alone, because one
rounding of a position serves its eight experts, gate and up.

The times are taken under continuous load, since a launch from an idle
queue misleads here (run 53304832950). Each variant of each case has a
list of two launches with a device timestamp around each. Cases with
fewer than 128 experts take other experts at each launch. All lists run
back to back, unrecorded for one second and then in rounds, as long as a
round fits 35 s. Compare the times only within one run.

Lines: `int8_probe ... matrix=... timer_resolution=...`, then
`round layout=packed|bytes group=64|128 positions=... samples=...
min_ticks=... p10_ticks=... median_ticks=... p90_ticks=... max_ticks=...
wrong=... q_differ=...`, then `gu variant=control|dot|matrix group=...
levels=... positions=... members=... items=... live=... computed=...
expert_sets=... rounded_positions=... samples=... min_ticks=... ...
round_ticks=... total_ticks=... wrong=...`, where `total_ticks` is the
median of the product plus the median rounding of the positions it uses.
`wrong` counts outputs that differ from the product computed on the
processor, for the rounded variants from the inputs that the GPU rounded.
`q_differ` counts rounded bytes that differ by one from the rounding on
the processor, which a division rounded another way can cause.

`q8_error inputs=uniform|cubed levels=... group=32|64|128 outputs=...
max_relative=... rms_relative=... rms_error_over_rms_output=...` gives the
error of the rounded product against the float product, computed on the
processor. The relative error per output is large wherever an output is
near zero, so the last field is the one to read. The inputs are synthetic:
these numbers do not predict the effect on the tokens of the model.

The limit, fixed before the run: `limit levels=... control_ticks=...
best=... best_total_ticks=... ratio=... needed=2.000 clean=... pass=...`
for 4 members and 128 positions. Below a ratio of 2, rounding included,
the changed output is not worth it.

`tests/int8_probe_host.c` runs the probe on a driver stub that executes
the three kernel files on the processor, lane by lane. It emulates the two
built-ins from their definitions, so it checks the layouts, the decoding
and the item rules, and not the instructions. No device has run the probe.

### Items of four

Run 53305241916 of the expert probe, distinct weights and 128 positions:
an item of eight members costs more than two items of four, 57.0 against
40.0 us for ternary experts and 87.7 against 46.6 us for five-level ones,
although two items decode the weights twice. With 4 in p[3],
`expert_items` gives an item at most four slots (GUI-248). `wide_gu` and
`wide_down` do not change: a chain reads its own inputs and keeps its
arithmetic and order whatever its item is, so every bit stays equal, and
`tests/test_intel_expert_wide.py` checks that with experts that serve 1
to 16 positions. `bs_item_members` writes the limit into the parameters
of the grouping launches of the wide list and of the group list, so no
list is recorded again. `Session::items_of_four` is off by default.

In the long run every layer-major trial runs twice, with eight and with
four, the second trial in the other order: `layers_four trial=...` with
the fields of `layers` follows each `layers` line. `layers_shapes_four`
follows `layers_shapes` and `wide_shapes_four arm=1` follows
`wide_shapes arm=1`, each from one more untimed pass, so gate/up and down
can be read apart.

Run 53320813721 passed the limit fixed before it. The first 896 positions
of the prompt in groups of 128, and the whole prompt of 1,000 tokens:

| | Items of eight | Items of four | |
| --- | --- | --- | --- |
| gate/up, profile | 2,319 ms | 1,520 ms | -34% |
| down, profile | 1,164 ms | 1,133 ms | -3% |
| prompt, trial 1 | 9.10 s | 8.17 s | -10.2% |
| prompt, trial 2 | 8.98 s | 8.12 s | -9.6% |
| prompt, trial 3 | 8.99 s | 8.14 s | -9.5% |

In windows of 16 gate/up takes 7% less. So the `best` and `best_chat`
trials of the long run use items of four. All lines stay as they are.

### Many positions of one expert

`many_probe.c` asks whether an exact gate/up kernel costs less per chain
when an expert serves 8, 16 or 32 positions (GUI-248). The expert product
of the Vulkan back end without integer dot products works on a tile of
rows by positions of one expert: per 32 columns its workgroup writes the
weights, already multiplied by their scale, and the inputs of the
positions into shared memory once, and each thread then repeats a
multiply-add per row, position and column from there. So the decoding and
the loads are shared and the arithmetic is not. Its scaled weights change
the order of the scale, so they cannot be taken over.

The probe is standalone and its kernels are in `many_probe.cl`, which no
runtime list uses. Controls: the rows of `wide_gu` with items of four and
of eight. Variants, both with every chain in the order of `bs_wide_row`:

- `read8`: items of four. The weights of a block are decoded once into
  registers and the chains take turns, each with one read of its 128
  inputs of the block in place of eight, as `dense_w8` does for the dense
  matrices.
- `shared`: one item per expert in a list without gaps. A workgroup of
  members/4 subgroups decodes the row once into 16 KiB of shared local
  memory, and each subgroup serves four members with one read per block
  and plane for its weights and one per chain for its inputs.

Gathering the inputs of the members next to each other is not a variant:
the widest read gives a lane eight words, which one chain already uses
for its own block, so a gathered layout saves no read and costs a copy of
every input per expert.

Cases: ternary and five-level experts with distinct weights, windows of
128, 512 and 1,024 positions, 4, 8, 16 and 32 members, 128 experts or as
many as the window holds. The times are taken under continuous load with
device timestamps, as in the sustained mode of the split probe. `gu` lines
give the ticks of a launch and `chain_milliticks`, the median over the
live chains. A `serial` line per case checks `many_serial`, one chain per
subgroup, against the processor, and `wrong` of a `gu` line counts the
words that differ from it in any bit. The `limit` lines apply the limit
fixed before the run: at 1,024 positions with 32 members the better
variant takes at most 0.7 of the time of the items of four, for both
formats. The grouping is timed for no variant, and the list of `shared`
spares it the visit of the slots that lead no item. An alarm ends the
run after 170 s. `tests/many_probe_host.c` runs the kernel sources on a
driver stub, barriers included. No device has run it.

## Processor split study

GUI-165 asked whether the processor can take rows of a verification
product, or whole experts, with the floats the GPU would store.
`cpu_split.h` holds two AVX2 and FMA twins: `bs_cpu_dense3` for any row
range of `dense3` or `dense3_signed`, and `bs_cpu_gu_row` for one ternary
gate/up row of one token. No runtime list uses them.

Two registers stand for the sixteen lanes. Each lane keeps its columns, a
first plain product, seven fused multiply-adds, then one fused scaling per
block in block order, with the scale widened as in `bs_half_load`. MXCSR
stays at its default. `tests/test_intel_cpu_split.py` compares both
layouts bit for bit with the CPU build of the kernels at any cut of the
rows, with signed zeros, subnormal and overflowing sums, and checks that
an unfused multiply-add and a swapped scale order are caught. Ternary
products are exact, so an expert block sum does not depend on fusion.

That build uses `fmaf` for the vISA multiply-add and adds the lane sums
from lane 15 down to 0. It does not show that the device fuses, in which
order its compiler reduces the sixteen lanes, or how it treats subnormals.
No run has compared a GPU float with a host float, only tokens. The twins
take the reduction order as an argument: the simulator's order or a
halving tree. A device probe must pick one before any split.

`tests/cpu_split_bench.c` times the twins on 256 MiB of weights with 1, 2,
4 and 6 pinned threads, seven samples each. On a shared i7-11850H held at
2.5 GHz, GCC 13.3 with `-O2`, the medians were, in giga-multiply-adds and
weight GB per second:

| Kernel | 1 | 2 | 4 | 6 threads |
| --- | --- | --- | --- | --- |
| `dense3_signed`, 2,048 x 12,288 | 10.1, 2.2 | 20.9, 4.5 | 42.2, 9.0 | 58.8, 12.6 |
| `dense3`, 2,048 x 12,288 | 9.1, 1.9 | 18.5, 3.9 | 36.4, 7.8 | 50.0, 10.7 |
| ternary gate/up, one token | 6.7, 1.7 | 13.7, 3.5 | 29.8, 7.7 | 34.9, 9.0 |

These are not target-device rates. The rate scales with threads, so the
arithmetic limits it, not the memory. Derived from the per-class times of
run 53178768673, the GPU does about 280 giga-multiply-adds per second in
the SSM QKV product (30 products in 8.0 ms) and about 300 in an expert
gate/up launch (24 slots in 168 us). By estimate, not measurement, four
fast cores of the target would add a fifth to a third of that before the
GPU slows under the shared memory and power, and every split product cuts
the command list at least once. The study therefore stops here.

## Split probe

`bytespec-split-probe` (`split_probe.c`) measures what the study above
could only estimate, on synthetic data and outside every runtime list. It
uses `dense3_signed` on 2048 columns and 12,288 rows, eight distinct
matrices of 16 MB, and `route_gu` on its ternary path, eight experts of
512 rows out of 128, with the twins of `cpu_split.h` on the processor.

1. Handover. Two `dispatch_marker` launches run in one list and in two
   lists on the synchronous queue. On an asynchronous queue the same list
   runs plain and with a round trip between the markers:
   `zeCommandListAppendSignalEvent`, a host that polls
   `zeEventHostSynchronize` and answers with `zeEventHostSignal`, and
   `zeCommandListAppendWaitOnEvents`, between two global timestamps. The
   Level Zero core programming guide describes both directions under
   "Synchronization Primitives", "Events". If the list never signals
   within 2 s the probe reports `handover_events ok=0` and keeps the
   two-list numbers. This part runs last, so a driver that hangs in it
   loses nothing else.
2. Rates, in windows of 200 ms over five rounds: the GPU alone, 2, 4 and 6
   worker threads alone, and both. The GPU computes every matrix or expert
   set per submission and each worker computes them in turn.
3. Bits. One whole product on the GPU against the twin in both reduction
   orders, as 32-bit words, for random, subnormal, overflowing and special
   inputs. A difference is reported, not an error.
4. One whole product from the submission until the last worker is done,
   48 times per case on weights the previous products did not read: the
   GPU alone, the GPU alone beside four spinning workers, and 2, 4 or 6
   workers taking the last 1/32, 1/16, 1/8 or 1/4 of the rows. The workers
   spin between products and are started with one atomic store. The last
   product of each case is compared with the twin.

Lines, in this order:

- `split_probe version= window_ms= dense_rows= dense_matrices= gu_rows=
  experts= timer_resolution= timestamp_bits= submit_cpu= worker_cpus=`
- `handover name=one_list|two_lists unit=ns repeats= min_ns= p10_ns=
  median_ns= p90_ns= max_ns=`
- `rate shape= gpu= threads= round= gpu_gb_s= cpu_gb_s=`: 70 lines. A
  rate is zero for the side that does not run, as are `gpu`, `threads`
  and `round`.
- `bits shape= input= order=serial|tree words= differ= first= gpu_word=
  cpu_word= nan_differ=`: 16 lines. `differ`, `first` and both words are
  zero when every word matches. Where both sides store a NaN with other
  bits, the word counts in `nan_differ` only and does not decide: no model
  value is a NaN.
- `split shape= threads= cpu_rows= rows= unit=ns repeats= min_ns= ...
  max_ns= wrong_words=`: 28 lines. `threads` and `cpu_rows` are zero for
  the GPU alone, `cpu_rows` also beside idle workers, and `wrong_words`
  whenever the split stores the words of the twin.
- `handover name=async_list|event_list|gpu_to_cpu|cpu_to_gpu unit=ns ...`
  and `handover name=gpu_gap unit=ticks ...`, only if the events work,
  then `handover_events ok=`, which may be zero.
- `limit two_list_extra_ns= event_trip_extra_ns= events= bits_match=
  order= dense_alone_ns= dense_best_split_ns= gate_up_alone_ns=
  gate_up_best_split_ns=`. The two extra costs are differences of medians
  and may be zero or negative. `event_trip_extra_ns` and `events` are zero
  without events, and `bits_match` is zero on any difference in both
  orders. The split uses the order that matched, or the serial one.

The limits were fixed before any run: a split is pursued only if a
handover costs less than 20 us, every word matches, and the best split plus
that handover is faster than the GPU alone in the same run. The handover is
added because both are one submission here, while inside a larger list only
the split needs the extra cut.

The run takes about 20 s, mostly the rate windows, and an alarm ends it
after 120 s. It holds about 200 MB of shared memory. The workers take the
fastest processors and the submitting thread the seventh, as in the shared
rate probe. `tests/split_probe_host.c` runs the whole program
on a driver stub that executes the lists with the twins, with a flipped
bit and with a driver whose list never signals. No device has run it.


### Sustained mode

`bytespec-split-probe sustain` asks what the bursts above cannot: whether
a split still wins when it runs for a long time inside one list. A list
holds eight dense products, each followed by a gate/up product that only
the GPU computes. Product i reads 6,144 floats of product i-1 around the
cut, so rows of both sides. A split list does, per product:

    barrier, signal to_cpu, GPU rows, barrier, timestamp, wait to_gpu,
    timestamp, barrier, GPU-only work, barrier

Everything before the signal has ended, so the host starts the workers on
complete input while the GPU computes its rows. The host signals `to_gpu`
only after every worker has stored its rows, and nothing in the list reads
them before that wait. Both events are created with the host scope for
signal and wait, the scope under which Level Zero makes the writes of one
side visible to the other. The input changes before every list, so a row
left over from an earlier list cannot pass the check.

Ten arms run one after the other, each on the asynchronous queue: the GPU
alone for 20 s, then splits with 4, 6 and 4 threads taking 1/4, 3/8 and
1/2 of the rows, the GPU alone again, then 6, 4 and 6 threads on the same
shares, all with spinning workers and 20 s each. Two arms of 3 s repeat
the 1/4 share with 4 and 6 workers that sleep on a futex between products.
The submitting thread always polls the event and spins. The run takes
about 172 s and an alarm ends it after 240 s.

Lines:

- `split_sustain version= arm_ms= short_ms= windows= products= dense_rows=
  gu_rows= energy_readable= submit_cpu= worker_cpus=`. `energy_readable`
  is zero where the package counter needs privileges, which the probe
  never asks for.
- `sustain_window arm= split= threads= cpu_rows= wait=none|spin|sleep
  window= lists= min_ns= median_ns= p90_ns= max_ns= wake_ns= cpu_ns=
  stall_ticks=`: twenty windows per arm, over the lists that ended in
  them. `wake_ns` is the median over lists of the longest time from the
  start of a product to the last worker computing, `cpu_ns` the time the
  workers needed per list, and `stall_ticks` the GPU timestamp ticks
  between the two timestamps around the waits of a list: what the GPU
  waited for the processor, handover included. `split`, `threads`,
  `cpu_rows`, `wake_ns`, `cpu_ns` and `stall_ticks` are zero for the GPU
  alone, `window` counts from zero, and a window in which no list ended
  has `lists=0` and zero times.
- `sustain_arm arm= split= threads= cpu_rows= wait= lists= wall_ns=
  last_quarter_ns= process_cpu_ns= worker_cpu_ns= worker_work_ns=
  energy_uj= words= differ= first= nan_differ= released= drained= reason=`.
  `worker_cpu_ns` less `worker_work_ns` is what the workers burn while
  they wait. `last_quarter_ns` is the median list of the last quarter of
  the arm. Every word of the last list is compared with the twin in tree
  order. `energy_uj`, `differ`, `first`, `nan_differ` and `released` are
  zero in a good run, as are the worker fields of the GPU alone.
- `sustain_limit best_arm= split_last_quarter_ns= alone_last_quarter_ns=
  bits_match= released= pass=`. A spinning split is measured against the
  GPU alone that ran before it. All fields but `bits_match` can be zero.

If the list does not signal within 2 s, or a worker fails or does not
report within 2 s, the host signals every wait that is still ahead, lets
the list end, prints `released=1` with `reason=no_signal` or `worker` and
stops. The limit fixed before any run: go on to the engine only if the
best split is at least 5 % faster than the GPU alone in the last quarter
with all bits equal. The host test runs the mode on the driver stub, also
with a GPU in serial order, a flipped bit, a list that never signals and
a failing worker. No device has run it.

## Milestone benchmark

`bytespec-b3 <config> --milestone <prompt.u32> --decode 256` runs a manual
long-context benchmark. Without these arguments the worker runs TG64 as
before. The prompt file must hold exactly 4000 bytes: 1,000 little-endian
u32 token IDs below the vocabulary size. `prompts/` holds source texts and
the recipe to tokenize them. The results are on the report page.
Runs up to #219 used the `overlap` arm with separate draft allocations.

The run uses 1256 context positions: 1,000 for the prompt and 256 for the
inputs of the decoded tokens. The last decoded token reads position 1255.
The loop switches to single positions for the last two tokens, so no
rejected proposal looks further. The capacity is therefore exactly 1256,
and the loader and each trial reject a model whose
`attention.indexer.top_k` is smaller.

The order is: model load, the two 65-token TG64 controls, a serial
reference, three trials on the `narrow_mtp` arm, then the shorter prompts and the
chat described below. The reference feeds the
prompt and then its own output through the one-position FP16 list, 1256
steps in all. At the roughly 71 ms per serial step seen on the device this
takes about 90 s, plus about 9 s for the two controls. Every trial must
return the 257 reference tokens, and the three trials must propose and
commit the same blocks. Otherwise the worker prints no record and fails.
This proves the prefill and the speculative path against the serial path
of this runtime. It does not compare with another implementation. Hidden
states and caches are not compared: `bs_state` reads only the base arena
of a full context, so it is not used here.

Each record is one line of `key=value` pairs after its name:

    milestone prompt_sha256 prompt_tokens decode_tokens capacity top_k arm
    prefill   trial wall_ns queue_ns draft_ns tok_s first_token_ns
    decode    trial section start_token tokens wall_ns queue_ns accepted proposed tok_s
    total     trial decode_wall_ns decode_tok_s output_sha256 peak_rss_bytes
    output    tokens ids
    prompt_length trial tokens wall_ns queue_ns draft_ns tok_s
    chat      trial message new_tokens context first_token_ns tokens decode_wall_ns decode_tok_s accepted proposed
    best      trial position prefill_wall_ns prefill_tok_s decode_wall_ns decode_tok_s copied_blocks drafted_blocks
    best_chat the fields of chat
    memory    samples before_kib lowest_kib peak_use_bytes

- `chat` is one line per message of a fixed conversation, run three times:
  a document of 400 tokens with a question, then three short messages. Every
  answer has 128 tokens after its first prediction, and an end-of-text token
  does not stop it. The engines are reset once, so a message reads only
  `new_tokens`: its own tokens and the last one of the previous answer.
  `context` is the length of the conversation before the answer. After the
  first chat, one serial pass reads the whole transcript, about 1,100 steps.
  Every answer must match it, and the chats must use the same blocks. The
  token IDs are in `prompts/chat-ids.txt`. The llama.cpp benchmark uses the
  same user messages, but each program continues from its own answers.
- `best` and `best_chat` repeat the long test and the chat with every opt-in
  path at once: wide prompt windows, batched draft rows, the attention kernels
  for long contexts and copied proposals. `best` also reads the prompt in
  groups of 128 positions. Every token must equal the serial reference. Copying
  can change the blocks, so those of `best_chat` are compared only among its
  own trials. Each `best` run comes last in its trial, so a slowdown over
  time counts against it. Both keep the number of memory samples.
- The prefill clock starts after both engines are reset and stops when the
  host knows the first token after the prompt. `wall_ns` is that interval
  and `tok_s` divides the 1,000 prompt tokens by it. `queue_ns` is the part
  spent in target lists. `draft_ns` is the wall time of the
  draft cache preparation before the first token: one row gather and one
  12-command draft list for each of the prompt tokens 2 to 998. These run
  between the target windows, so `wall_ns - draft_ns` is a prefill without
  the draft. `first_token_ns` adds the engine
  reset to `wall_ns`. The first 332 of the 333 full windows use the headless
  list, so their part of `queue_ns` has no output head.
- The decode clock starts at the first token and stops after 256 more
  committed tokens. The first token does not count. The prompt is
  one token and 333 full windows, so its last two draft rows are prepared
  after the first token. They count on the decode clock, not in `draft_ns`.
- A block belongs to the section that holds its first token, so the four
  sections hold about 64 tokens each and 256 in all. `queue_ns` is the
  verifier queue time. `proposed` and `accepted` count draft tokens.
  The section `wall_ns` values add up to slightly less than
  `decode_wall_ns`.
- `output_sha256` covers the 257 tokens as little-endian u32.
  `peak_rss_bytes` is `VmHWM` after the trial. Model loading and the
  reference are outside all intervals.
- `output` appears once, after the trials. `ids` holds the 257 generated
  token IDs separated by commas, so the text can be decoded and read.
- `prompt_length` reports prompts of 64 and 512 tokens, three trials each:
  the first tokens of the same prompt, on the same arm and in the same
  1256-position session, with no decoding. The fields have the same meaning
  as in `prefill`. The first token must equal the winner of the serial
  reference after as many inputs, so no extra serial run is needed. The
  512-token prompt ends with a single position instead of a full window.
- `memory` reports the largest drop in `MemAvailable` of the whole system,
  from after the file checks and before the model load to the lowest sample.
  The benchmark report uses the same definition for `peak_use`. Samples are
  taken after the model load, after the reference and after each trial,
  never inside a timed interval. A short peak during the load or inside a
  run can be missed, and other programs also change the value.

The power and runtime guard still stops the worker 1200 s after admission.

## Attention kernels for long contexts

`op12` is the only kernel whose work grows with the context. `op13`
writes one PLE row, `op14` reads a fixed number of taps and `op11` appends
one row. On the host only the range check of the token prefix grows, one
comparison per token and frame, outside the queue time. The draft runs
`op12` too, on one layer and one position, and keeps it.

An attention layer has 16 query heads, two KV heads and 256 channels per
head. `op12` runs 16 workgroups of 128 lanes per position of a block, one
per query head. For `n` visible positions a workgroup loads `256*n` key
elements and `256*n` value elements, one element per lane and load, and
one lane scans the `n` scores for the peak. Eight query heads share a KV
head and the three positions of a block read almost the same rows, so a
block loads every cached element 24 times. At 1,100 positions that is
about 270 million element loads in ten layers, each with one multiply-add.
The cache itself is small: ten layers hold 10,240 halves per position,
20 KiB, so about 22 MB at 1,100 positions.

The opt-in `attention` list (92) is the `narrow_block` list with two
launches in the place of every `op12`, and a barrier between them. Both
kernels are in attention.cl. They take the parameters of `op12`, read the
same caches in the same layout and write the same output, so `op11`, the
draft, the FP32 control and the one-position list do not change. A
rejected position is overwritten as before: the kernels read no row past
the positions that the block position may see. Scores live in a scratch of
1.2 MiB outside the arena.

- `attention_scores` runs one SIMD16 subgroup per 16 context positions,
  position of the block and KV head. Its lanes are 16 consecutive
  positions. A step of 16 columns gathers 16 key elements per lane and
  reads the same columns of eight queries with eight block reads. Each key
  element then feeds the serial sums of the eight query heads.
- `attention_values` runs on the grid of `op12`: eight subgroups per KV
  head and position of the block, 32 channels each. It repeats the softmax
  from the scores and reads each value row once, 64 bytes in one block
  read, for eight query heads. Four rows are in flight at a time.

Every float keeps the operand order of `op12`. A score is a serial sum
over the 256 columns. The peak is a serial `fmax` over the positions: the
scratch also holds the scores by position, so that lane `h` follows head
`h`. The mass adds the positions in the 128 stripes of `op12`, eight
registers of 16 lanes, and folds them with the tree of `bs_sum`. A value
component is a serial sum over the positions. Products and sums share one
expression as in `op12`, so the compiler contracts both alike, and the
score scale is computed from `p[5]` before any test of it.

`tests/test_intel_attention.py` runs both kernels on the CPU beside `op12`
and compares the whole arena bit for bit: contexts of 1, 16, 64, 65, 127,
128, 129, 1,000, 1,256 and 2,048 positions at each of the three positions
of a block, FP16 and FP32 caches, signed zeros, subnormal halves,
infinities, and stale rows after the block. The arena ends at an
inaccessible page behind the last cache row, and so does the scratch.
`tests/attention_record.c` records the list and its headless twin with
driver stubs. A session selects the list with `Qkv::LongAttention`:
`Session::generate` then prefills on the twin with the pooled draft, as
for `narrow_mtp`.

No device has compiled or run these kernels, so there is no timing and
the build itself is untested. The CPU test does not contract products and
cannot show what the device compiler does. The estimate below rests on
run 53263507484, where a window of three prompt positions took 51.2 ms
after 64 tokens and 57.6 ms after 1,000: about 14 us per window for every
context position. If that slope is all `op12`, a block spends about 0.9 ms
there at 65 positions, 7 ms at 500 and 15 ms at 1,100. The new kernels
issue about 13 times fewer loads and move about 5 times fewer bytes, and
the longest chain of dependent loads in a thread falls from about `5*n`
to about `n/2`. They add ten launches and ten barriers per block. The
guess is a saving of -0.3 to 0.6 ms per block at 65 positions, 3 to 6 ms
at 500 and 7 to 13 ms at 1,100. The engine stops at 2,048 positions, so
nothing can be said for 10,000.

The milestone benchmark repeats each of its three trials on
`Qkv::LongAttention`, in alternating order with the control. The tokens must
equal the serial reference, and every block must equal the one of the
control, its proposals and rejected winners included. Each trial adds one
line, `attention trial=...`, with both speeds and the queue time of the
decode blocks. The other lines do not change.

## Signed digit layout for the B3 expert kernels

`reuse_gu2_signed` and `reuse_down4_signed` are opt-in candidates next to
`reuse_gu2` and `reuse_down4`. No schedule selects them, and `target.c` does
not bind them yet. They read rows recoded by `bs_signed_code_rows` in
`pack.h`. Row size, plane offsets, scales and padding do not change. Within a
lane's two or three bytes, digit `j` becomes the weight itself as a
two's-complement field: bits `2j..2j+1` for ternary rows and `3j..3j+2` for
five-level rows. The kernel loads the unsigned packed word and extracts each signed field
with constant left and arithmetic right shifts and one conversion. This
canonical form gives the compiler an opportunity to use native bit-field
extraction. The control needs a shift, a mask and a bias for a ternary
digit, and two planes, a merge and a bias for a five-level digit. The
activation loads, the MAD chains, the scale FMAs and the SIMD16 reductions
are the same source lines in both kernels, so the FP32 order is unchanged.

The signed fields hold -1..1 and -2..2 only. Rows written by `pack_rows` never
hold another digit. The recoder validates the entire tensor first and rejects
it without a write if any digit is out of range.

`tests/test_intel_reuse_mat.py` checks on the CPU that every valid 16-bit and
24-bit lane word decodes to the same eight weights in both layouts, that
every other word is rejected, and that both candidates reproduce their
controls and the serial projections bit for bit for groups of one, two and
three tokens in both quantizers.

`codes.c` is the device measurement. It is built like the memory probe and
uses the same sizes, launch grid and member table. It fills both layouts
with the same valid synthetic matrices, alternates control and candidate,
and fails if any candidate output differs from its control. Besides the
distinct and cached sets of the memory probe it times cached sets that hold
only ternary or only five-level experts. The expected effect is largest for
five-level rows and for the down projection. No device time has been
measured for these kernels.
