// Feed the Python graph fixture to the actual recorder and a mock synchronous
// Level Zero queue. No checkpoint or GPU is needed for these ABI tests.
#include <assert.h>
#include <sys/wait.h>
#include "../target.c"

static Engine engine;
static Command commands[MTP_COMMANDS];
static U params[ALL_LISTS*MAX_OP*PARAMS], recording, dispatch, barriers, position, prime;
static float arena[ARENA], initial[512*1024], hc[HIDDEN], out[HIDDEN+1];
static unsigned char token[MTP_ROW], frames[MTP_FRAME_BYTES+1];
static float verified[HIDDEN], predicted[HIDDEN];
static U update, record_both;
// The inputs of one window of draft rows and the buffers of its list.
static unsigned char window_rows[WINDOW*MTP_ROW], staged_rows[WINDOW*MTP_ROW];
static float window_states[WINDOW*HIDDEN], staged_states[WINDOW*HIDDEN];
static U stage_params[WINDOW*PARAMS], row_lists;
// The twin of the rows list: its barriers, timestamps and launches, the
// last launch of the rows list, and the windows that ran on the twin.
static U rows_created, twin_barriers, twin_stamps, twin_launches, twin_closed, twin_runs;
static uint64_t stamps[WINDOW*(MTP_PREFIX+1)+1];
// The twins of the draft steps: their timestamps and the steps they ran.
static U trace_stamps, trace_runs;
static int step_trace(void) { return recording >= MTP_FULL_TRACE && recording <= MTP_ATTENTION_TRACE; }
// The twin of the step with the attention kernels: its scratch, and the
// launch of the scores, which has a barrier and no timestamp of its own.
static float attention_scratch[16];
static U scored;
// The twin of the query-free prime: no command 8, and the KV kernel last.
static int query_free(void) { return recording == MTP_KV_PRIME_TRACE; }
static struct { ze_kernel_handle_t kernel; void *args[3]; ze_group_count_t groups; } last_launch;
static unsigned char bias_marker = 0xff;
static U id;
enum { OK, BAD_TOKEN, BAD_SCORE, BAD_HIDDEN, LOW_TIER };
// A row of the rows list: its stage and the quad prime without command 8.
enum { ROW_LAUNCHES = MTP_PREFIX-1 };
static int fault;

typedef struct {
    char name[32];
    U size;
    void *args[3];
} Kernel;
static Kernel kernels[KERNELS+1];
static U created;

ze_result_t zeKernelCreate(ze_module_handle_t module, const ze_kernel_desc_t *desc,
                           ze_kernel_handle_t *handle) {
    assert(!module && created <= KERNELS && strlen(desc->pKernelName) < sizeof(kernels[0].name));
    Kernel *k = kernels+created++;
    strcpy(k->name, desc->pKernelName);
    *handle = (ze_kernel_handle_t)k;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t handle, U x, U y, U z) {
    assert(y == 1 && z == 1);
    ((Kernel *)handle)->size = x;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t handle, U i, size_t size, const void *value) {
    assert(i < 3 && size == sizeof(void *));
    memcpy(((Kernel *)handle)->args+i, value, size);
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListCreate(ze_context_handle_t ctx, ze_device_handle_t dev,
                                const ze_command_list_desc_t *desc, ze_command_list_handle_t *list) {
    assert(!ctx && !dev && desc->commandQueueGroupOrdinal == engine.ordinal);
    // The second list of the rows recording is its twin.
    if (recording == MTP_PRIME_ROWS && rows_created++) {
        *list = (ze_command_list_handle_t)(uintptr_t)MTP_ROWS_TRACE;
        return ZE_RESULT_SUCCESS;
    }
    dispatch = barriers = scored = 0;
    *list = (ze_command_list_handle_t)(uintptr_t)recording;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendBarrier(ze_command_list_handle_t list, ze_event_handle_t event,
                                      U count, ze_event_handle_t *wait) {
    assert(!event && !count && !wait);
    if ((uintptr_t)list == MTP_ROWS_TRACE) {
        ++twin_barriers;
        return ZE_RESULT_SUCCESS;
    }
    assert((uintptr_t)list == recording);
    ++barriers;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendWriteGlobalTimestamp(ze_command_list_handle_t list, uint64_t *dst,
                 ze_event_handle_t event, U count, ze_event_handle_t *wait) {
    if (step_trace()) {
        // Between the two barriers before a launch, and after the last one.
        assert((uintptr_t)list == recording && !event && !count && !wait);
        assert(dst == stamps + trace_stamps && trace_stamps == dispatch-scored && barriers == 2*dispatch+1-scored);
        ++trace_stamps;
        return ZE_RESULT_SUCCESS;
    }
    // Only in the twin, between the two barriers before a launch or the end.
    assert((uintptr_t)list == MTP_ROWS_TRACE && !event && !count && !wait && !twin_closed);
    assert(dst == stamps + twin_stamps && twin_stamps == twin_launches && twin_barriers == 2*twin_stamps+1);
    ++twin_stamps;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t list, ze_kernel_handle_t handle,
                  const ze_group_count_t *groups, ze_event_handle_t event, U count, ze_event_handle_t *wait) {
    Kernel *k = (Kernel *)handle;
    if ((uintptr_t)list == MTP_ROWS_TRACE) {
        // The launch that the rows list has just received, with its bindings.
        assert(twin_stamps == ++twin_launches && twin_barriers == 2*twin_stamps && twin_launches == dispatch);
        assert(handle == last_launch.kernel && !memcmp(k->args, last_launch.args, sizeof(last_launch.args)));
        assert(!memcmp(groups, &last_launch.groups, sizeof(*groups)));
        return ZE_RESULT_SUCCESS;
    }
    const int trace = step_trace();
    assert((uintptr_t)list == recording && !event && !count && !wait);
    assert(trace ? barriers == 2*dispatch+2-scored && trace_stamps == dispatch+1-scored : barriers == dispatch+1);
    if (recording == MTP_ATTENTION_TRACE && dispatch == 11 && !scored) {
        // Command 12 starts with the scores of every context position.
        assert(!strcmp(k->name, "attention_scores") && k->size == 16 && k->args[0] == arena &&
               k->args[1] == params + (MTP_POOL_FULL*MAX_OP+12)*PARAMS && k->args[2] == attention_scratch &&
               groups->groupCountX == (SLOTS+15)/16 && groups->groupCountY == 1 && groups->groupCountZ == 2);
        ++dispatch;
        ++scored;
        return ZE_RESULT_SUCCESS;
    }
    last_launch.kernel = handle;
    memcpy(last_launch.args, k->args, sizeof(last_launch.args));
    last_launch.groups = *groups;
    // The rows list repeats a stage and the quad prime once per row,
    // without the query projection: ROW_LAUNCHES launches a row.
    const int rows = recording == MTP_PRIME_ROWS;
    const U round = rows ? dispatch / ROW_LAUNCHES : 0, step = rows ? dispatch % ROW_LAUNCHES : dispatch+1-scored;
    assert(rows ? round < WINDOW : dispatch-scored < MTP_COMMANDS);
    if (!step) {
        assert(!strcmp(k->name, "mtp_stage") && k->size == 128 && k->args[0] == arena &&
               k->args[1] == stage_params + round*PARAMS && k->args[2] == staged_states &&
               groups->groupCountX == HIDDEN/128 && groups->groupCountY == 1 && groups->groupCountZ == 1);
        ++dispatch;
        return ZE_RESULT_SUCCESS;
    }
    const int quad = recording == MTP_QUAD_FULL || recording == MTP_QUAD_PRIME || rows || trace;
    U index = step-1 + (quad && step > 2);
    index += (rows || query_free()) && index >= 8;
    const Command *c = commands+index;
    // A twin of a draft step shares the parameters of its quad list.
    const U slot = rows ? MTP_QUAD_PRIME : query_free() ? MTP_POOL_KV_PRIME :
        recording == MTP_ATTENTION_TRACE ? MTP_POOL_FULL :
        trace ? MTP_QUAD_FULL + (recording == MTP_PRIME_TRACE) : recording;
    U *p = params + (slot*MAX_OP+index)*PARAMS;
    assert(k->args[0] == arena && k->args[1] == p);
    assert(groups->groupCountY == (c->x == MTP_ROWS ? 2 : c->y) && groups->groupCountZ == c->z);
    // The keys and values of a row take the two KV groups of op11.
    const int kv = (rows || query_free()) && index == MTP_PREFIX-1;
    assert(groups->groupCountX == (c->x == MTP_ROWS ? 32768 : kv ? 2 : c->x));
    char name[32];
    if (c->op == 16) {
        Matrix m = engine.matrices[c->weight];
        if (quad && index == 1) strcpy(name, "mat8_quad");
        else snprintf(name, sizeof(name), "mat%u", m.kind);
        assert(k->args[2] == m.data && p[6] == m.stride && p[11] == m.depth && p[12] == 256);
        assert(k->size == 16 && p[4] == (quad && index == 1 ? 4u : index <= 2 ? 2u : 1u));
    } else {
        if (c->op == MTP_PAIR) {
            strcpy(name, "mtp_pair");
            assert(k->args[2] == (rows ? staged_rows + round*MTP_ROW : frames));
        } else if (c->op == WINNER) strcpy(name, "winner");
        else if (kv) strcpy(name, "mtp_kv_prime");
        else if (scored && c->op == 12) strcpy(name, "attention_values");
        else snprintf(name, sizeof(name), "op%u", c->op);
        assert(k->size == (c->op == WINNER ? 1u : !strcmp(name, "attention_values") ? 16u : 128u));
        assert(!memcmp(p, c->p, sizeof(c->p)) && (c->op != 12 || !scored || k->args[2] == attention_scratch));
    }
    assert(!strcmp(k->name, name));
    ++dispatch;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListClose(ze_command_list_handle_t list) {
    if ((uintptr_t)list == MTP_ROWS_TRACE) {
        assert(twin_launches == WINDOW*ROW_LAUNCHES && twin_stamps == twin_launches+1 &&
               twin_barriers == 2*twin_stamps-1 && !twin_closed++);
        return ZE_RESULT_SUCCESS;
    }
    const int trace = step_trace();
    assert((uintptr_t)list == recording && barriers == (trace ? 2*dispatch+1-scored : dispatch+1));
    assert(!trace || trace_stamps == dispatch+1-scored);
    const int quad = recording == MTP_QUAD_FULL || recording == MTP_QUAD_PRIME || trace;
    const int full = recording == MTP_FULL || recording == MTP_QUAD_FULL || recording == MTP_FULL_TRACE ||
        recording == MTP_ATTENTION_TRACE;
    assert(dispatch == (recording == MTP_PRIME_ROWS ? WINDOW*ROW_LAUNCHES :
                        (full ? MTP_COMMANDS : MTP_PREFIX) - (U)quad - (U)query_free() + scored));
    if (record_both && !quad) recording += MTP_QUAD_FULL-MTP_FULL;
    if (recording == MTP_FULL_TRACE) {
        recording = MTP_PRIME_TRACE;
        trace_stamps = 0;
    }
    return ZE_RESULT_SUCCESS;
}

// Only the rows list allocates: its token rows, states and stage parameters.
// The draft context never needs extra arena floats in these tests.
ze_result_t zeMemFree(ze_context_handle_t ctx, void *ptr) {
    (void)ctx; (void)ptr;
    abort();
}

ze_result_t zeMemAllocShared(ze_context_handle_t ctx, const ze_device_mem_alloc_desc_t *device,
                             const ze_host_mem_alloc_desc_t *host, size_t bytes, size_t alignment,
                             ze_device_handle_t dev, void **ptr) {
    (void)ctx; (void)device; (void)host; (void)dev;
    assert(recording == MTP_PRIME_ROWS && alignment == 64);
    if (bytes == sizeof(staged_rows)) *ptr = staged_rows;
    else if (bytes == sizeof(staged_states)) *ptr = staged_states;
    else if (bytes == sizeof(stage_params)) *ptr = stage_params;
    else abort();
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandQueueSynchronize(ze_command_queue_handle_t queue, uint64_t timeout) {
    (void)queue;
    (void)timeout;
    assert(0 && "Draft commands must stay on the synchronous queue");
    return ZE_RESULT_ERROR_UNKNOWN;
}

ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t queue, U count,
                                              ze_command_list_handle_t *lists, ze_fence_handle_t fence) {
    assert(!queue && count == 1 && !fence);
    if (row_lists) {
        // One submission holds the whole window, staged outside the frames.
        assert(*lists == engine.lists[engine.rows_profile ? MTP_ROWS_TRACE : MTP_PRIME_ROWS]);
        assert(engine.cursor == position);
        if (engine.rows_profile) {
            // The stage takes 13 ticks and command i takes i+1, on a 32-bit
            // clock that wraps on the way. The quad ingress skips command 2
            // and the query-free rows command 8.
            uint64_t tick = 0xffffff00u;
            for (U i=0; i<=WINDOW*ROW_LAUNCHES; ++i) {
                stamps[i] = tick & 0xffffffffu;
                const U r = i % ROW_LAUNCHES;
                tick += r ? r + (r > 2) + (r > 7) : MTP_PREFIX+1;
            }
            ++twin_runs;
        }
        assert(!memcmp(staged_rows, window_rows, sizeof(window_rows)));
        assert(!memcmp(staged_states, window_states, sizeof(window_states)));
        for (U j=0; j<WINDOW; ++j)
            assert(stage_params[j*PARAMS] == engine.hidden && stage_params[j*PARAMS+1] == j &&
                   stage_params[j*PARAMS+2] == position+j);
        // The device leaves the position of the last row.
        arena[0] = (float)(position+WINDOW-1);
        arena[1] = 0;
        ++row_lists;
        return ZE_RESULT_SUCCESS;
    }
    const int profiled = engine.step_profile && engine.mtp_quad == 1 && position >= engine.step_first;
    assert(*lists == engine.lists[(profiled ? MTP_FULL_TRACE : engine.mtp_quad ? MTP_QUAD_FULL : MTP_FULL)+prime]);
    if (profiled) {
        // Command i takes i+1 ticks on a 32-bit clock that wraps on the
        // way. The quad ingress skips command 2.
        uint64_t tick = 0xffffff00u;
        for (U i=0; i<(prime ? MTP_PREFIX : MTP_COMMANDS); ++i) {
            stamps[i] = tick & 0xffffffffu;
            tick += i + 1 + (i > 1);
        }
        ++trace_runs;
    }
    assert(arena[0] == position && engine.cursor == position);
    assert(!memcmp(hc, arena+engine.hidden, sizeof(hc)));
    assert(!memcmp(token, frames, MTP_ROW) && frames[MTP_FRAME_BYTES] == 0xff);
    assert(arena[1] == (update ? 1.0f/update : 0.0f));
    unsigned char *bias = frames+MTP_ROW+2*MTP_HC_BYTES;
    for (U i=0; i<MTP_HC_BYTES; ++i) assert(bias[i] == bias_marker);
    if (update) {
        assert(!prime && !memcmp(frames+MTP_ROW, verified, MTP_HC_BYTES));
        assert(!memcmp(frames+MTP_ROW+MTP_HC_BYTES, predicted, MTP_HC_BYTES));
        // Simulate a device write. No later host upload may clobber it.
        bias_marker = (unsigned char)update;
        memset(bias, bias_marker, MTP_HC_BYTES);
    }
    if (!prime) {
        float *scores = arena+commands[MTP_COMMANDS-2].p[0];
        memset(scores, 0, MTP_ROWS*sizeof(float));
        scores[position] = 3;
        float *winner = arena+engine.winners;
        winner[0] = fault == BAD_SCORE ? INFINITY : 3;
        winner[1] = fault == BAD_TOKEN ? 0.5f : fault == LOW_TIER ? 0 : VOCAB-1-position;
        for (U i=0; i<HIDDEN; ++i) arena[engine.hidden+i] = (float)(position*HIDDEN+i);
        if (fault == BAD_HIDDEN) arena[engine.hidden+HIDDEN-1] = NAN;
    }
    return ZE_RESULT_SUCCESS;
}

// A failed assertion or a driver fault must not pass as a validation error.
#define MUST_FAIL(...) do { \
    pid_t child = fork(); \
    assert(child >= 0); \
    if (!child) { \
        assert(freopen("/dev/null", "w", stderr)); \
        __VA_ARGS__; \
        _Exit(0); \
    } \
    int status; \
    assert(waitpid(child, &status, 0) == child); \
    assert(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE); \
} while (0)

static void step(U pos, U warm) {
    update = 0;
    prime = warm;
    position = pos;
    for (U i=0; i<HIDDEN; ++i) hc[i] = (float)(i+position);
    memset(token, (int)position, MTP_ROW);
    id = UINT32_MAX;
    out[0] = out[HIDDEN] = -1;
    unsigned char *input = token;
    if (pos % 4 < 2) {
        input = bs_frames(&engine, MTP_ROW);
        assert(input == frames);
        memcpy(input, token, MTP_ROW);
    }
    bs_mtp_step(&engine, position, prime, input, hc, prime ? NULL : &id, prime ? NULL : out);
    assert(engine.cursor == position+1 && out[HIDDEN] == -1);
    if (prime) assert(id == UINT32_MAX && out[0] == -1);
    else {
        assert(id == VOCAB-1-position);
        for (U i=0; i<HIDDEN; ++i) assert(out[i] == position*HIDDEN+i);
    }
}

// One window of draft rows. Afterwards the engine is as after WINDOW primes.
static void rows_step(U pos) {
    position = pos;
    for (U i=0; i<WINDOW*HIDDEN; ++i) window_states[i] = (float)(i+pos);
    for (U j=0; j<WINDOW; ++j) memset(window_rows + j*MTP_ROW, (int)(pos+j+1), MTP_ROW);
    row_lists = 1;
    bs_mtp_prime_rows(&engine, pos, window_rows, window_states);
    assert(row_lists == 2 && engine.cursor == pos+WINDOW && engine.last_target == MTP_PRIME);
    row_lists = 0;
    assert(!memcmp(frames, window_rows + (WINDOW-1)*MTP_ROW, MTP_ROW) && frames[MTP_FRAME_BYTES] == 0xff);
    for (U i=MTP_ROW+2*MTP_HC_BYTES; i<MTP_FRAME_BYTES; ++i) assert(frames[i] == bias_marker);
}

static void check_rows(void) {
    const size_t n = sizeof(initial)/sizeof(*initial);
    bs_mtp_reset_mode(&engine, initial, n, 1);
    MUST_FAIL(rows_step(0));
    recording = MTP_PRIME_ROWS;
    engine.props.maxMemAllocSize = sizeof(staged_states);
    engine.props.timestampValidBits = 32;
    engine.timestamps = stamps;
    MUST_FAIL(engine.lists[MTP_QUAD_PRIME] = NULL; bs_mtp_record_rows(&engine));
    MUST_FAIL(engine.mtp_program[11].p[11] = 32; bs_mtp_record_rows(&engine));
    assert(bs_mtp_record_rows(&engine) == WINDOW*ROW_LAUNCHES && !engine.prime_pooled);
    assert(engine.dispatches[MTP_PRIME_ROWS] == WINDOW*ROW_LAUNCHES);
    MUST_FAIL(bs_mtp_record_rows(&engine));
    MUST_FAIL(rows_step(1));
    MUST_FAIL(bs_mtp_prime_rows(NULL, 0, window_rows, window_states));
    MUST_FAIL(bs_mtp_prime_rows(&engine, 0, NULL, window_states));
    MUST_FAIL(bs_mtp_prime_rows(&engine, 0, window_rows, NULL));
    MUST_FAIL(bs_mtp_prime_rows(&engine, 0, frames, window_states));
    MUST_FAIL(engine.chosen = KV16; rows_step(0));
    MUST_FAIL(engine.mtp_quad = 0; rows_step(0));
    MUST_FAIL(engine.mtp_quad = 2; rows_step(0));
    MUST_FAIL(engine.mtp_quad = 3; rows_step(0));
    MUST_FAIL(engine.lists[MTP_PRIME_ROWS] = NULL; rows_step(0));
    MUST_FAIL(row_lists = 1; window_states[WINDOW*HIDDEN-1] = NAN;
              bs_mtp_prime_rows(&engine, 0, window_rows, window_states));
    rows_step(0);
    // A primed window invalidates the rank snapshot, and proposals follow it.
    MUST_FAIL(bs_mtp_rank(&engine, 15, id, id));
    step(16, 0);
    step(17, 1);
    rows_step(18);
    rows_step(5); // Rows may be primed again.
    rows_step(21);
    rows_step(37);
    MUST_FAIL(rows_step(54));
    // The profile is off by default. While it is on, a window runs the twin,
    // leaves the same state and adds its ticks and queue time to the sums.
    uint64_t ticks[MTP_PREFIX+2];
    assert(twin_closed == 1 && !twin_runs && !bs_rows_profile_read(&engine, ticks));
    MUST_FAIL(bs_rows_profile(&engine, 2));
    MUST_FAIL(engine.lists[MTP_ROWS_TRACE] = NULL; bs_rows_profile(&engine, 1));
    MUST_FAIL(engine.props.timestampValidBits = 0; bs_rows_profile(&engine, 1));
    MUST_FAIL(bs_rows_profile_read(&engine, NULL));
    bs_rows_profile(&engine, 1);
    rows_step(5);
    rows_step(21);
    assert(twin_runs == 2 && bs_rows_profile_read(&engine, ticks) == 2);
    for (U i=0; i<MTP_PREFIX; ++i) assert(ticks[i] == (i == 2 || i == 8 ? 0u : 2u*WINDOW*(i+1)));
    assert(ticks[MTP_PREFIX] == 2u*WINDOW*(MTP_PREFIX+1));
    bs_rows_profile(&engine, 0);
    rows_step(37);
    assert(twin_runs == 2 && bs_rows_profile_read(&engine, ticks) == 2);
    bs_rows_profile(&engine, 1);
    assert(!bs_rows_profile_read(&engine, ticks) && !ticks[0] && !ticks[MTP_PREFIX+1]);
    bs_rows_profile(&engine, 0);
    rows_step(48); // The last window of a 65-slot context.
    MUST_FAIL(rows_step(49));
    step(63, 0);
    bs_mtp_reset(&engine, initial, n);
    MUST_FAIL(rows_step(0));
}

// The twins of the quad draft steps: the same launches with a timestamp
// before each, run only while the profile is on and from its first position.
static void check_steps(void) {
    const size_t n = sizeof(initial)/sizeof(*initial);
    uint64_t ticks[2][MTP_COMMANDS+1];
    U steps[2];
    bs_mtp_reset_mode(&engine, initial, n, 1);
    MUST_FAIL(bs_mtp_step_profile(&engine, 1, 0));
    MUST_FAIL(bs_mtp_step_profile_read(&engine, steps, ticks[0]));
    recording = MTP_FULL_TRACE;
    MUST_FAIL(engine.lists[MTP_QUAD_FULL] = NULL; bs_mtp_record_steps(&engine));
    MUST_FAIL(engine.mtp_program[0].x = 8; bs_mtp_record_steps(&engine));
    assert(bs_mtp_record_steps(&engine) == MTP_COMMANDS+MTP_PREFIX-2 && !engine.step_pooled);
    assert(engine.dispatches[MTP_FULL_TRACE] == MTP_COMMANDS-1 && engine.dispatches[MTP_PRIME_TRACE] == MTP_PREFIX-1);
    MUST_FAIL(bs_mtp_record_steps(&engine));
    // The twin of the query-free prime follows its list, here a stand-in.
    engine.lists[MTP_POOL_KV_PRIME] = engine.lists[MTP_QUAD_PRIME];
    recording = MTP_KV_PRIME_TRACE;
    trace_stamps = 0;
    assert(bs_mtp_record_steps(&engine) == MTP_COMMANDS+2*MTP_PREFIX-4);
    assert(engine.dispatches[MTP_KV_PRIME_TRACE] == MTP_PREFIX-2 && engine.step_slot[2][7] == 9);
    MUST_FAIL(bs_mtp_record_steps(&engine));
    engine.lists[MTP_POOL_KV_PRIME] = NULL;
    // So does the twin of the step with the attention kernels: one more
    // launch, inside command 12.
    engine.lists[MTP_POOL_ATTENTION] = engine.lists[MTP_QUAD_FULL];
    engine.attention = attention_scratch;
    recording = MTP_ATTENTION_TRACE;
    trace_stamps = 0;
    assert(bs_mtp_record_steps(&engine) == 2*MTP_COMMANDS+2*MTP_PREFIX-5 && scored == 1);
    assert(engine.dispatches[MTP_ATTENTION_TRACE] == MTP_COMMANDS && engine.step_slot[3][11] == 12);
    MUST_FAIL(bs_mtp_record_steps(&engine));
    engine.lists[MTP_POOL_ATTENTION] = NULL;
    engine.attention = NULL;
    MUST_FAIL(bs_mtp_step_profile(&engine, 2, 0));
    MUST_FAIL(engine.props.timestampValidBits = 0; bs_mtp_step_profile(&engine, 1, 0));
    MUST_FAIL(bs_mtp_step_profile_read(&engine, NULL, ticks[0]));
    step(0, 0);
    step(1, 1);
    assert(!trace_runs);
    // Positions before the first profiled one stay on the timed lists.
    bs_mtp_step_profile(&engine, 1, 2);
    step(1, 1);
    assert(!trace_runs);
    step(2, 0);
    step(3, 0);
    step(3, 1);
    step(4, 1);
    step(5, 1);
    bs_mtp_step_profile_read(&engine, steps, ticks[0]);
    assert(trace_runs == 5 && steps[0] == 2 && steps[1] == 3);
    for (U i=0; i<MTP_COMMANDS; ++i) {
        assert(ticks[0][i] == (i == 2 ? 0u : 2u*(i+1)));
        assert(ticks[1][i] == (i == 2 || i >= MTP_PREFIX ? 0u : 3u*(i+1)));
    }
    // Another ingress has no twin and runs its own lists.
    bs_mtp_reset(&engine, initial, n);
    step(0, 0);
    bs_mtp_reset_mode(&engine, initial, n, 1);
    bs_mtp_step_profile(&engine, 0, 0);
    step(0, 0);
    bs_mtp_step_profile_read(&engine, steps, ticks[0]);
    assert(trace_runs == 5 && steps[0] == 2 && steps[1] == 3);
    bs_mtp_step_profile(&engine, 1, 0);
    bs_mtp_step_profile_read(&engine, steps, ticks[0]);
    assert(!steps[0] && !steps[1] && !ticks[0][0] && !ticks[1][MTP_COMMANDS]);
    bs_mtp_step_profile(&engine, 0, 0);
    bs_mtp_reset(&engine, initial, n);
}

static void correct(U pos, U nth) {
    position = pos;
    prime = 0;
    update = nth;
    memcpy(hc, out, sizeof(hc));
    memset(token, (int)pos, MTP_ROW);
    unsigned char *input = token;
    if (pos%2) {
        input = bs_frames(&engine, MTP_ROW);
        memcpy(input, token, MTP_ROW);
    }
    id = UINT32_MAX;
    out[0] = out[HIDDEN] = -1;
    bs_mtp_corrected(&engine, pos, input, hc, &id, out, verified, predicted);
    assert(engine.cursor == pos+1 && id == VOCAB-1-pos && out[HIDDEN] == -1);
    for (U i=0; i<HIDDEN; ++i) assert(out[i] == pos*HIDDEN+i);
    assert(bs_mtp_rank(&engine, pos, id, id) == 1);
}

static void check_corrections(void) {
    for (U i=0; i<HIDDEN; ++i) {
        verified[i] = (float)i + 0.5f;
        predicted[i] = -(float)i - 1.0f;
    }
    MUST_FAIL(correct(0, 1));
    MUST_FAIL(bs_frames(&engine, MTP_FRAME_BYTES));
    step(0, 0);
    MUST_FAIL(correct(1, 1));
    step(1, 0);
    step(1, 0); // The first proposal was rejected. Start the next block.
    memcpy(hc, out, sizeof(hc));
    #define CORRECT bs_mtp_corrected(&engine, 2, token, hc, &id, out, verified, predicted)
    MUST_FAIL(bs_mtp_corrected(NULL, 2, token, hc, &id, out, verified, predicted));
    MUST_FAIL(bs_mtp_corrected(&engine, 2, NULL, hc, &id, out, verified, predicted));
    MUST_FAIL(bs_mtp_corrected(&engine, 2, token, NULL, &id, out, verified, predicted));
    MUST_FAIL(bs_mtp_corrected(&engine, 2, token, hc, NULL, out, verified, predicted));
    MUST_FAIL(bs_mtp_corrected(&engine, 2, token, hc, &id, NULL, verified, predicted));
    MUST_FAIL(bs_mtp_corrected(&engine, 2, token, hc, &id, out, NULL, predicted));
    MUST_FAIL(bs_mtp_corrected(&engine, 2, token, hc, &id, out, verified, NULL));
    MUST_FAIL(engine.chosen = KV16; CORRECT);
    MUST_FAIL(engine.frames = NULL; CORRECT);
    MUST_FAIL(engine.arena[0] = 0; CORRECT);
    MUST_FAIL(hc[HIDDEN-1] += 1; CORRECT);
    MUST_FAIL(verified[HIDDEN-1] = NAN; CORRECT);
    MUST_FAIL(predicted[0] = INFINITY; CORRECT);
    #undef CORRECT
    MUST_FAIL(correct(3, 1));
    MUST_FAIL(fault = BAD_HIDDEN; correct(2, 1));
    correct(2, 1);
    MUST_FAIL(correct(3, 2));
    MUST_FAIL(step(1, 0); correct(2, 2));
    // A one-token commit overwrites the tentative row. A full commit
    // repairs both rows. Neither changes the accumulated update count.
    step(2, 0);
    correct(3, 2);
    step(3, 1);
    step(4, 1);
    MUST_FAIL(correct(5, 3));
    step(5, 0);
    correct(6, 3);
    for (U pos=6; pos<63; ++pos) step(pos, 0);
    correct(63, 4);
    step(63, 0);
    MUST_FAIL(correct(64, 5));
    bs_mtp_reset_mode(&engine, initial, sizeof(initial)/sizeof(*initial), engine.mtp_quad);
    MUST_FAIL(correct(2, 1));
    step(0, 0);
    step(1, 0);
    step(1, 0);
    correct(2, 1);
}

static void check_ranks(void) {
    float *scores = arena+engine.mtp_scores, *perm = arena+engine.mtp_perm;
    // The fixture uses a reversed permutation. Physical row zero loses
    // the tie with row one because its logical ID is larger.
    assert(position == 1 && id == VOCAB-2);
    scores[0] = 3;
    scores[2] = scores[MTP_ROWS-1] = 2;
    scores[3] = -1;
    assert(bs_mtp_rank(&engine, 1, id, id) == 1);
    assert(bs_mtp_rank(&engine, 1, id, VOCAB-1) == 2);
    assert(bs_mtp_rank(&engine, 1, id, VOCAB-MTP_ROWS) == 3);
    assert(bs_mtp_rank(&engine, 1, id, VOCAB-3) == 4);
    assert(bs_mtp_rank(&engine, 1, id, VOCAB-4) == MTP_ROWS);
    assert(bs_mtp_rank(&engine, 1, id, VOCAB-MTP_ROWS-1) == 0);
    assert(bs_mtp_rank(&engine, 1, id, 0) == 0);
    MUST_FAIL(bs_mtp_rank(NULL, 1, id, id));
    MUST_FAIL(bs_mtp_rank(&engine, 0, id, id));
    MUST_FAIL(bs_mtp_rank(&engine, 2, id, id));
    MUST_FAIL(bs_mtp_rank(&engine, 64, id, id));
    MUST_FAIL(bs_mtp_rank(&engine, 1, id, VOCAB));
    MUST_FAIL(bs_mtp_rank(&engine, 1, VOCAB, id));
    MUST_FAIL(bs_mtp_rank(&engine, 1, VOCAB-1, id));
    MUST_FAIL(engine.chosen = KV16; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(engine.mtp_scores = ARENA-MTP_ROWS+1; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(engine.mtp_perm = ARENA-VOCAB+1; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(perm[id] = NAN; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(perm[1] = -1; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(perm[1] = VOCAB; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(perm[1] = 0.5f; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(perm[1] = perm[0]; bs_mtp_rank(&engine, 1, id, 0));
    MUST_FAIL(scores[7] = NAN; bs_mtp_rank(&engine, 1, id, 0));
    MUST_FAIL(scores[8] = INFINITY; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(scores[9] = 3; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(scores[2] = 4; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(arena[engine.winners] = 2; bs_mtp_rank(&engine, 1, id, id));
    MUST_FAIL(arena[engine.winners+1] = 0; bs_mtp_rank(&engine, 1, id, id));
}

int main(void) {
    U header[5];
    assert(fread(header, sizeof(U), 5, stdin) == 5);
    engine.hidden = header[0];
    engine.winners = header[1];
    engine.count = header[4];
    assert(header[2] == MTP_COMMANDS && header[3] == MTP_PREFIX && engine.count == 20);
    for (U i=0; i<engine.count; ++i) {
        U m[4];
        assert(fread(m, sizeof(U), 4, stdin) == 4);
        engine.matrices[i] = (Matrix){&engine.matrices[i], m[0], m[1], m[2], m[3],
                                      (U)packed_row_bytes(m[0], m[1])};
    }
    assert(fread(commands, sizeof(Command), MTP_COMMANDS, stdin) == MTP_COMMANDS);
    assert(fgetc(stdin) == EOF);
    engine.arena = arena;
    engine.params = params;
    engine.frames = frames;
    memset(frames, 0xff, sizeof(frames));
    recording = MTP_FULL;
    #define RECORD bs_mtp_record(&engine, 0, MTP_COMMANDS, commands)
    MUST_FAIL(commands[0].x = 8; RECORD);
    MUST_FAIL(commands[1].weight = engine.count; RECORD);
    MUST_FAIL(commands[2].p[0] -= 4096; RECORD);
    MUST_FAIL(commands[2].p[4] = 1; RECORD);
    MUST_FAIL(commands[11].p[14] = 1; RECORD);
    MUST_FAIL(commands[12].p[3]++; RECORD);
    MUST_FAIL(commands[22].p[9] = ARENA; RECORD);
    MUST_FAIL(commands[24].y = 1; RECORD);
    MUST_FAIL(commands[39].p[6] = 0; RECORD);
    MUST_FAIL(engine.context = 131; RECORD); // The fixture holds 65 K/V rows.
    MUST_FAIL(bs_mtp_record(&engine, 1, MTP_PREFIX-1, commands));
    #define BOTH bs_mtp_record_both(&engine, 0, MTP_COMMANDS, commands)
    MUST_FAIL(commands[1].p[13] = 1; BOTH);
    MUST_FAIL(commands[2].p[8] = 1; BOTH);
    MUST_FAIL(commands[1].p[6]--; BOTH);
    MUST_FAIL(engine.matrices[commands[1].weight].stride--; BOTH);
    MUST_FAIL(commands[0].p[1] = engine.hidden; commands[1].p[0] = engine.hidden;
              commands[2].p[0] = engine.hidden+8192; BOTH);
    record_both = 1;
    assert(BOTH == MTP_COMMANDS-1);
    assert(engine.dispatches[MTP_FULL] == MTP_COMMANDS &&
           engine.dispatches[MTP_QUAD_FULL] == MTP_COMMANDS-1);
    MUST_FAIL(BOTH);
    #undef BOTH
    MUST_FAIL(RECORD);
    #undef RECORD
    recording = MTP_PRIME;
    MUST_FAIL(commands[11].p[3]++; bs_mtp_record(&engine, 1, MTP_PREFIX, commands));
    assert(bs_mtp_record_both(&engine, 1, MTP_PREFIX, commands) == MTP_PREFIX-1);
    assert(engine.dispatches[MTP_PRIME] == MTP_PREFIX &&
           engine.dispatches[MTP_QUAD_PRIME] == MTP_PREFIX-1);
    record_both = 0;
    MUST_FAIL(bs_frames(&engine, MTP_ROW));
    MUST_FAIL(bs_mtp_step(&engine, 0, 0, token, hc, &id, out));
    assert(engine.mtp_perm+VOCAB <= sizeof(initial)/sizeof(*initial));
    for (U i=0; i<VOCAB; ++i) initial[engine.mtp_perm+i] = (float)(VOCAB-1-i);
    MUST_FAIL(bs_mtp_reset(&engine, initial, 2));
    bs_mtp_reset(&engine, initial, sizeof(initial)/sizeof(*initial));
    MUST_FAIL(bs_frames(&engine, MTP_ROW-1));
    MUST_FAIL(bs_frames(&engine, MTP_ROW+1));
    MUST_FAIL(bs_frames(&engine, 3*FRAME));
    MUST_FAIL(engine.lists[MTP_PRIME] = NULL; bs_frames(&engine, MTP_ROW));
    MUST_FAIL(engine.chosen = MTP_PRIME; bs_frames(&engine, MTP_ROW));
    MUST_FAIL(step(1, 0));
    MUST_FAIL(bs_mtp_step(&engine, 0, 1, token, hc, &id, out));
    MUST_FAIL(bs_mtp_step(&engine, 0, 0, token, hc, NULL, NULL));
    MUST_FAIL(hc[1] = NAN; bs_mtp_step(&engine, 0, 0, token, hc, &id, out));
    MUST_FAIL(fault = BAD_SCORE; step(0, 0));
    MUST_FAIL(fault = BAD_TOKEN; step(0, 0));
    MUST_FAIL(fault = BAD_HIDDEN; step(0, 0));
    MUST_FAIL(fault = LOW_TIER; step(0, 0));
    step(0, 0);
    assert(bs_mtp_rank(&engine, 0, id, id) == 1);
    step(1, 0);
    check_ranks();
    // Even if the cursor, logits and winner still agree, a KV-only
    // submission at the same position must invalidate the snapshot.
    step(1, 1);
    MUST_FAIL(bs_mtp_rank(&engine, 1, VOCAB-2, VOCAB-2));
    step(2, 0);
    step(1, 1);
    MUST_FAIL(bs_mtp_rank(&engine, 1, VOCAB-2, VOCAB-2));
    MUST_FAIL(step(3, 0));
    for (U i=2; i<64; ++i) step(i, i%2);
    MUST_FAIL(step(64, 0));
    step(63, 0);
    assert(bs_mtp_rank(&engine, 63, id, id) == 1);
    bs_mtp_reset(&engine, initial, sizeof(initial)/sizeof(*initial));
    MUST_FAIL(bs_mtp_rank(&engine, 63, id, id));
    check_corrections();
    MUST_FAIL(bs_mtp_reset_mode(&engine, initial, sizeof(initial)/sizeof(*initial), 2));
    MUST_FAIL(engine.lists[MTP_QUAD_PRIME] = NULL;
              bs_mtp_reset_mode(&engine, initial, sizeof(initial)/sizeof(*initial), 1));
    bs_mtp_reset_mode(&engine, initial, sizeof(initial)/sizeof(*initial), 1);
    assert(engine.mtp_quad == 1 && engine.cursor == 0);
    step(0, 0);
    step(1, 0);
    check_ranks();
    step(1, 1);
    MUST_FAIL(bs_mtp_rank(&engine, 1, VOCAB-2, VOCAB-2));
    step(2, 0);
    step(1, 1);
    MUST_FAIL(step(3, 0));
    bs_mtp_reset_mode(&engine, initial, sizeof(initial)/sizeof(*initial), 1);
    check_corrections();
    bs_mtp_reset(&engine, initial, sizeof(initial)/sizeof(*initial));
    assert(!engine.mtp_quad && !engine.cursor);
    step(0, 0);
    // A 131-slot context moves the last draft position from 63 to 129.
    MUST_FAIL(bs_context(&engine, 131, 0));
    engine.context = 131;
    bs_mtp_reset(&engine, initial, sizeof(initial)/sizeof(*initial));
    for (U i=0; i<129; ++i) step(i, i%2);
    MUST_FAIL(engine.context = 0; step(64, 0));
    correct(129, 1);
    MUST_FAIL(step(130, 0));
    MUST_FAIL(bs_mtp_rank(&engine, 130, id, id));
    MUST_FAIL(engine.context = 0; bs_mtp_rank(&engine, 129, id, id));
    MUST_FAIL(correct(130, 2));
    engine.context = 0;
    check_rows();
    check_steps();
    puts("Verified both native MTP ingress lists, high-tier ranks, correction, priming, rows and rollback.");
    return 0;
}
