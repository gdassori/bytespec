// Included once in the pinned CPU dispatcher. One worker and one context only.
#include <stdint.h>
#include <time.h>

struct bs_event {
    uint64_t ns;
    const char *op;
    const char *format;
    const char *weight;
    unsigned active, slots;
};

static struct bs_event bs_events[32768];
static char bs_names[32768][GGML_MAX_NAME];
static int bs_count;
static int bs_enabled;

void bs_reset(int enabled);
int bs_finish(void);
const struct bs_event *bs_event_at(int index);

void bs_reset(int enabled) {
    bs_count = 0;
    bs_enabled = enabled;
}

int bs_finish(void) {
    bs_enabled = 0;
    return bs_count;
}

const struct bs_event *bs_event_at(int index) {
    return &bs_events[index];
}

static uint64_t bs_clock(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) abort();
    return (uint64_t) ts.tv_sec * UINT64_C(1000000000) + (uint64_t) ts.tv_nsec;
}

static void bs_record(struct ggml_tensor *node, uint64_t ns) {
    if (bs_count < 0 || bs_count >= (int) (sizeof(bs_events) / sizeof(bs_events[0]))) {
        bs_count = -1;
        return;
    }
    struct bs_event *e = &bs_events[bs_count++];
    const struct ggml_tensor *w = node->src[0];
    e->ns = ns;
    e->op = ggml_op_name(node->op);
    e->format = w ? ggml_type_name(w->type) : "none";
    e->weight = "";
    e->active = e->slots = 0;
    if (w && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID ||
              node->op == GGML_OP_GET_ROWS)) {
        char *name = bs_names[bs_count - 1];
        memcpy(name, w->view_src ? w->view_src->name : w->name, GGML_MAX_NAME);
        name[GGML_MAX_NAME - 1] = 0;
        e->weight = name;
    }
    // The fork masks the inactive stack's slots with negative expert IDs.
    if (node->op == GGML_OP_MUL_MAT_ID) {
        const struct ggml_tensor *ids = node->src[2];
        if (ids && ids->type == GGML_TYPE_I32 && ids->data && ids->ne[0] <= 1024 &&
            ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1) {
            for (int i = 0; i < ids->ne[0]; ++i) {
                int32_t id;
                memcpy(&id, (const char *) ids->data + i * ids->nb[0], sizeof(id));
                e->active += id >= 0;
                e->slots++;
            }
        }
    }
}
