/*
 * Copyright (C) 2026 gProfiler Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <linux/types.h>

#include "offcpu.h"

/*
 * Stable ABI layout of tracepoint `sched:sched_switch`
 * (/sys/kernel/debug/tracing/events/sched/sched_switch/format).
 */
struct sched_switch_tp_args {
    __u64 _pad;
    char prev_comm[16];
    __s32 prev_pid;
    __s32 prev_prio;
    __s64 prev_state;
    char next_comm[16];
    __s32 next_pid;
    __s32 next_prio;
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct offcpu_cfg);
} cfg_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, OFFCPU_MAX_PID_FILTERS);
    __type(key, __u32);
    __type(value, __u8);
} pid_filter SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 65536);
    __type(key, __u32);
    __type(value, struct offcpu_start_val);
} start_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_STACK_TRACE);
    __uint(key_size, sizeof(__u32));
    __uint(value_size, OFFCPU_MAX_STACK_DEPTH * sizeof(__u64));
    __uint(max_entries, 16384);
} stack_traces SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 32768);
    __type(key, struct offcpu_key);
    __type(value, __u64);
} counts_map SEC(".maps");

static __always_inline __u32 classify_prev_state(__s64 prev_state)
{
    /* Ignore exiting/dead tasks (EXIT_DEAD=0x10, EXIT_ZOMBIE=0x20, TASK_DEAD=0x80). */
    if (prev_state & 0xb0)
        return 0;
    if (prev_state == 0)
        return OFFCPU_STATE_RUNNING;
    if (prev_state & 0x02)
        return OFFCPU_STATE_UNINTERRUPTIBLE;
    if (prev_state & 0x01)
        return OFFCPU_STATE_INTERRUPTIBLE;
    return OFFCPU_STATE_OTHER;
}

SEC("tp/sched/sched_switch")
int handle_sched_switch(struct sched_switch_tp_args *ctx)
{
    const __u32 zero = 0;
    struct offcpu_cfg *cfg = bpf_map_lookup_elem(&cfg_map, &zero);
    if (!cfg)
        return 0;

    __u64 now = bpf_ktime_get_ns();

    /* 1. Record switch-out of current (`prev`) task. */
    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 prev_tgid = (__u32)(pid_tgid >> 32);
    __u32 prev_tid = (__u32)pid_tgid;

    if (prev_tgid != 0 && prev_tid != 0) {
        __u32 state_bit = classify_prev_state(ctx->prev_state);
        if (state_bit & cfg->state_mask) {
            int allowed = 1;
            if (cfg->filter_pids) {
                __u8 *found = bpf_map_lookup_elem(&pid_filter, &prev_tgid);
                if (!found)
                    allowed = 0;
            }
            if (allowed) {
                struct offcpu_start_val sv = {0};
                sv.start_ns = now;
                sv.tgid = prev_tgid;
                sv.kernel_stack_id = bpf_get_stackid(ctx, &stack_traces, BPF_F_REUSE_STACKID);
                sv.user_stack_id = bpf_get_stackid(ctx, &stack_traces, BPF_F_USER_STACK | BPF_F_REUSE_STACKID);
                bpf_get_current_comm(&sv.comm, sizeof(sv.comm));
                bpf_map_update_elem(&start_map, &prev_tid, &sv, BPF_ANY);
            }
        }
    }

    /* 2. Complete off-CPU interval for incoming (`next`) task. */
    __u32 next_tid = (__u32)ctx->next_pid;
    if (next_tid == 0)
        return 0;

    struct offcpu_start_val *sv = bpf_map_lookup_elem(&start_map, &next_tid);
    if (!sv)
        return 0;

    __u64 start_ns = sv->start_ns;
    struct offcpu_key key = {0};
    key.tgid = sv->tgid;
    key.kernel_stack_id = sv->kernel_stack_id;
    key.user_stack_id = sv->user_stack_id;
    __builtin_memcpy(key.comm, sv->comm, sizeof(key.comm));

    bpf_map_delete_elem(&start_map, &next_tid);

    if (now <= start_ns)
        return 0;

    __u64 delta = now - start_ns;
    if (delta < cfg->min_block_ns)
        return 0;
    if (cfg->max_block_ns > 0 && delta > cfg->max_block_ns)
        return 0;

    __u64 *total = bpf_map_lookup_elem(&counts_map, &key);
    if (total) {
        __sync_fetch_and_add(total, delta);
    } else {
        bpf_map_update_elem(&counts_map, &key, &delta, BPF_ANY);
    }

    return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
