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
#include <linux/ptrace.h>
#include <bpf/bpf_helpers.h>
#include <linux/types.h>

#include "offcpu.h"

#if defined(__TARGET_ARCH_x86)
typedef struct pt_regs offcpu_pt_regs;
#define GO_ABI_ARG1(ctx) ((ctx)->rax)
#define GO_ABI_ARG2(ctx) ((ctx)->rbx)
#define GO_ABI_ARG3(ctx) ((ctx)->rcx)
#elif defined(__TARGET_ARCH_arm64)
typedef struct user_pt_regs offcpu_pt_regs;
#define GO_ABI_ARG1(ctx) ((ctx)->regs[0])
#define GO_ABI_ARG2(ctx) ((ctx)->regs[1])
#define GO_ABI_ARG3(ctx) ((ctx)->regs[2])
#else
typedef void offcpu_pt_regs;
#define GO_ABI_ARG1(ctx) 0ULL
#define GO_ABI_ARG2(ctx) 0ULL
#define GO_ABI_ARG3(ctx) 0ULL
#endif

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
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, OFFCPU_MAX_CGROUP_FILTERS);
    __type(key, __u64);
    __type(value, __u8);
} cgroup_filter SEC(".maps");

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

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 16384);
    __type(key, __u32);
    __type(value, struct go_pending_val);
} go_pending_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 65536);
    __type(key, struct go_io_key);
    __type(value, struct go_io_val);
} go_io_start_map SEC(".maps");

static __always_inline int is_cgroup_allowed(struct offcpu_cfg *cfg)
{
    if (cfg->cgroup_filter_mode == OFFCPU_CGROUP_FILTER_NONE)
        return 1;
    __u64 cg_id = bpf_get_current_cgroup_id();
    __u8 *found = bpf_map_lookup_elem(&cgroup_filter, &cg_id);
    if (cfg->cgroup_filter_mode == OFFCPU_CGROUP_FILTER_ALLOW)
        return found != 0;
    if (cfg->cgroup_filter_mode == OFFCPU_CGROUP_FILTER_DENY)
        return found == 0;
    return 1;
}

static __always_inline int is_tgid_allowed(struct offcpu_cfg *cfg, __u32 tgid)
{
    if (!is_cgroup_allowed(cfg))
        return 0;
    if (!cfg->filter_pids)
        return 1;
    __u8 *found = bpf_map_lookup_elem(&pid_filter, &tgid);
    return found != 0;
}

static __always_inline void record_offcpu_delta(struct offcpu_cfg *cfg, struct offcpu_key *key, __u64 delta)
{
    if (delta < cfg->min_block_ns)
        return;
    if (cfg->max_block_ns > 0 && delta > cfg->max_block_ns)
        return;

    __u64 *total = bpf_map_lookup_elem(&counts_map, key);
    if (total) {
        __sync_fetch_and_add(total, delta);
    } else {
        bpf_map_update_elem(&counts_map, key, &delta, BPF_ANY);
    }
}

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
        if ((state_bit & cfg->state_mask) && is_tgid_allowed(cfg, prev_tgid)) {
            struct offcpu_start_val sv = {0};
            sv.start_ns = now;
            sv.tgid = prev_tgid;
            sv.kernel_stack_id = bpf_get_stackid(ctx, &stack_traces, BPF_F_REUSE_STACKID);
            sv.user_stack_id = bpf_get_stackid(ctx, &stack_traces, BPF_F_USER_STACK | BPF_F_REUSE_STACKID);
            bpf_get_current_comm(&sv.comm, sizeof(sv.comm));
            bpf_map_update_elem(&start_map, &prev_tid, &sv, BPF_ANY);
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
    key.reason = OFFCPU_REASON_SCHED;
    key.kernel_stack_id = sv->kernel_stack_id;
    key.user_stack_id = sv->user_stack_id;
    __builtin_memcpy(key.comm, sv->comm, sizeof(key.comm));

    bpf_map_delete_elem(&start_map, &next_tid);

    if (now <= start_ns)
        return 0;

    record_offcpu_delta(cfg, &key, now - start_ns);
    return 0;
}

/*
 * Go runtime netpoll I/O tracking (entry-only uprobes, zero uretprobes — safe with Go stack growth).
 *
 * 1. runtime.netpollblock(pd *pollDesc, mode int32, waitio bool):
 *    Captures the blocking goroutine's full user stack and stages (pd, mode) per OS tid.
 * 2. runtime.netpollblockcommit(gp *g, gpp unsafe.Pointer):
 *    Fires on the same OS tid ONLY if the goroutine actually parks (eliminating fast-path false positives),
 *    promoting the staged entry into go_io_start_map[(tgid, mode, pd)].
 * 3. runtime.netpollready(toRun *gList, pd *pollDesc, mode int32) /
 *    runtime.netpolldeadlineimpl(pd *pollDesc, ...) / internal/poll.runtime_pollUnblock(pd *pollDesc):
 *    Completes the Go I/O wait interval and attributes it to the original goroutine stack.
 */
static __always_inline void finish_go_io(struct offcpu_cfg *cfg, __u32 tgid, __u64 pd, __u32 mode, __u64 now)
{
    struct go_io_key ik = {0};
    ik.tgid = tgid;
    ik.mode = mode;
    ik.pd = pd;

    struct go_io_val *iv = bpf_map_lookup_elem(&go_io_start_map, &ik);
    if (!iv)
        return;

    __u64 start_ns = iv->start_ns;
    struct offcpu_key key = {0};
    key.tgid = tgid;
    key.reason = (mode == 'w') ? OFFCPU_REASON_GO_NET_WRITE : OFFCPU_REASON_GO_NET_READ;
    key.kernel_stack_id = -1;
    key.user_stack_id = iv->user_stack_id;
    __builtin_memcpy(key.comm, iv->comm, sizeof(key.comm));

    bpf_map_delete_elem(&go_io_start_map, &ik);

    if (now <= start_ns)
        return;

    record_offcpu_delta(cfg, &key, now - start_ns);
}

SEC("uprobe")
int handle_go_netpollblock(offcpu_pt_regs *ctx)
{
    const __u32 zero = 0;
    struct offcpu_cfg *cfg = bpf_map_lookup_elem(&cfg_map, &zero);
    if (!cfg)
        return 0;

    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 tgid = (__u32)(pid_tgid >> 32);
    __u32 tid = (__u32)pid_tgid;
    if (tgid == 0 || tid == 0 || !is_tgid_allowed(cfg, tgid))
        return 0;

    __u64 pd = (__u64)GO_ABI_ARG1(ctx);
    __u32 mode = (__u32)GO_ABI_ARG2(ctx);
    if (pd == 0 || (mode != 'r' && mode != 'w'))
        return 0;

    struct go_pending_val pv = {0};
    pv.start_ns = bpf_ktime_get_ns();
    pv.pd = pd;
    pv.tgid = tgid;
    pv.mode = mode;
    pv.user_stack_id = bpf_get_stackid(ctx, &stack_traces, BPF_F_USER_STACK | BPF_F_REUSE_STACKID);
    bpf_get_current_comm(&pv.comm, sizeof(pv.comm));

    bpf_map_update_elem(&go_pending_map, &tid, &pv, BPF_ANY);
    return 0;
}

SEC("uprobe")
int handle_go_netpollblockcommit(offcpu_pt_regs *ctx)
{
    (void)ctx;
    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 tgid = (__u32)(pid_tgid >> 32);
    __u32 tid = (__u32)pid_tgid;

    struct go_pending_val *pv = bpf_map_lookup_elem(&go_pending_map, &tid);
    if (!pv)
        return 0;

    if (pv->tgid == tgid) {
        struct go_io_key ik = {0};
        ik.tgid = tgid;
        ik.mode = pv->mode;
        ik.pd = pv->pd;

        struct go_io_val iv = {0};
        iv.start_ns = pv->start_ns;
        iv.user_stack_id = pv->user_stack_id;
        __builtin_memcpy(iv.comm, pv->comm, sizeof(iv.comm));

        bpf_map_update_elem(&go_io_start_map, &ik, &iv, BPF_ANY);
    }

    bpf_map_delete_elem(&go_pending_map, &tid);
    return 0;
}

SEC("uprobe")
int handle_go_netpollready(offcpu_pt_regs *ctx)
{
    const __u32 zero = 0;
    struct offcpu_cfg *cfg = bpf_map_lookup_elem(&cfg_map, &zero);
    if (!cfg)
        return 0;

    __u32 tgid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    if (tgid == 0)
        return 0;

    __u64 pd = (__u64)GO_ABI_ARG2(ctx);
    __u32 mode = (__u32)GO_ABI_ARG3(ctx);
    if (pd == 0)
        return 0;

    __u64 now = bpf_ktime_get_ns();
    if (mode == 'r' || mode == ('r' + 'w'))
        finish_go_io(cfg, tgid, pd, 'r', now);
    if (mode == 'w' || mode == ('r' + 'w'))
        finish_go_io(cfg, tgid, pd, 'w', now);
    return 0;
}

SEC("uprobe")
int handle_go_netpollunblock_pd(offcpu_pt_regs *ctx)
{
    const __u32 zero = 0;
    struct offcpu_cfg *cfg = bpf_map_lookup_elem(&cfg_map, &zero);
    if (!cfg)
        return 0;

    __u32 tgid = (__u32)(bpf_get_current_pid_tgid() >> 32);
    if (tgid == 0)
        return 0;

    __u64 pd = (__u64)GO_ABI_ARG1(ctx);
    if (pd == 0)
        return 0;

    __u64 now = bpf_ktime_get_ns();
    finish_go_io(cfg, tgid, pd, 'r', now);
    finish_go_io(cfg, tgid, pd, 'w', now);
    return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
