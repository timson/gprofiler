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
#ifndef __OFFCPU_H
#define __OFFCPU_H

#define OFFCPU_TASK_COMM_LEN 16
#define OFFCPU_MAX_STACK_DEPTH 127
#define OFFCPU_MAX_PID_FILTERS 1024
#define OFFCPU_MAX_CGROUP_FILTERS 4096
#define OFFCPU_MAX_GO_BINARIES 16

/* Cgroup v2 filtering modes for offcpu_cfg.cgroup_filter_mode. */
#define OFFCPU_CGROUP_FILTER_NONE  0U /* no cgroup filtering */
#define OFFCPU_CGROUP_FILTER_ALLOW 1U /* ONLY profile tasks whose cgroup_id is in cgroup_filter */
#define OFFCPU_CGROUP_FILTER_DENY  2U /* SKIP tasks whose cgroup_id is in cgroup_filter */

/* Bitmask of task states captured when a thread leaves the CPU. */
#define OFFCPU_STATE_RUNNING         (1U << 0) /* TASK_RUNNING (0): preempted / runqueue wait */
#define OFFCPU_STATE_INTERRUPTIBLE   (1U << 1) /* TASK_INTERRUPTIBLE (1): socket, futex, epoll, sleep */
#define OFFCPU_STATE_UNINTERRUPTIBLE (1U << 2) /* TASK_UNINTERRUPTIBLE (2): disk I/O, kernel mutex, page fault */
#define OFFCPU_STATE_OTHER           (1U << 3) /* Other sleep/stopped states */
#define OFFCPU_STATE_ALL             (OFFCPU_STATE_RUNNING | OFFCPU_STATE_INTERRUPTIBLE | \
                                      OFFCPU_STATE_UNINTERRUPTIBLE | OFFCPU_STATE_OTHER)

/* Source/reason tag stored in offcpu_key.reason. */
#define OFFCPU_REASON_SCHED        0U /* kernel sched_switch off-CPU */
#define OFFCPU_REASON_GO_NET_READ  1U /* Go runtime.netpollblock mode='r' */
#define OFFCPU_REASON_GO_NET_WRITE 2U /* Go runtime.netpollblock mode='w' */

struct offcpu_cfg {
    __u64 min_block_ns;
    __u64 max_block_ns; /* 0 = unlimited */
    __u32 state_mask;
    __u32 filter_pids;        /* 1 = only profile TGIDs present in pid_filter map */
    __u32 cgroup_filter_mode; /* OFFCPU_CGROUP_FILTER_* */
    __u32 _pad;
};

struct offcpu_start_val {
    __u64 start_ns;
    __u32 tgid;
    __s32 kernel_stack_id;
    __s32 user_stack_id;
    char comm[OFFCPU_TASK_COMM_LEN];
};

struct go_pending_val {
    __u64 start_ns;
    __u64 pd;
    __u32 tgid;
    __u32 mode; /* 'r' (0x72) or 'w' (0x77) */
    __s32 user_stack_id;
    char comm[OFFCPU_TASK_COMM_LEN];
};

struct go_io_key {
    __u32 tgid;
    __u32 mode; /* 'r' (0x72) or 'w' (0x77) */
    __u64 pd;
};

struct go_io_val {
    __u64 start_ns;
    __s32 user_stack_id;
    char comm[OFFCPU_TASK_COMM_LEN];
};

struct offcpu_key {
    __u32 tgid;
    __u32 reason;
    __s32 kernel_stack_id;
    __s32 user_stack_id;
    char comm[OFFCPU_TASK_COMM_LEN];
};

#endif /* __OFFCPU_H */
