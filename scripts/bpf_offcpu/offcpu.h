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

/* Bitmask of task states captured when a thread leaves the CPU. */
#define OFFCPU_STATE_RUNNING         (1U << 0) /* TASK_RUNNING (0): preempted / runqueue wait */
#define OFFCPU_STATE_INTERRUPTIBLE   (1U << 1) /* TASK_INTERRUPTIBLE (1): socket, futex, epoll, sleep */
#define OFFCPU_STATE_UNINTERRUPTIBLE (1U << 2) /* TASK_UNINTERRUPTIBLE (2): disk I/O, kernel mutex, page fault */
#define OFFCPU_STATE_OTHER           (1U << 3) /* Other sleep/stopped states */
#define OFFCPU_STATE_ALL             (OFFCPU_STATE_RUNNING | OFFCPU_STATE_INTERRUPTIBLE | \
                                      OFFCPU_STATE_UNINTERRUPTIBLE | OFFCPU_STATE_OTHER)

struct offcpu_cfg {
    __u64 min_block_ns;
    __u64 max_block_ns; /* 0 = unlimited */
    __u32 state_mask;
    __u32 filter_pids;  /* 1 = only profile TGIDs present in pid_filter map */
};

struct offcpu_start_val {
    __u64 start_ns;
    __u32 tgid;
    __s32 kernel_stack_id;
    __s32 user_stack_id;
    char comm[OFFCPU_TASK_COMM_LEN];
};

struct offcpu_key {
    __u32 tgid;
    __s32 kernel_stack_id;
    __s32 user_stack_id;
    char comm[OFFCPU_TASK_COMM_LEN];
};

#endif /* __OFFCPU_H */
