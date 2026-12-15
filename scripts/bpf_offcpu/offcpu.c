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
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include "offcpu.h"
#include "offcpu.skel.h"

struct go_attached_binary {
    dev_t dev;
    ino_t ino;
    struct bpf_link *links[5];
};

static struct go_attached_binary g_go_binaries[OFFCPU_MAX_GO_BINARIES];
static size_t g_go_binary_count = 0;

static void destroy_go_links(void)
{
    for (size_t i = 0; i < g_go_binary_count; i++) {
        for (int j = 0; j < 5; j++) {
            if (g_go_binaries[i].links[j]) {
                bpf_link__destroy(g_go_binaries[i].links[j]);
                g_go_binaries[i].links[j] = NULL;
            }
        }
    }
    g_go_binary_count = 0;
}

static bool is_go_binary_attached(dev_t dev, ino_t ino)
{
    for (size_t i = 0; i < g_go_binary_count; i++) {
        if (g_go_binaries[i].dev == dev && g_go_binaries[i].ino == ino)
            return true;
    }
    return false;
}

static void sync_go_probes(struct offcpu_bpf *obj, const char *probes_file, bool verbose)
{
    if (!probes_file || !probes_file[0])
        return;

    FILE *fp = fopen(probes_file, "r");
    if (!fp)
        return;

    char line[4096];
    while (fgets(line, sizeof(line), fp) != NULL && g_go_binary_count < OFFCPU_MAX_GO_BINARIES) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = '\0';
        if (len == 0 || line[0] == '#')
            continue;

        char *saveptr = NULL;
        char *bin_path = strtok_r(line, "\t", &saveptr);
        char *s_block = strtok_r(NULL, "\t", &saveptr);
        char *s_commit = strtok_r(NULL, "\t", &saveptr);
        char *s_ready = strtok_r(NULL, "\t", &saveptr);
        char *s_deadline = strtok_r(NULL, "\t", &saveptr);
        char *s_unblock = strtok_r(NULL, "\t", &saveptr);
        if (!bin_path || !s_block || !s_commit || !s_ready)
            continue;

        unsigned long long off_block = strtoull(s_block, NULL, 16);
        unsigned long long off_commit = strtoull(s_commit, NULL, 16);
        unsigned long long off_ready = strtoull(s_ready, NULL, 16);
        unsigned long long off_deadline = s_deadline ? strtoull(s_deadline, NULL, 16) : 0ULL;
        unsigned long long off_unblock = s_unblock ? strtoull(s_unblock, NULL, 16) : 0ULL;
        if (off_block == 0 || off_commit == 0 || off_ready == 0)
            continue;

        struct stat st;
        if (stat(bin_path, &st) != 0)
            continue;
        if (is_go_binary_attached(st.st_dev, st.st_ino))
            continue;

        struct bpf_link *l_block =
            bpf_program__attach_uprobe(obj->progs.handle_go_netpollblock, false, -1, bin_path, (size_t)off_block);
        struct bpf_link *l_commit =
            bpf_program__attach_uprobe(obj->progs.handle_go_netpollblockcommit, false, -1, bin_path, (size_t)off_commit);
        struct bpf_link *l_ready =
            bpf_program__attach_uprobe(obj->progs.handle_go_netpollready, false, -1, bin_path, (size_t)off_ready);

        if (libbpf_get_error(l_block) || libbpf_get_error(l_commit) || libbpf_get_error(l_ready)) {
            if (verbose)
                fprintf(stderr, "warning: failed to attach Go netpoll uprobes to %s\n", bin_path);
            if (!libbpf_get_error(l_block))
                bpf_link__destroy(l_block);
            if (!libbpf_get_error(l_commit))
                bpf_link__destroy(l_commit);
            if (!libbpf_get_error(l_ready))
                bpf_link__destroy(l_ready);
            continue;
        }

        struct bpf_link *l_deadline = NULL;
        if (off_deadline != 0) {
            struct bpf_link *tmp = bpf_program__attach_uprobe(
                obj->progs.handle_go_netpollunblock_pd, false, -1, bin_path, (size_t)off_deadline);
            if (!libbpf_get_error(tmp))
                l_deadline = tmp;
        }

        struct bpf_link *l_unblock = NULL;
        if (off_unblock != 0) {
            struct bpf_link *tmp = bpf_program__attach_uprobe(
                obj->progs.handle_go_netpollunblock_pd, false, -1, bin_path, (size_t)off_unblock);
            if (!libbpf_get_error(tmp))
                l_unblock = tmp;
        }

        struct go_attached_binary *slot = &g_go_binaries[g_go_binary_count++];
        slot->dev = st.st_dev;
        slot->ino = st.st_ino;
        slot->links[0] = l_block;
        slot->links[1] = l_commit;
        slot->links[2] = l_ready;
        slot->links[3] = l_deadline;
        slot->links[4] = l_unblock;

        if (verbose) {
            fprintf(stderr, "attached Go netpoll uprobes to %s (block=0x%llx commit=0x%llx ready=0x%llx)\n",
                    bin_path, off_block, off_commit, off_ready);
        }
    }

    fclose(fp);
}

static int cmp_u64(const void *a, const void *b)
{
    __u64 va = *(const __u64 *)a;
    __u64 vb = *(const __u64 *)b;
    return (va < vb) ? -1 : (va > vb) ? 1 : 0;
}

static void sync_cgroup_filter(int cgroup_fd, const char *filter_file, bool verbose)
{
    if (!filter_file || !filter_file[0] || cgroup_fd < 0)
        return;

    FILE *fp = fopen(filter_file, "r");
    if (!fp)
        return;

    size_t cap = 256;
    size_t count = 0;
    __u64 *new_ids = malloc(cap * sizeof(*new_ids));
    if (!new_ids) {
        fclose(fp);
        return;
    }

    char line[128];
    while (fgets(line, sizeof(line), fp) != NULL && count < OFFCPU_MAX_CGROUP_FILTERS) {
        char *p = line;
        while (*p == ' ' || *p == '\t')
            p++;
        if (*p == '\0' || *p == '\n' || *p == '#')
            continue;
        unsigned long long val = strtoull(p, NULL, 10);
        if (val == 0)
            continue;
        if (count == cap) {
            cap *= 2;
            __u64 *grown = realloc(new_ids, cap * sizeof(*new_ids));
            if (!grown)
                break;
            new_ids = grown;
        }
        new_ids[count++] = (__u64)val;
    }
    fclose(fp);

    if (count > 1)
        qsort(new_ids, count, sizeof(*new_ids), cmp_u64);

    /* Insert all current IDs first so there is zero blind window. */
    __u8 one = 1;
    for (size_t i = 0; i < count; i++) {
        bpf_map_update_elem(cgroup_fd, &new_ids[i], &one, BPF_ANY);
    }

    /* Collect stale keys and remove them from the map. */
    size_t stale_cap = 256;
    size_t stale_count = 0;
    __u64 *stale = malloc(stale_cap * sizeof(*stale));
    if (stale) {
        __u64 key = 0;
        __u64 next_key = 0;
        __u64 *prev = NULL;
        while (bpf_map_get_next_key(cgroup_fd, prev, &next_key) == 0) {
            bool keep = (count > 0 && bsearch(&next_key, new_ids, count, sizeof(*new_ids), cmp_u64) != NULL);
            if (!keep) {
                if (stale_count == stale_cap) {
                    stale_cap *= 2;
                    __u64 *grown = realloc(stale, stale_cap * sizeof(*stale));
                    if (!grown)
                        break;
                    stale = grown;
                }
                stale[stale_count++] = next_key;
            }
            key = next_key;
            prev = &key;
        }
        for (size_t i = 0; i < stale_count; i++) {
            bpf_map_delete_elem(cgroup_fd, &stale[i]);
        }
        free(stale);
    }

    if (verbose) {
        fprintf(stderr, "synced cgroup filter map: %zu active cgroups (%zu removed)\n", count, stale_count);
    }
    free(new_ids);
}

static volatile sig_atomic_t g_stop = 0;
static volatile sig_atomic_t g_dump = 0;

static void handle_stop(int sig)
{
    (void)sig;
    g_stop = 1;
}

static void handle_dump(int sig)
{
    (void)sig;
    g_dump = 1;
}

static int libbpf_print_fn(enum libbpf_print_level level, const char *format, va_list args)
{
    (void)level;
    return vfprintf(stderr, format, args);
}

static uint64_t now_ms(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000ULL + (uint64_t)(tv.tv_usec / 1000ULL);
}

static __u32 parse_state_mask(const char *arg)
{
    if (strcmp(arg, "all") == 0)
        return OFFCPU_STATE_ALL;

    __u32 mask = 0;
    char *copy = strdup(arg);
    if (!copy)
        return 0;

    char *saveptr = NULL;
    for (char *tok = strtok_r(copy, ",", &saveptr); tok != NULL; tok = strtok_r(NULL, ",", &saveptr)) {
        if (strcmp(tok, "running") == 0 || strcmp(tok, "preempted") == 0)
            mask |= OFFCPU_STATE_RUNNING;
        else if (strcmp(tok, "interruptible") == 0 || strcmp(tok, "S") == 0)
            mask |= OFFCPU_STATE_INTERRUPTIBLE;
        else if (strcmp(tok, "uninterruptible") == 0 || strcmp(tok, "D") == 0)
            mask |= OFFCPU_STATE_UNINTERRUPTIBLE;
        else if (strcmp(tok, "other") == 0)
            mask |= OFFCPU_STATE_OTHER;
        else if (strcmp(tok, "all") == 0)
            mask |= OFFCPU_STATE_ALL;
        else {
            free(copy);
            return 0;
        }
    }
    free(copy);
    return mask;
}

static void sanitize_comm(const char *in, char *out, size_t out_len)
{
    size_t i;
    for (i = 0; i + 1 < out_len && in[i] != '\0'; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c <= ' ' || c == ';' || c > 126)
            out[i] = '_';
        else
            out[i] = (char)c;
    }
    if (i == 0) {
        out[0] = '?';
        out[1] = '\0';
    } else {
        out[i] = '\0';
    }
}

static void write_stack_ips(FILE *fp, int stack_fd, __s32 stack_id)
{
    if (stack_id < 0) {
        fputc('-', fp);
        return;
    }

    __u64 ips[OFFCPU_MAX_STACK_DEPTH];
    __u32 id = (__u32)stack_id;
    memset(ips, 0, sizeof(ips));
    if (bpf_map_lookup_elem(stack_fd, &id, ips) != 0) {
        fputc('-', fp);
        return;
    }

    bool first = true;
    for (int i = 0; i < OFFCPU_MAX_STACK_DEPTH; i++) {
        if (ips[i] == 0)
            break;
        if (!first)
            fputc(',', fp);
        fprintf(fp, "%llx", (unsigned long long)ips[i]);
        first = false;
    }
    if (first)
        fputc('-', fp);
}

static int dump_counts(const char *output_prefix, int counts_fd, int stack_fd)
{
    char tmp_path[1024];
    char final_path[1024];
    uint64_t ts = now_ms();

    int n1 = snprintf(tmp_path, sizeof(tmp_path), "%s_tmp_%llu", output_prefix, (unsigned long long)ts);
    int n2 = snprintf(final_path, sizeof(final_path), "%s.%llu", output_prefix, (unsigned long long)ts);
    if (n1 < 0 || (size_t)n1 >= sizeof(tmp_path) || n2 < 0 || (size_t)n2 >= sizeof(final_path)) {
        fprintf(stderr, "output path too long\n");
        return -1;
    }

    FILE *fp = fopen(tmp_path, "w");
    if (!fp) {
        fprintf(stderr, "failed to open %s: %s\n", tmp_path, strerror(errno));
        return -1;
    }

    /* Snapshot keys first so we can safely delete them after reading. */
    size_t cap = 4096;
    size_t count = 0;
    struct offcpu_key *keys = malloc(cap * sizeof(*keys));
    if (!keys) {
        fclose(fp);
        unlink(tmp_path);
        return -1;
    }

    struct offcpu_key key = {0};
    struct offcpu_key next_key = {0};
    struct offcpu_key *prev = NULL;

    while (bpf_map_get_next_key(counts_fd, prev, &next_key) == 0) {
        if (count == cap) {
            cap *= 2;
            struct offcpu_key *new_keys = realloc(keys, cap * sizeof(*keys));
            if (!new_keys) {
                free(keys);
                fclose(fp);
                unlink(tmp_path);
                return -1;
            }
            keys = new_keys;
        }
        keys[count++] = next_key;
        key = next_key;
        prev = &key;
    }

    for (size_t i = 0; i < count; i++) {
        __u64 total_ns = 0;
        if (bpf_map_lookup_elem(counts_fd, &keys[i], &total_ns) == 0) {
            __u64 total_us = total_ns / 1000ULL;
            if (total_us > 0) {
                char comm[OFFCPU_TASK_COMM_LEN + 1];
                sanitize_comm(keys[i].comm, comm, sizeof(comm));
                fprintf(fp, "%u %s %llu ", keys[i].tgid, comm, (unsigned long long)total_us);
                write_stack_ips(fp, stack_fd, keys[i].user_stack_id);
                fputc(' ', fp);
                if (keys[i].reason == OFFCPU_REASON_GO_NET_READ) {
                    fputs("@go_net_read", fp);
                } else if (keys[i].reason == OFFCPU_REASON_GO_NET_WRITE) {
                    fputs("@go_net_write", fp);
                } else {
                    write_stack_ips(fp, stack_fd, keys[i].kernel_stack_id);
                }
                fputc('\n', fp);
            }
        }
        bpf_map_delete_elem(counts_fd, &keys[i]);
    }

    free(keys);

    if (fflush(fp) != 0 || fclose(fp) != 0) {
        unlink(tmp_path);
        return -1;
    }

    if (rename(tmp_path, final_path) != 0) {
        fprintf(stderr, "failed to rename %s -> %s: %s\n", tmp_path, final_path, strerror(errno));
        unlink(tmp_path);
        return -1;
    }

    return 0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s --output <path> [--min-block-us <us>] [--max-block-us <us>]\n"
            "          [--state <all|uninterruptible|interruptible|running>] [--pid <p1,p2,...>]\n"
            "          [--cgroup-filter-file <path>] [--cgroup-filter-mode <none|allow|deny>]\n"
            "          [--go-probes-file <path>] [--duration <sec>] [--verbose]\n",
            prog);
}

int main(int argc, char **argv)
{
    const char *output_path = NULL;
    uint64_t min_block_us = 1000;
    uint64_t max_block_us = 0;
    __u32 state_mask = OFFCPU_STATE_ALL;
    const char *pids_arg = NULL;
    const char *cgroup_filter_file = NULL;
    __u32 cgroup_filter_mode = OFFCPU_CGROUP_FILTER_NONE;
    const char *go_probes_file = NULL;
    int duration_s = 0;
    bool verbose = false;
    struct bpf_link *sched_link = NULL;

    static struct option long_opts[] = {
        {"output", required_argument, 0, 'o'},
        {"min-block-us", required_argument, 0, 'm'},
        {"max-block-us", required_argument, 0, 'M'},
        {"state", required_argument, 0, 's'},
        {"pid", required_argument, 0, 'p'},
        {"cgroup-filter-file", required_argument, 0, 'c'},
        {"cgroup-filter-mode", required_argument, 0, 'C'},
        {"go-probes-file", required_argument, 0, 'g'},
        {"duration", required_argument, 0, 'd'},
        {"verbose", no_argument, 0, 'v'},
        {0, 0, 0, 0},
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "o:m:M:s:p:c:C:g:d:v", long_opts, NULL)) != -1) {
        switch (opt) {
        case 'o':
            output_path = optarg;
            break;
        case 'm':
            min_block_us = strtoull(optarg, NULL, 10);
            break;
        case 'M':
            max_block_us = strtoull(optarg, NULL, 10);
            break;
        case 's':
            state_mask = parse_state_mask(optarg);
            if (state_mask == 0) {
                fprintf(stderr, "invalid --state value: %s\n", optarg);
                return 2;
            }
            break;
        case 'p':
            pids_arg = optarg;
            break;
        case 'c':
            cgroup_filter_file = optarg;
            break;
        case 'C':
            if (strcmp(optarg, "none") == 0)
                cgroup_filter_mode = OFFCPU_CGROUP_FILTER_NONE;
            else if (strcmp(optarg, "allow") == 0)
                cgroup_filter_mode = OFFCPU_CGROUP_FILTER_ALLOW;
            else if (strcmp(optarg, "deny") == 0)
                cgroup_filter_mode = OFFCPU_CGROUP_FILTER_DENY;
            else {
                fprintf(stderr, "invalid --cgroup-filter-mode value: %s\n", optarg);
                return 2;
            }
            break;
        case 'g':
            go_probes_file = optarg;
            break;
        case 'd':
            duration_s = atoi(optarg);
            break;
        case 'v':
            verbose = true;
            break;
        default:
            usage(argv[0]);
            return 2;
        }
    }

    if (!output_path) {
        usage(argv[0]);
        return 2;
    }

    if (verbose)
        libbpf_set_print(libbpf_print_fn);

    struct rlimit rl = {RLIM_INFINITY, RLIM_INFINITY};
    (void)setrlimit(RLIMIT_MEMLOCK, &rl);

    struct offcpu_bpf *obj = offcpu_bpf__open();
    if (!obj) {
        fprintf(stderr, "failed to open offcpu BPF object\n");
        return 1;
    }

    int err = offcpu_bpf__load(obj);
    if (err) {
        fprintf(stderr, "failed to load offcpu BPF object: %d\n", err);
        goto cleanup;
    }

    if (cgroup_filter_file != NULL && cgroup_filter_mode == OFFCPU_CGROUP_FILTER_NONE)
        cgroup_filter_mode = OFFCPU_CGROUP_FILTER_ALLOW;

    struct offcpu_cfg cfg = {
        .min_block_ns = min_block_us * 1000ULL,
        .max_block_ns = max_block_us * 1000ULL,
        .state_mask = state_mask,
        .filter_pids = pids_arg != NULL ? 1U : 0U,
        .cgroup_filter_mode = cgroup_filter_mode,
        ._pad = 0,
    };

    if (pids_arg != NULL) {
        int pid_fd = bpf_map__fd(obj->maps.pid_filter);
        char *copy = strdup(pids_arg);
        if (!copy) {
            err = -ENOMEM;
            goto cleanup;
        }
        char *saveptr = NULL;
        __u8 one = 1;
        for (char *tok = strtok_r(copy, ",", &saveptr); tok != NULL; tok = strtok_r(NULL, ",", &saveptr)) {
            __u32 pid = (__u32)strtoul(tok, NULL, 10);
            if (pid > 0)
                bpf_map_update_elem(pid_fd, &pid, &one, BPF_ANY);
        }
        free(copy);
    }

    int cgroup_fd = bpf_map__fd(obj->maps.cgroup_filter);
    if (cgroup_filter_mode != OFFCPU_CGROUP_FILTER_NONE && cgroup_filter_file != NULL) {
        sync_cgroup_filter(cgroup_fd, cgroup_filter_file, verbose);
    }

    __u32 zero = 0;
    int cfg_fd = bpf_map__fd(obj->maps.cfg_map);
    err = bpf_map_update_elem(cfg_fd, &zero, &cfg, BPF_ANY);
    if (err) {
        fprintf(stderr, "failed to configure offcpu BPF map: %d\n", err);
        goto cleanup;
    }

    sched_link = bpf_program__attach(obj->progs.handle_sched_switch);
    if (libbpf_get_error(sched_link)) {
        err = (int)libbpf_get_error(sched_link);
        sched_link = NULL;
        fprintf(stderr, "failed to attach offcpu sched_switch tracepoint: %d\n", err);
        goto cleanup;
    }

    sync_go_probes(obj, go_probes_file, verbose);

    struct sigaction sa_stop = {0};
    sa_stop.sa_handler = handle_stop;
    sigemptyset(&sa_stop.sa_mask);
    sigaction(SIGINT, &sa_stop, NULL);
    sigaction(SIGTERM, &sa_stop, NULL);

    struct sigaction sa_dump = {0};
    sa_dump.sa_handler = handle_dump;
    sigemptyset(&sa_dump.sa_mask);
    sigaction(SIGUSR2, &sa_dump, NULL);

    /* Create readiness marker file once attached and signal handlers are installed. */
    int marker_fd = open(output_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (marker_fd < 0) {
        fprintf(stderr, "failed to create marker file %s: %s\n", output_path, strerror(errno));
        err = 1;
        goto cleanup;
    }
    close(marker_fd);

    int counts_fd = bpf_map__fd(obj->maps.counts_map);
    int stack_fd = bpf_map__fd(obj->maps.stack_traces);

    if (duration_s > 0) {
        struct timespec req = {.tv_sec = duration_s, .tv_nsec = 0};
        struct timespec rem = {0};
        while (!g_stop && nanosleep(&req, &rem) == -1 && errno == EINTR)
            req = rem;
        if (!g_stop)
            err = dump_counts(output_path, counts_fd, stack_fd);
    } else {
        while (!g_stop) {
            pause();
            if (g_dump) {
                g_dump = 0;
                if (dump_counts(output_path, counts_fd, stack_fd) != 0)
                    fprintf(stderr, "warning: failed to dump offcpu counts\n");
                if (cgroup_filter_mode != OFFCPU_CGROUP_FILTER_NONE && cgroup_filter_file != NULL)
                    sync_cgroup_filter(cgroup_fd, cgroup_filter_file, verbose);
                sync_go_probes(obj, go_probes_file, verbose);
            }
        }
    }

    unlink(output_path);

cleanup:
    destroy_go_links();
    if (sched_link)
        bpf_link__destroy(sched_link);
    offcpu_bpf__destroy(obj);
    return err != 0 ? 1 : 0;
}
