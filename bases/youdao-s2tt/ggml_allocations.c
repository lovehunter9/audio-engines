#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef void * buffer_t;
typedef void * type_t;
static buffer_t (*allocate_real)(type_t, size_t);
static void (*free_real)(buffer_t);
static void (*usage_real)(buffer_t, int);
static size_t (*size_real)(buffer_t);
static bool (*host_real)(type_t);
static const char * (*name_real)(type_t);
static pthread_once_t initialized = PTHREAD_ONCE_INIT;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static struct { buffer_t buffer; size_t bytes; int usage; } slots[4096];
static bool overflow = false, ever_seen = false;
static uint64_t peak = 0, events = 0;

static void resolve(void) {
    allocate_real = dlsym(RTLD_NEXT, "ggml_backend_buft_alloc_buffer");
    free_real = dlsym(RTLD_NEXT, "ggml_backend_buffer_free");
    usage_real = dlsym(RTLD_NEXT, "ggml_backend_buffer_set_usage");
    size_real = dlsym(RTLD_NEXT, "ggml_backend_buffer_get_size");
    host_real = dlsym(RTLD_NEXT, "ggml_backend_buft_is_host");
    name_real = dlsym(RTLD_NEXT, "ggml_backend_buft_name");
}

static void publish(void) {
    char path[4096], temporary[4150];
    ssize_t length = readlink("/proc/self/fd/2", path, sizeof(path)-32);
    if (length < 1 || path[0] != '/') return;
    path[length] = 0;
    strcat(path, ".buffers.json");
    snprintf(temporary, sizeof(temporary), "%s.%ld.tmp", path, (long)getpid());
    uint64_t total = 0, weights = 0, compute = 0;
    unsigned count = 0;
    for (size_t i = 0; i < 4096; ++i) {
        if (!slots[i].buffer) continue;
        total += slots[i].bytes;
        count++;
        if (slots[i].usage == 1) weights += slots[i].bytes;
        if (slots[i].usage == 2) compute += slots[i].bytes;
    }
    if (total > peak) peak = total;
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    FILE * file = fopen(temporary, "w");
    if (!file) return;
    fprintf(file, "{\"producer\":\"ggml_backend_allocator\",\"pid\":%ld,"
        "\"captured_unix_ms\":%lld,\"complete\":%s,\"events\":%llu,"
        "\"gpu_buffer_bytes\":%llu,\"weight_buffer_bytes\":%llu,"
        "\"compute_buffer_bytes\":%llu,\"other_buffer_bytes\":%llu,"
        "\"peak_buffer_bytes\":%llu,\"buffer_count\":%u}\n",
        (long)getpid(), (long long)now.tv_sec*1000+now.tv_nsec/1000000,
        ever_seen && !overflow ? "true" : "false", (unsigned long long)++events,
        (unsigned long long)total, (unsigned long long)weights,
        (unsigned long long)compute, (unsigned long long)(total-weights-compute),
        (unsigned long long)peak, count);
    if (fclose(file) == 0) rename(temporary, path);
    else unlink(temporary);
}

buffer_t ggml_backend_buft_alloc_buffer(type_t type, size_t bytes) {
    pthread_once(&initialized, resolve);
    if (!allocate_real) abort();
    buffer_t buffer = allocate_real(type, bytes);
    if (!buffer || !size_real || !host_real || !name_real || host_real(type)) return buffer;
    const char * name = name_real(type);
    if (!name || strncmp(name, "CUDA", 4) != 0) return buffer;
    size_t actual = size_real(buffer);
    if (!actual) return buffer;
    pthread_mutex_lock(&mutex);
    size_t index = 0;
    while (index < 4096 && slots[index].buffer) index++;
    if (index == 4096) overflow = true;
    else { slots[index].buffer = buffer; slots[index].bytes = actual; slots[index].usage = 0; ever_seen = true; }
    publish();
    pthread_mutex_unlock(&mutex);
    return buffer;
}

void ggml_backend_buffer_free(buffer_t buffer) {
    pthread_once(&initialized, resolve);
    if (!free_real) abort();
    bool changed = false;
    pthread_mutex_lock(&mutex);
    for (size_t i = 0; i < 4096; ++i) if (slots[i].buffer == buffer && buffer) {
        slots[i].buffer = NULL;
        changed = true;
        break;
    }
    pthread_mutex_unlock(&mutex);
    free_real(buffer);
    if (changed) {
        pthread_mutex_lock(&mutex);
        publish();
        pthread_mutex_unlock(&mutex);
    }
}

void ggml_backend_buffer_set_usage(buffer_t buffer, int usage) {
    pthread_once(&initialized, resolve);
    if (!usage_real) abort();
    usage_real(buffer, usage);
    pthread_mutex_lock(&mutex);
    for (size_t i = 0; i < 4096; ++i) if (slots[i].buffer == buffer && buffer) {
        slots[i].usage = usage;
        publish();
        break;
    }
    pthread_mutex_unlock(&mutex);
}
