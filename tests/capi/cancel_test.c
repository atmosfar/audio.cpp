/* Cancellation ABI and behavior test through the public C API only. */

#include "audiocpp.h"

#ifdef _WIN32
#include <windows.h>
#else
/* Grant access to nanosleep, clock_gettime and CLOCK_MONOTONIC for testing on
 * Linux (glibc C99) */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <pthread.h>
#include <time.h>
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

#define CHECK_OK(expr)                                                          \
    do {                                                                        \
        audiocpp_status _s = (expr);                                            \
        CHECK(_s == AUDIOCPP_OK, "%s -> %s (%s)", #expr,                       \
              audiocpp_status_string(_s), audiocpp_last_error());               \
    } while (0)

typedef struct {
    float * samples;
    size_t frames;
    int sample_rate;
    int channels;
} audio_clip;

static uint32_t read_u32(const unsigned char * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16(const unsigned char * p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int load_wav(const char * path, audio_clip * clip) {
    FILE * file = fopen(path, "rb");
    unsigned char header[12];
    unsigned char chunk[8];
    unsigned char * raw = NULL;
    long data_offset = -1;
    uint32_t data_size = 0;
    int format = 0;
    int channels = 0;
    int sample_rate = 0;
    int bits = 0;
    size_t samples;

    memset(clip, 0, sizeof(*clip));
    if (file == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return 0;
    }
    if (fread(header, 1, sizeof(header), file) != sizeof(header) ||
        memcmp(header, "RIFF", 4) != 0 || memcmp(header + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "%s: expected a RIFF/WAVE file\n", path);
        fclose(file);
        return 0;
    }
    while (fread(chunk, 1, sizeof(chunk), file) == sizeof(chunk)) {
        const uint32_t size = read_u32(chunk + 4);
        if (memcmp(chunk, "fmt ", 4) == 0) {
            unsigned char fmt[16];
            if (size < sizeof(fmt) || fread(fmt, 1, sizeof(fmt), file) != sizeof(fmt)) break;
            format = read_u16(fmt + 0);
            channels = read_u16(fmt + 2);
            sample_rate = (int)read_u32(fmt + 4);
            bits = read_u16(fmt + 14);
            if (size > sizeof(fmt) && fseek(file, (long)(size - sizeof(fmt)), SEEK_CUR) != 0) break;
        } else if (memcmp(chunk, "data", 4) == 0) {
            data_offset = ftell(file);
            data_size = size;
            if (fseek(file, (long)size + (size & 1U), SEEK_CUR) != 0) break;
        } else if (fseek(file, (long)size + (size & 1U), SEEK_CUR) != 0) {
            break;
        }
    }
    if (format != 1 || bits != 16 || channels < 1 || sample_rate < 1 || data_offset < 0) {
        fprintf(stderr, "%s: expected 16-bit PCM input\n", path);
        fclose(file);
        return 0;
    }
    samples = data_size / 2;
    raw = (unsigned char *)malloc(data_size);
    if (raw == NULL || fseek(file, data_offset, SEEK_SET) != 0 ||
        fread(raw, 1, data_size, file) != data_size) {
        fprintf(stderr, "%s: cannot read audio data\n", path);
        free(raw);
        fclose(file);
        return 0;
    }
    fclose(file);
    clip->samples = (float *)malloc(samples * sizeof(float));
    if (clip->samples == NULL) {
        free(raw);
        return 0;
    }
    for (size_t i = 0; i < samples; ++i) {
        clip->samples[i] = (float)(int16_t)read_u16(raw + i * 2) / 32768.0f;
    }
    free(raw);
    clip->frames = samples;
    clip->sample_rate = sample_rate;
    clip->channels = channels;
    return 1;
}

static int tile_clip(const audio_clip * src, int tiles, audio_clip * out) {
    memset(out, 0, sizeof(*out));
    out->frames = src->frames * (size_t)tiles;
    out->sample_rate = src->sample_rate;
    out->channels = src->channels;
    out->samples = (float *)malloc(out->frames * sizeof(float));
    if (out->samples == NULL) return 0;
    for (int tile = 0; tile < tiles; ++tile) {
        memcpy(out->samples + (size_t)tile * src->frames, src->samples,
               src->frames * sizeof(float));
    }
    return 1;
}

typedef struct {
    long delay_ms;
    audiocpp_session * session;
    audiocpp_status first_status;
    audiocpp_status second_status;
    double cancel_call_elapsed_ms;
} cancel_args;

static void nap_ms(long ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
#endif
}

static double now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int freq_ready = 0;
    LARGE_INTEGER counter;
    if (!freq_ready) {
        QueryPerformanceFrequency(&freq);
        freq_ready = 1;
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

/* Minimal cross-platform thread helpers so the test compiles and runs on both
 * POSIX systems and Windows without repeating platform calls at each site. */
#ifdef _WIN32
struct thread_entry {
    void *(*fn)(void *);
    void *arg;
};

static DWORD WINAPI thread_trampoline(LPVOID param) {
    struct thread_entry *entry = (struct thread_entry *)param;
    entry->fn(entry->arg);
    free(entry);
    return 0;
}

typedef HANDLE test_thread;

static int test_thread_create(test_thread *out, void *(*fn)(void *), void *arg) {
    struct thread_entry *entry = (struct thread_entry *)malloc(sizeof(*entry));
    if (entry == NULL) return -1;
    entry->fn = fn;
    entry->arg = arg;
    *out = CreateThread(NULL, 0, thread_trampoline, entry, 0, NULL);
    if (*out == NULL) {
        free(entry);
        return -1;
    }
    return 0;
}

static int test_thread_join(test_thread thread) {
    DWORD wait = WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return wait == WAIT_OBJECT_0 ? 0 : -1;
}
#else
typedef pthread_t test_thread;

static int test_thread_create(test_thread *out, void *(*fn)(void *), void *arg) {
    return pthread_create(out, NULL, fn, arg);
}

static int test_thread_join(test_thread thread) {
    return pthread_join(thread, NULL);
}
#endif

static void * cancel_thread(void * arg) {
    cancel_args * pa = (cancel_args *)arg;
    const double started = now_ms();
    nap_ms(pa->delay_ms);
    pa->first_status = audiocpp_cancel_session(pa->session);
    pa->second_status = audiocpp_cancel_session(pa->session);
    pa->cancel_call_elapsed_ms = now_ms() - started;
    printf("cancel: first -> %s, second -> %s after %ld ms\n",
           audiocpp_status_string(pa->first_status),
           audiocpp_status_string(pa->second_status), pa->delay_ms);
    fflush(stdout);
    return NULL;
}

static audiocpp_status run_vad(audiocpp_session * session, const audio_clip * clip,
                               double * out_ms) {
    audiocpp_request * request = audiocpp_request_create();
    audiocpp_result * result = NULL;
    audiocpp_status status;
    double started;

    if (request == NULL) {
        CHECK(0, "request allocation failed");
        return AUDIOCPP_ERR_OUT_OF_MEMORY;
    }
    CHECK_OK(audiocpp_request_set_audio(request, clip->samples, clip->frames,
                                        clip->sample_rate, clip->channels));
    started = now_ms();
    status = audiocpp_session_run(session, request, &result);
    if (out_ms != NULL) *out_ms = now_ms() - started;
    if (result != NULL) audiocpp_result_free(result);
    audiocpp_request_free(request);
    return status;
}

typedef struct {
    audiocpp_session * session;
    const audio_clip * clip;
    audiocpp_status status;
} run_args;

static void * run_thread(void * arg) {
    run_args * ra = (run_args *)arg;
    double elapsed;
    ra->status = run_vad(ra->session, ra->clip, &elapsed);
    return NULL;
}

int main(int argc, char ** argv) {
    const char * model = (argc > 1) ? argv[1] : "assets/framework/models/marblenet_vad";
    const char * audio = (argc > 2) ? argv[2] : "assets/resources/sample_16k.wav";
    const char * backend_name = (argc > 3) ? argv[3] : "cpu";
    const int threads = (argc > 4) ? atoi(argv[4]) : 1;
    const long cancel_delay_ms = (argc > 5) ? atol(argv[5]) : 150;
    const int tiles = (argc > 6) ? atoi(argv[6]) : 100;
    audio_clip clip;
    audio_clip long_clip;
    audiocpp_registry * registry = NULL;
    audiocpp_model * loaded_model = NULL;
    audiocpp_session * session = NULL;
    audiocpp_backend_config backend;
    cancel_args pa = {0};
    double elapsed = 0.0;
    audiocpp_status status;
    int cancel_started = 0;
    test_thread canceller;

    memset(&long_clip, 0, sizeof(long_clip));
    if (!load_wav(audio, &clip)) return 1;
    printf("input %zu frames, backend %s, cancel at %ld ms, %d tile(s)\n",
           clip.frames, backend_name, cancel_delay_ms, tiles);

    CHECK_OK(audiocpp_registry_create(NULL, &registry));
    if (registry == NULL) return 1;
    {
        audiocpp_model_config config;
        memset(&config, 0, sizeof(config));
        CHECK_OK(audiocpp_model_load(registry, model, &config, NULL, &loaded_model));
    }
    if (loaded_model == NULL) return 1;

    CHECK(AUDIOCPP_ERR_CANCELLED == 8, "cancel status must be appended as 8");
    CHECK(strlen(audiocpp_status_string(AUDIOCPP_ERR_CANCELLED)) > 0,
          "cancel status string is empty");

    backend.backend = backend_name;
    backend.device = 0;
    backend.threads = threads;
    CHECK_OK(audiocpp_session_create(loaded_model, "vad", "offline", &backend, NULL, &session));
    if (session == NULL) return 1;

    CHECK_OK(audiocpp_cancel_session(session));
    CHECK_OK(audiocpp_cancel_session(session));
    CHECK(audiocpp_cancel_session(NULL) == AUDIOCPP_ERR_INVALID_ARGUMENT,
          "NULL session must be rejected");

    status = run_vad(session, &clip, &elapsed);
    CHECK(status == AUDIOCPP_OK, "pre-run cancel leaked into the first run");
    CHECK_OK(audiocpp_cancel_session(session));
    CHECK_OK(audiocpp_cancel_session(session));
    status = run_vad(session, &clip, &elapsed);
    CHECK(status == AUDIOCPP_OK, "pre-run cancel leaked into the second run");

    if (!tile_clip(&clip, tiles, &long_clip)) return 1;
    pa.delay_ms = cancel_delay_ms;
    pa.session = session;
    if (test_thread_create(&canceller, cancel_thread, &pa) == 0) {
        cancel_started = 1;
    } else {
        CHECK(0, "cancel thread creation failed");
    }
    status = run_vad(session, &long_clip, &elapsed);
    if (cancel_started && test_thread_join(canceller) != 0) {
        CHECK(0, "cancel thread join failed");
        cancel_started = 0;
    }
    if (cancel_started) {
        CHECK(pa.first_status == AUDIOCPP_OK, "first cancel failed");
        CHECK(pa.second_status == AUDIOCPP_OK, "second cancel failed");
    }
    printf("mid-run: status=%s after %.0f ms\n", audiocpp_status_string(status), elapsed);
    if (status == AUDIOCPP_ERR_CANCELLED) {
        const char * error = audiocpp_last_error();
        CHECK(error != NULL && strncmp(error, "cancelled:", 10) == 0,
              "cancelled error must name the stage");
    } else if (status == AUDIOCPP_OK && cancel_started &&
               pa.cancel_call_elapsed_ms + 10.0 < elapsed) {
        CHECK(0, "run reported ok after %.0f ms but cancel completed at %.0f ms",
              elapsed, pa.cancel_call_elapsed_ms);
    } else if (status == AUDIOCPP_OK) {
        printf("run finished before the cancel landed; mid-run check is inconclusive\n");
    } else {
        CHECK(0, "mid-run cancel returned %s", audiocpp_status_string(status));
    }

    audiocpp_session_free(session);
    session = NULL;
    CHECK_OK(audiocpp_session_create(loaded_model, "vad", "offline", &backend, NULL, &session));
    if (session != NULL) {
        status = run_vad(session, &clip, &elapsed);
        CHECK(status == AUDIOCPP_OK, "fresh session did not recover");
        CHECK_OK(audiocpp_cancel_session(session));
        status = run_vad(session, &clip, &elapsed);
        CHECK(status == AUDIOCPP_OK, "post-run cancel leaked into the next run");
    }

    {
        audio_clip narrow;
        audiocpp_session * other = NULL;
        run_args other_run = {0};
        cancel_args other_cancel = {0};
        test_thread runner;
        test_thread cancel_thread_id;
        CHECK_OK(audiocpp_session_create(loaded_model, "vad", "offline", &backend, NULL, &other));
        if (other == NULL || !tile_clip(&clip, 32, &narrow)) return 1;
        other_run.session = other;
        other_run.clip = &narrow;
        other_run.status = AUDIOCPP_ERR_RUNTIME;
        other_cancel.delay_ms = cancel_delay_ms;
        other_cancel.session = session;
        if (test_thread_create(&runner, run_thread, &other_run) != 0 ||
            test_thread_create(&cancel_thread_id, cancel_thread, &other_cancel) != 0) {
            CHECK(0, "concurrency thread creation failed");
        } else {
            status = run_vad(session, &long_clip, &elapsed);
            test_thread_join(runner);
            test_thread_join(cancel_thread_id);
            if (status == AUDIOCPP_ERR_CANCELLED) {
                printf("targeted run reported cancelled\n");
            } else if (status == AUDIOCPP_OK) {
                printf("concurrency check is inconclusive\n");
            } else {
                CHECK(0, "targeted run returned %s", audiocpp_status_string(status));
            }
            CHECK(other_run.status == AUDIOCPP_OK, "other session was cancelled");
        }
        free(narrow.samples);
        audiocpp_session_free(other);
    }

    {
        audio_clip narrow;
        run_args targeted = {0};
        test_thread runner;
        char bad_path[1024];
        audiocpp_model_config bad_config;
        audiocpp_model * bad_model = NULL;
        audiocpp_status load_status;
        if (!tile_clip(&clip, 32, &narrow)) return 1;
        targeted.session = session;
        targeted.clip = &narrow;
        targeted.status = AUDIOCPP_ERR_RUNTIME;
        if (test_thread_create(&runner, run_thread, &targeted) != 0) {
            CHECK(0, "attribution thread creation failed");
        } else {
            nap_ms(cancel_delay_ms);
            CHECK_OK(audiocpp_cancel_session(session));
            snprintf(bad_path, sizeof(bad_path), "%s_does_not_exist", model);
            memset(&bad_config, 0, sizeof(bad_config));
            load_status = audiocpp_model_load(registry, bad_path, &bad_config, NULL, &bad_model);
            CHECK(load_status == AUDIOCPP_ERR_LOAD_FAILED,
                  "unrelated load failure was consumed as cancellation");
            CHECK(bad_model == NULL, "failed load returned a model");
            test_thread_join(runner);
            if (targeted.status == AUDIOCPP_ERR_CANCELLED) {
                printf("targeted run remained cancelled\n");
            } else if (targeted.status == AUDIOCPP_OK) {
                printf("attribution check is inconclusive\n");
            } else {
                CHECK(0, "targeted run returned %s", audiocpp_status_string(targeted.status));
            }
        }
        free(narrow.samples);
    }

    audiocpp_session_free(session);
    audiocpp_model_free(loaded_model);
    audiocpp_registry_free(registry);
    free(clip.samples);
    free(long_clip.samples);
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("cancel_test: all checks passed\n");
    return 0;
}
