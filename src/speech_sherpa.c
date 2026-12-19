#include "speech_sherpa.h"
#include "model_hash.h"
#include "third_party/sherpa-onnx/c-api.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE SherpaLibrary;
typedef FARPROC SherpaSymbol;
#else
#include <dlfcn.h>
typedef void *SherpaLibrary;
typedef void *SherpaSymbol;
#endif

#define SHERPA_VERSION "2.0.3"

struct speech_sherpa {
    SherpaLibrary library;
    const SherpaOnnxOnlineRecognizer *recognizer;
    const char *language;
    const char *(*version)(void);
    const SherpaOnnxOnlineRecognizer *(*open)(const SherpaOnnxOnlineRecognizerConfig *);
    void (*close)(const SherpaOnnxOnlineRecognizer *);
    const SherpaOnnxOnlineStream *(*stream)(const SherpaOnnxOnlineRecognizer *);
    void (*destroy_stream)(const SherpaOnnxOnlineStream *);
    void (*set_option)(const SherpaOnnxOnlineStream *, const char *, const char *);
    void (*accept)(const SherpaOnnxOnlineStream *, int32_t, const float *, int32_t);
    void (*finish)(const SherpaOnnxOnlineStream *);
    int32_t (*ready)(const SherpaOnnxOnlineRecognizer *, const SherpaOnnxOnlineStream *);
    void (*decode)(const SherpaOnnxOnlineRecognizer *, const SherpaOnnxOnlineStream *);
    const SherpaOnnxOnlineRecognizerResult *(*result)(const SherpaOnnxOnlineRecognizer *,
                                                     const SherpaOnnxOnlineStream *);
    void (*destroy_result)(const SherpaOnnxOnlineRecognizerResult *);
};

/* Hugging Face csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11
   revision 424ce58898995b713f84341f2e1492f9207a26aa, in recognizer configuration order. */
static const struct {
    const char *name;
    uint64_t size;
    const char *sha256;
} weights[] = {
    {"encoder.int8.onnx", 657601518, "f79c3fcc149f268b54b7d5754bdc2ba5c47c16b1fc70d15728a56f6efbf60ca5"},
    {"decoder.int8.onnx", 14978075, "19f9c98fc6d0a2c33a65a43b36fdb2e914c26c0aa9764be3aebc502a1e982fb0"},
    {"joiner.int8.onnx", 9504438, "4101c7c679a0bc30483794b27a059e34e79232aa2068d78d51231a22c8b0d7ce"},
    {"tokens.txt", 131440, "729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a"}
};

static void set_error(char *error, size_t size, const char *format, ...) {
    if (!error || !size) return;
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
}

static SherpaLibrary open_library(const char *path, char *error, size_t size) {
#ifdef _WIN32
    int drive_path = path[0] && path[1] == ':' && (path[2] == '\\' || path[2] == '/');
    int unc_path = (path[0] == '\\' && path[1] == '\\') ||
                   (path[0] == '/' && path[1] == '/');
    if (!drive_path && !unc_path) {
        set_error(error, size, "Sherpa CPU library requires an absolute path");
        return NULL;
    }
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    wchar_t *wide = count > 0 ? malloc((size_t)count * sizeof *wide) : NULL;
    if (!wide || !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, count)) {
        free(wide);
        set_error(error, size, "Could not convert the Sherpa CPU library path");
        return NULL;
    }
    HMODULE library = LoadLibraryExW(wide, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                                LOAD_LIBRARY_SEARCH_SYSTEM32);
    DWORD load_error = GetLastError();
    free(wide);
    if (!library)
        set_error(error, size, "Could not load Sherpa CPU library (Windows error %lu)",
                  (unsigned long)load_error);
    return library;
#else
    if (path[0] != '/') {
        set_error(error, size, "Sherpa CPU library requires an absolute path");
        return NULL;
    }
    SherpaLibrary library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        const char *reason = dlerror();
        set_error(error, size, "Could not load Sherpa CPU library (%s)",
                  reason ? reason : "unknown dynamic loader error");
    }
    return library;
#endif
}

static SherpaSymbol library_symbol(SherpaLibrary library, const char *name) {
#ifdef _WIN32
    return GetProcAddress(library, name);
#else
    return dlsym(library, name);
#endif
}

static int load_api(speech_sherpa *s, char *error, size_t size) {
#define LOAD_SYMBOL(member, name) do { \
    SherpaSymbol symbol = library_symbol(s->library, #name); \
    if (!symbol) { \
        set_error(error, size, "Sherpa CPU library is missing %s", #name); \
        return -1; \
    } \
    _Static_assert(sizeof s->member == sizeof symbol, "unsupported dynamic symbol ABI"); \
    memcpy(&s->member, &symbol, sizeof symbol); \
} while (0)
    LOAD_SYMBOL(version, SherpaOnnxGetVersionStr);
    const char *version = s->version();
    if (!version || strcmp(version, SHERPA_VERSION)) {
        set_error(error, size, "Expected Sherpa CPU runtime %s (found %s)",
                  SHERPA_VERSION, version ? version : "unknown");
        return -1;
    }
    LOAD_SYMBOL(open, SherpaOnnxCreateOnlineRecognizer);
    LOAD_SYMBOL(close, SherpaOnnxDestroyOnlineRecognizer);
    LOAD_SYMBOL(stream, SherpaOnnxCreateOnlineStream);
    LOAD_SYMBOL(destroy_stream, SherpaOnnxDestroyOnlineStream);
    LOAD_SYMBOL(set_option, SherpaOnnxOnlineStreamSetOption);
    LOAD_SYMBOL(accept, SherpaOnnxOnlineStreamAcceptWaveform);
    LOAD_SYMBOL(finish, SherpaOnnxOnlineStreamInputFinished);
    LOAD_SYMBOL(ready, SherpaOnnxIsOnlineStreamReady);
    LOAD_SYMBOL(decode, SherpaOnnxDecodeOnlineStream);
    LOAD_SYMBOL(result, SherpaOnnxGetOnlineStreamResult);
    LOAD_SYMBOL(destroy_result, SherpaOnnxDestroyOnlineRecognizerResult);
#undef LOAD_SYMBOL
    return 0;
}

static int verify_model_file(const char *path, size_t index, char *error, size_t size) {
    MappedFile file;
    if (map_file(path, &file)) {
        set_error(error, size, "Could not map the pinned Nemotron file %s", path);
        return -1;
    }
    uint8_t digest[32];
    int wrong = file.size != weights[index].size || model_sha256(&file, digest, NULL, NULL);
    unmap_file(&file);
    if (!wrong) {
        char hash[65];
        static const char hex[] = "0123456789abcdef";
        for (size_t i = 0; i < sizeof digest; ++i) {
            hash[i * 2] = hex[digest[i] >> 4];
            hash[i * 2 + 1] = hex[digest[i] & 15];
        }
        hash[64] = '\0';
        wrong = strcmp(hash, weights[index].sha256) != 0;
    }
    if (wrong) {
        set_error(error, size, "Nemotron model file differs from the pinned export (%s)", path);
        return -1;
    }
    return 0;
}

speech_sherpa *speech_sherpa_open(const char *library_path, const char *model_dir,
                                 const char *language, char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!library_path || !*library_path || !model_dir || !*model_dir ||
        !language || (strcmp(language, "en") && strcmp(language, "ru"))) {
        set_error(error, error_size, "Sherpa CPU requires a library, a model directory, and language en or ru");
        return NULL;
    }
    speech_sherpa *s = calloc(1, sizeof *s);
    if (!s) {
        set_error(error, error_size, "Could not allocate the Sherpa CPU recognizer");
        return NULL;
    }
    s->language = !strcmp(language, "en") ? "en-US" : "ru-RU";
    s->library = open_library(library_path, error, error_size);
    if (!s->library || load_api(s, error, error_size)) {
        speech_sherpa_close(s);
        return NULL;
    }

    char *path[sizeof weights / sizeof weights[0]] = {0};
    const size_t directory_length = strlen(model_dir);
    int valid = 1;
    for (size_t i = 0; i < sizeof path / sizeof path[0]; ++i) {
        size_t suffix = 2 + strlen(weights[i].name);
        if (directory_length <= SIZE_MAX - suffix)
            path[i] = malloc(directory_length + suffix);
        if (!path[i]) {
            set_error(error, error_size, "Could not allocate the Nemotron file path");
            valid = 0;
            break;
        }
        snprintf(path[i], directory_length + suffix, "%s/%s", model_dir, weights[i].name);
        if (verify_model_file(path[i], i, error, error_size)) {
            valid = 0;
            break;
        }
    }
    if (valid) {
        SherpaOnnxOnlineRecognizerConfig config = {0};
        config.feat_config.sample_rate = 16000;
        config.feat_config.feature_dim = 128;
        config.model_config.transducer.encoder = path[0];
        config.model_config.transducer.decoder = path[1];
        config.model_config.transducer.joiner = path[2];
        config.model_config.tokens = path[3];
        config.model_config.model_type = "nemo_transducer";
        config.model_config.num_threads = 4;
        config.model_config.provider = "cpu";
        config.decoding_method = "greedy_search";
        config.enable_endpoint = 0;
        s->recognizer = s->open(&config);
        if (!s->recognizer)
            set_error(error, error_size, "Sherpa CPU could not open the pinned Nemotron model");
    }
    for (size_t i = 0; i < sizeof path / sizeof path[0]; ++i) free(path[i]);
    if (s->recognizer) return s;
    speech_sherpa_close(s);
    return NULL;
}

static char *copy_text(const char *source) {
    static const char whitespace[] = " \r\n\t\v\f";
    source += strspn(source, whitespace);
    size_t length = strlen(source);
    while (length && strchr(whitespace, source[length - 1])) --length;
    char *text = malloc(length + 1);
    if (text) {
        memcpy(text, source, length);
        text[length] = '\0';
    }
    return text;
}

SpeechSherpaStatus speech_sherpa_transcribe(speech_sherpa *s, const float *audio,
                                           int samples, int partial, char **text,
                                           char *error, size_t error_size,
                                           int (*cancel)(void *),void *ctx) {
    if (error && error_size) error[0] = '\0';
    if (text) *text = NULL;
    if (!s || !text) {
        set_error(error, error_size, "Missing Sherpa CPU recognizer or transcript output");
        return SPEECH_SHERPA_FAILURE;
    }
    if (!audio || samples<=0 || samples>20*16000) {
        set_error(error,error_size,"Expected up to 20 seconds of prepared audio");
        return SPEECH_SHERPA_INVALID_AUDIO;
    }
    const SherpaOnnxOnlineStream *stream = s->stream(s->recognizer);
    if (!stream) {
        set_error(error, error_size, "Could not create a Sherpa CPU stream");
        return SPEECH_SHERPA_FAILURE;
    }
    static const float tail[6400] = {0};
    s->set_option(stream, "language", s->language);
    int start = partial && samples > 64000 ? samples - 64000 : 0;
    s->accept(stream, 16000, audio + start, samples - start);
    if (!partial) {
        s->accept(stream, 16000, tail, 6400);
        s->finish(stream);
    }
    while (s->ready(s->recognizer, stream)) {
        if (cancel && cancel(ctx)) {
            s->destroy_stream(stream);
            set_error(error,error_size,"transcription cancelled");
            return SPEECH_SHERPA_FAILURE;
        }
        s->decode(s->recognizer, stream);
    }
    const SherpaOnnxOnlineRecognizerResult *result = s->result(s->recognizer, stream);
    if (result) {
        if (result->text) *text = copy_text(result->text);
        s->destroy_result(result);
    }
    s->destroy_stream(stream);
    if (*text) return SPEECH_SHERPA_OK;
    set_error(error, error_size, "Could not return the Sherpa CPU transcript");
    return SPEECH_SHERPA_FAILURE;
}

void speech_sherpa_close(speech_sherpa *s) {
    if (!s) return;
    if (s->recognizer) s->close(s->recognizer);
    if (s->library) {
#ifdef _WIN32
        FreeLibrary(s->library);
#else
        dlclose(s->library);
#endif
    }
    free(s);
}
