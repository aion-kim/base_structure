#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CORE_SDK_ABI_MAJOR 1u
#define CORE_SDK_ABI_MINOR 0u

#if defined(_WIN32) || defined(_WIN64)
  #if defined(CORE_SDK_BUILD_MODULE)
    #define CORE_SDK_EXPORT __declspec(dllexport)
  #else
    #define CORE_SDK_EXPORT
  #endif
#else
  #if defined(CORE_SDK_BUILD_MODULE)
    #define CORE_SDK_EXPORT __attribute__((visibility("default")))
  #else
    #define CORE_SDK_EXPORT
  #endif
#endif

typedef enum CoreStatus {
    CORE_OK = 0,
    CORE_ERR_INVALID_ARG = -1,
    CORE_ERR_ABI_MISMATCH = -2,
    CORE_ERR_NOT_INITIALIZED = -3,
    CORE_ERR_CONFIG = -4,
    CORE_ERR_QUEUE_FULL = -5,
    CORE_ERR_TIMEOUT = -6,
    CORE_ERR_FAULT = -7,
    CORE_ERR_FATAL_ESTOP = -8,
    CORE_ERR_INTERNAL = -99
} CoreStatus;

typedef enum CoreModuleState {
    CORE_STATE_UNLOADED = 0,
    CORE_STATE_LOADED = 1,
    CORE_STATE_INITIALIZED = 2,
    CORE_STATE_RUNNING = 3,
    CORE_STATE_STOPPING = 4,
    CORE_STATE_STOPPED = 5,
    CORE_STATE_FAULT = 6,
    CORE_STATE_ESTOP = 7
} CoreModuleState;

typedef struct CorePacket CorePacket;

typedef void (*CorePacketReleaseFn)(void* owner_ctx, const CorePacket* packet);

struct CorePacket {
    uint64_t packet_id;
    uint64_t timestamp_ns;
    const char* type;
    const void* data_ptr;
    size_t data_size;
    const char* meta_json;
    void* owner_ctx;
    CorePacketReleaseFn release_fn;
};

typedef struct CoreHealth {
    CoreModuleState state;
    uint64_t last_heartbeat_ns;
    double avg_takt_ms;
    uint64_t error_count;
    CoreStatus last_error;
    char last_error_msg[256];
} CoreHealth;

typedef struct CoreModuleInfo {
    uint32_t abi_major;
    uint32_t abi_minor;
    const char* name;
    const char* version;
    const char* git_hash;
} CoreModuleInfo;

typedef CoreStatus (*CoreOutputCallback)(void* bus_ctx, const CorePacket* packet);

typedef struct CoreModule {
    CoreStatus (*get_info)(struct CoreModule* self, CoreModuleInfo* out_info);
    CoreStatus (*init)(struct CoreModule* self, const char* config_path);
    CoreStatus (*set_output_cb)(struct CoreModule* self, CoreOutputCallback cb, void* bus_ctx);
    CoreStatus (*start)(struct CoreModule* self);
    CoreStatus (*push_input)(struct CoreModule* self, const CorePacket* packet);
    CoreStatus (*get_health)(struct CoreModule* self, CoreHealth* out_health);
    CoreStatus (*stop)(struct CoreModule* self);
    void (*destroy)(struct CoreModule* self);
    void* impl;
} CoreModule;

/* Single required DLL entrypoint */
typedef CoreStatus (*CoreCreateModuleFn)(CoreModule** out_module);
CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module);

#ifdef __cplusplus
}
#endif
