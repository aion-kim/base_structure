#include "core_sdk_abi.h"

#include <cstring>

namespace {

struct BadAbiDummyImpl {
    CoreModule vtable{};
};

CoreStatus bad_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = 2u; // Intentional mismatch (expected: 1)
    out_info->abi_minor = 0u;
    out_info->name = "bad_abi_dummy";
    out_info->version = "2.0.0";
    out_info->git_hash = "bad-abi-test";
    return CORE_OK;
}

CoreStatus bad_init(CoreModule* /*self*/, const char* /*config_path*/) { return CORE_OK; }
CoreStatus bad_set_output_cb(CoreModule* /*self*/, CoreOutputCallback /*cb*/, void* /*bus_ctx*/) { return CORE_OK; }
CoreStatus bad_start(CoreModule* /*self*/) { return CORE_OK; }
CoreStatus bad_push_input(CoreModule* /*self*/, const CorePacket* /*packet*/) { return CORE_OK; }
CoreStatus bad_get_health(CoreModule* /*self*/, CoreHealth* out_health) {
    if (out_health) {
        std::memset(out_health, 0, sizeof(CoreHealth));
        out_health->state = CORE_STATE_LOADED;
    }
    return CORE_OK;
}
CoreStatus bad_stop(CoreModule* /*self*/) { return CORE_OK; }
void bad_destroy(CoreModule* self) {
    delete static_cast<BadAbiDummyImpl*>(self ? self->impl : nullptr);
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new BadAbiDummyImpl();
    impl->vtable.get_info = &bad_get_info;
    impl->vtable.init = &bad_init;
    impl->vtable.set_output_cb = &bad_set_output_cb;
    impl->vtable.start = &bad_start;
    impl->vtable.push_input = &bad_push_input;
    impl->vtable.get_health = &bad_get_health;
    impl->vtable.stop = &bad_stop;
    impl->vtable.destroy = &bad_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
