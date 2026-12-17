#if defined(_WIN32) || defined(_WIN64)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #include <windows.h>
  using SocketHandle = SOCKET;
  constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <signal.h>
  #include <sys/select.h>
  #include <sys/socket.h>
  #include <sys/wait.h>
  #include <unistd.h>
  using SocketHandle = int;
  constexpr SocketHandle kInvalidSocket = -1;
#endif

#include "core_sdk_abi.h"

#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint32_t MSG_PACKET_REQ = 1;
constexpr uint32_t MSG_PACKET_RESP = 2;
constexpr uint32_t MSG_SHUTDOWN_REQ = 3;
constexpr uint32_t MSG_SHUTDOWN_ACK = 4;
constexpr uint32_t MSG_ERROR_RESP = 5;

#pragma pack(push, 1)
struct FrameHeader {
    uint32_t msg_type;
    uint64_t packet_id;
    uint64_t timestamp_ns;
    uint32_t type_len;
    uint32_t meta_len;
    uint32_t data_len;
};
#pragma pack(pop)
static_assert(sizeof(FrameHeader) == 32, "FrameHeader must be 32 bytes");

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void close_socket(SocketHandle& s) {
    if (s == kInvalidSocket) {
        return;
    }
#if defined(_WIN32) || defined(_WIN64)
    closesocket(s);
#else
    close(s);
#endif
    s = kInvalidSocket;
}

bool send_all(SocketHandle s, const void* data, size_t len) {
    const auto* ptr = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        int chunk = static_cast<int>(len - sent);
#if defined(_WIN32) || defined(_WIN64)
        int n = send(s, ptr + sent, chunk, 0);
#else
        ssize_t n = send(s, ptr + sent, len - sent, 0);
#endif
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_all(SocketHandle s, void* data, size_t len) {
    auto* ptr = static_cast<char*>(data);
    size_t got = 0;
    while (got < len) {
        int chunk = static_cast<int>(len - got);
#if defined(_WIN32) || defined(_WIN64)
        int n = recv(s, ptr + got, chunk, 0);
#else
        ssize_t n = recv(s, ptr + got, len - got, 0);
#endif
        if (n <= 0) {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

struct OwnedProxyPacket {
    std::string type;
    std::string meta_json;
    std::vector<uint8_t> data;
};

void release_proxy_packet(void* owner_ctx, const CorePacket* /*packet*/) {
    delete static_cast<OwnedProxyPacket*>(owner_ctx);
}

struct PythonProxyImpl {
    CoreModule vtable{};

    std::string python_exe = "python";
    std::string worker_script = "py_sdk/worker_host.py";
    std::string module_path;
    std::string module_config;
    std::string pid_file;
    uint32_t startup_timeout_ms = 5000;

    CoreOutputCallback output_cb = nullptr;
    void* bus_ctx = nullptr;

    SocketHandle client_sock = kInvalidSocket;
    std::mutex io_mutex;

#if defined(_WIN32) || defined(_WIN64)
    bool wsa_initialized = false;
    HANDLE child_process = nullptr;
    DWORD child_pid = 0;
#else
    pid_t child_pid = -1;
#endif

    std::atomic<CoreModuleState> state{CORE_STATE_LOADED};
    std::atomic<CoreStatus> last_error{CORE_OK};
    std::atomic<uint64_t> last_heartbeat_ns{0};
    std::atomic<uint64_t> error_count{0};
    std::atomic<double> avg_takt_ms{0.0};
    std::mutex err_msg_mutex;
    std::string last_error_msg;

    bool is_child_alive() const {
#if defined(_WIN32) || defined(_WIN64)
        if (!child_process) {
            return false;
        }
        DWORD res = WaitForSingleObject(child_process, 0);
        return res == WAIT_TIMEOUT;
#else
        if (child_pid <= 0) {
            return false;
        }
        int status = 0;
        pid_t r = waitpid(child_pid, &status, WNOHANG);
        return r == 0;
#endif
    }

    void terminate_child() {
#if defined(_WIN32) || defined(_WIN64)
        if (child_process) {
            if (WaitForSingleObject(child_process, 300) == WAIT_TIMEOUT) {
                TerminateProcess(child_process, 1);
                WaitForSingleObject(child_process, 200);
            }
            CloseHandle(child_process);
            child_process = nullptr;
            child_pid = 0;
        }
#else
        if (child_pid > 0) {
            int status = 0;
            if (waitpid(child_pid, &status, WNOHANG) == 0) {
                kill(child_pid, SIGTERM);
                usleep(200000);
                if (waitpid(child_pid, &status, WNOHANG) == 0) {
                    kill(child_pid, SIGKILL);
                    waitpid(child_pid, &status, 0);
                }
            }
            child_pid = -1;
        }
#endif
    }

    void set_estop(const std::string& msg) {
        error_count.fetch_add(1);
        last_error.store(CORE_ERR_FATAL_ESTOP);
        state.store(CORE_STATE_ESTOP);
        std::lock_guard<std::mutex> lock(err_msg_mutex);
        last_error_msg = msg;
    }
};

PythonProxyImpl* as_impl(CoreModule* self) {
    return self ? static_cast<PythonProxyImpl*>(self->impl) : nullptr;
}

CoreStatus proxy_get_info(CoreModule* self, CoreModuleInfo* out_info) {
    if (!self || !out_info) {
        return CORE_ERR_INVALID_ARG;
    }
    out_info->abi_major = CORE_SDK_ABI_MAJOR;
    out_info->abi_minor = CORE_SDK_ABI_MINOR;
    out_info->name = "python_proxy";
    out_info->version = "0.1.0";
    out_info->git_hash = "protoa-phase2-2";
    return CORE_OK;
}

CoreStatus proxy_init(CoreModule* self, const char* config_path) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

#if defined(_WIN32) || defined(_WIN64)
    if (!impl->wsa_initialized) {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            return CORE_ERR_INTERNAL;
        }
        impl->wsa_initialized = true;
    }
#endif

    if (config_path && config_path[0] != '\0') {
        try {
            YAML::Node cfg = YAML::LoadFile(config_path);
            if (cfg["python_exe"]) {
                impl->python_exe = cfg["python_exe"].as<std::string>();
            }
            if (cfg["worker_script"]) {
                impl->worker_script = cfg["worker_script"].as<std::string>();
            }
            if (cfg["module_path"]) {
                impl->module_path = cfg["module_path"].as<std::string>();
            }
            if (cfg["module_config"]) {
                impl->module_config = cfg["module_config"].as<std::string>();
            }
            if (cfg["pid_file"]) {
                impl->pid_file = cfg["pid_file"].as<std::string>();
            }
            if (cfg["startup_timeout_ms"]) {
                impl->startup_timeout_ms = cfg["startup_timeout_ms"].as<uint32_t>();
            }
        } catch (const YAML::Exception&) {
            return CORE_ERR_CONFIG;
        }
    }

    if (impl->module_path.empty()) {
        return CORE_ERR_CONFIG;
    }

    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_INITIALIZED);
    return CORE_OK;
}

CoreStatus proxy_set_output_cb(CoreModule* self, CoreOutputCallback cb, void* bus_ctx) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    impl->output_cb = cb;
    impl->bus_ctx = bus_ctx;
    return CORE_OK;
}

CoreStatus proxy_start(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }
    if (impl->state.load() == CORE_STATE_RUNNING) {
        return CORE_OK;
    }

    // 1. Open ephemeral TCP server on 127.0.0.1:0
    SocketHandle listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == kInvalidSocket) {
        impl->set_estop("Failed to create listen socket");
        return CORE_ERR_INTERNAL;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;

    if (bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        listen(listen_sock, 1) != 0) {
        close_socket(listen_sock);
        impl->set_estop("Failed to bind/listen on 127.0.0.1");
        return CORE_ERR_INTERNAL;
    }

    sockaddr_in bound_addr{};
#if defined(_WIN32) || defined(_WIN64)
    int addr_len = sizeof(bound_addr);
#else
    socklen_t addr_len = sizeof(bound_addr);
#endif
    if (getsockname(listen_sock, reinterpret_cast<sockaddr*>(&bound_addr), &addr_len) != 0) {
        close_socket(listen_sock);
        impl->set_estop("getsockname failed");
        return CORE_ERR_INTERNAL;
    }
    uint16_t port = ntohs(bound_addr.sin_port);

    // 2. Launch Python worker_host.py subprocess
    std::string cfg_arg = impl->module_config.empty() ? "\"\"" : ("\"" + impl->module_config + "\"");
    std::string cmd = "\"" + impl->python_exe + "\" \"" + impl->worker_script +
                      "\" --port " + std::to_string(port) +
                      " --module \"" + impl->module_path + "\"" +
                      " --config " + cfg_arg;

#if defined(_WIN32) || defined(_WIN64)
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');

    if (!CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        close_socket(listen_sock);
        impl->set_estop("CreateProcessA failed for python worker");
        return CORE_ERR_INTERNAL;
    }
    CloseHandle(pi.hThread);
    impl->child_process = pi.hProcess;
    impl->child_pid = pi.dwProcessId;
#else
    pid_t pid = fork();
    if (pid < 0) {
        close_socket(listen_sock);
        impl->set_estop("fork failed for python worker");
        return CORE_ERR_INTERNAL;
    }
    if (pid == 0) {
        std::string port_str = std::to_string(port);
        execlp(impl->python_exe.c_str(),
               impl->python_exe.c_str(),
               impl->worker_script.c_str(),
               "--port", port_str.c_str(),
               "--module", impl->module_path.c_str(),
               "--config", impl->module_config.c_str(),
               nullptr);
        _exit(127);
    }
    impl->child_pid = pid;
#endif

    if (!impl->pid_file.empty()) {
        std::ofstream pfs(impl->pid_file, std::ios::trunc);
        if (pfs.is_open()) {
            pfs << impl->child_pid << "\n";
        }
    }

    // 3. Wait for worker connection
    fd_set readfds;
    FD_ZERO(&readfds);
    FD_SET(listen_sock, &readfds);
    timeval tv{};
    tv.tv_sec = static_cast<long>(impl->startup_timeout_ms / 1000);
    tv.tv_usec = static_cast<long>((impl->startup_timeout_ms % 1000) * 1000);

#if defined(_WIN32) || defined(_WIN64)
    int sel = select(0, &readfds, nullptr, nullptr, &tv);
#else
    int sel = select(listen_sock + 1, &readfds, nullptr, nullptr, &tv);
#endif
    if (sel <= 0) {
        close_socket(listen_sock);
        impl->terminate_child();
        impl->set_estop("Timed out waiting for Python worker connection");
        return CORE_ERR_TIMEOUT;
    }

    SocketHandle client = accept(listen_sock, nullptr, nullptr);
    close_socket(listen_sock);
    if (client == kInvalidSocket) {
        impl->terminate_child();
        impl->set_estop("accept() failed for Python worker");
        return CORE_ERR_INTERNAL;
    }

    int nodelay = 1;
    setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

    impl->client_sock = client;
    impl->last_heartbeat_ns.store(now_ns());
    impl->state.store(CORE_STATE_RUNNING);
    return CORE_OK;
}

CoreStatus proxy_push_input(CoreModule* self, const CorePacket* packet) {
    auto* impl = as_impl(self);
    if (!impl || !packet) {
        return CORE_ERR_INVALID_ARG;
    }
    if (impl->state.load() != CORE_STATE_RUNNING) {
        return CORE_ERR_FATAL_ESTOP;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::string ptype = packet->type ? packet->type : "";
    std::string meta = packet->meta_json ? packet->meta_json : "{}";

    FrameHeader req_hdr{};
    req_hdr.msg_type = MSG_PACKET_REQ;
    req_hdr.packet_id = packet->packet_id;
    req_hdr.timestamp_ns = packet->timestamp_ns;
    req_hdr.type_len = static_cast<uint32_t>(ptype.size());
    req_hdr.meta_len = static_cast<uint32_t>(meta.size());
    req_hdr.data_len = static_cast<uint32_t>(packet->data_size);

    FrameHeader resp_hdr{};
    std::string resp_type;
    std::string resp_meta;
    std::vector<uint8_t> resp_data;

    {
        std::lock_guard<std::mutex> lock(impl->io_mutex);
        if (impl->client_sock == kInvalidSocket || !impl->is_child_alive()) {
            impl->set_estop("Python worker disconnected before push_input");
            return CORE_ERR_FATAL_ESTOP;
        }

        if (!send_all(impl->client_sock, &req_hdr, sizeof(req_hdr)) ||
            (!ptype.empty() && !send_all(impl->client_sock, ptype.data(), ptype.size())) ||
            (!meta.empty() && !send_all(impl->client_sock, meta.data(), meta.size())) ||
            (packet->data_size > 0 && !send_all(impl->client_sock, packet->data_ptr, packet->data_size))) {
            close_socket(impl->client_sock);
            impl->set_estop("Failed sending packet to Python worker");
            return CORE_ERR_FATAL_ESTOP;
        }

        if (!recv_all(impl->client_sock, &resp_hdr, sizeof(resp_hdr))) {
            close_socket(impl->client_sock);
            impl->set_estop("Python worker disconnected while awaiting response");
            return CORE_ERR_FATAL_ESTOP;
        }

        if (resp_hdr.type_len > 0) {
            resp_type.resize(resp_hdr.type_len);
            if (!recv_all(impl->client_sock, &resp_type[0], resp_hdr.type_len)) {
                close_socket(impl->client_sock);
                impl->set_estop("Failed reading response type from Python worker");
                return CORE_ERR_FATAL_ESTOP;
            }
        }
        if (resp_hdr.meta_len > 0) {
            resp_meta.resize(resp_hdr.meta_len);
            if (!recv_all(impl->client_sock, &resp_meta[0], resp_hdr.meta_len)) {
                close_socket(impl->client_sock);
                impl->set_estop("Failed reading response meta from Python worker");
                return CORE_ERR_FATAL_ESTOP;
            }
        }
        if (resp_hdr.data_len > 0) {
            resp_data.resize(resp_hdr.data_len);
            if (!recv_all(impl->client_sock, resp_data.data(), resp_hdr.data_len)) {
                close_socket(impl->client_sock);
                impl->set_estop("Failed reading response data from Python worker");
                return CORE_ERR_FATAL_ESTOP;
            }
        }
    }

    if (resp_hdr.msg_type == MSG_ERROR_RESP) {
        impl->set_estop("Python module error: " + resp_meta);
        return CORE_ERR_FAULT;
    }

    auto t1 = std::chrono::steady_clock::now();
    impl->avg_takt_ms.store(std::chrono::duration<double, std::milli>(t1 - t0).count());
    impl->last_heartbeat_ns.store(now_ns());

    if (impl->output_cb) {
        auto* owned = new OwnedProxyPacket();
        owned->type = resp_type.empty() ? "image_inspected_rgb" : resp_type;
        owned->meta_json = std::move(resp_meta);
        owned->data = std::move(resp_data);

        CorePacket out_pkt{};
        out_pkt.packet_id = resp_hdr.packet_id;
        out_pkt.timestamp_ns = resp_hdr.timestamp_ns;
        out_pkt.type = owned->type.c_str();
        out_pkt.data_ptr = owned->data.data();
        out_pkt.data_size = owned->data.size();
        out_pkt.meta_json = owned->meta_json.c_str();
        out_pkt.owner_ctx = owned;
        out_pkt.release_fn = &release_proxy_packet;

        return impl->output_cb(impl->bus_ctx, &out_pkt);
    }

    return CORE_OK;
}

CoreStatus proxy_get_health(CoreModule* self, CoreHealth* out_health) {
    auto* impl = as_impl(self);
    if (!impl || !out_health) {
        return CORE_ERR_INVALID_ARG;
    }

    if (impl->state.load() == CORE_STATE_RUNNING) {
        if (!impl->is_child_alive() || impl->client_sock == kInvalidSocket) {
            impl->set_estop("Watchdog: Python worker process terminated unexpectedly");
        }
    }

    std::memset(out_health, 0, sizeof(CoreHealth));
    out_health->state = impl->state.load();
    out_health->last_heartbeat_ns = impl->last_heartbeat_ns.load();
    out_health->avg_takt_ms = impl->avg_takt_ms.load();
    out_health->error_count = impl->error_count.load();
    out_health->last_error = impl->last_error.load();

    {
        std::lock_guard<std::mutex> lock(impl->err_msg_mutex);
        if (!impl->last_error_msg.empty()) {
            std::snprintf(out_health->last_error_msg,
                          sizeof(out_health->last_error_msg),
                          "%s",
                          impl->last_error_msg.c_str());
        }
    }

    if (out_health->state == CORE_STATE_ESTOP || out_health->last_error == CORE_ERR_FATAL_ESTOP) {
        return CORE_ERR_FATAL_ESTOP;
    }
    return CORE_OK;
}

CoreStatus proxy_stop(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return CORE_ERR_INVALID_ARG;
    }

    {
        std::lock_guard<std::mutex> lock(impl->io_mutex);
        if (impl->client_sock != kInvalidSocket) {
            if (impl->is_child_alive()) {
                FrameHeader req{};
                req.msg_type = MSG_SHUTDOWN_REQ;
                if (send_all(impl->client_sock, &req, sizeof(req))) {
                    FrameHeader ack{};
                    recv_all(impl->client_sock, &ack, sizeof(ack));
                }
            }
            close_socket(impl->client_sock);
        }
    }

    impl->terminate_child();
    if (impl->state.load() != CORE_STATE_ESTOP) {
        impl->state.store(CORE_STATE_STOPPED);
    }
    return CORE_OK;
}

void proxy_destroy(CoreModule* self) {
    auto* impl = as_impl(self);
    if (!impl) {
        return;
    }
    proxy_stop(self);
#if defined(_WIN32) || defined(_WIN64)
    if (impl->wsa_initialized) {
        WSACleanup();
        impl->wsa_initialized = false;
    }
#endif
    delete impl;
}

} // namespace

extern "C" CORE_SDK_EXPORT CoreStatus core_create_module(CoreModule** out_module) {
    if (!out_module) {
        return CORE_ERR_INVALID_ARG;
    }
    auto* impl = new PythonProxyImpl();
    impl->vtable.get_info = &proxy_get_info;
    impl->vtable.init = &proxy_init;
    impl->vtable.set_output_cb = &proxy_set_output_cb;
    impl->vtable.start = &proxy_start;
    impl->vtable.push_input = &proxy_push_input;
    impl->vtable.get_health = &proxy_get_health;
    impl->vtable.stop = &proxy_stop;
    impl->vtable.destroy = &proxy_destroy;
    impl->vtable.impl = impl;

    *out_module = &impl->vtable;
    return CORE_OK;
}
