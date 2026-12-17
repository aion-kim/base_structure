import argparse
import importlib.util
import json
import os
import socket
import struct
import sys
from typing import Any, Dict

MSG_PACKET_REQ = 1
MSG_PACKET_RESP = 2
MSG_SHUTDOWN_REQ = 3
MSG_SHUTDOWN_ACK = 4
MSG_ERROR_RESP = 5

HEADER_FMT = "<IQQIII"  # msg_type, packet_id, timestamp_ns, type_len, meta_len, data_len
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def parse_simple_yaml(path: str) -> Dict[str, Any]:
    """Dependency-free simple YAML key:value parser for flat module configs."""
    result: Dict[str, Any] = {}
    if not path or not os.path.exists(path):
        return result
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                result[key] = val[1:-1]
            elif val.lower() == "true":
                result[key] = True
            elif val.lower() == "false":
                result[key] = False
            else:
                try:
                    result[key] = int(val)
                except ValueError:
                    try:
                        result[key] = float(val)
                    except ValueError:
                        result[key] = val
    return result


def recv_exact(sock: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed by peer")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(
    sock: socket.socket,
    msg_type: int,
    packet_id: int,
    timestamp_ns: int,
    ptype: str,
    meta_json: str,
    data: bytes,
) -> None:
    type_b = ptype.encode("utf-8")
    meta_b = meta_json.encode("utf-8")
    header = struct.pack(
        HEADER_FMT,
        msg_type,
        packet_id,
        timestamp_ns,
        len(type_b),
        len(meta_b),
        len(data),
    )
    sock.sendall(header + type_b + meta_b + data)


def load_py_module(module_path: str):
    abs_path = os.path.abspath(module_path)
    spec = importlib.util.spec_from_file_location("protoa_py_module", abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Python module from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description="ProtoA Python Worker Host")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--module", type=str, required=True)
    parser.add_argument("--config", type=str, default="")
    args = parser.parse_args()

    print(f"[worker_host] Starting pid={os.getpid()} module={args.module} port={args.port}", flush=True)

    mod = load_py_module(args.module)
    cfg = parse_simple_yaml(args.config)
    if hasattr(mod, "init"):
        mod.init(cfg)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.connect(("127.0.0.1", args.port))
    print(f"[worker_host] Connected to 127.0.0.1:{args.port}", flush=True)

    try:
        while True:
            header_bytes = recv_exact(sock, HEADER_SIZE)
            msg_type, packet_id, timestamp_ns, type_len, meta_len, data_len = struct.unpack(
                HEADER_FMT, header_bytes
            )

            type_b = recv_exact(sock, type_len) if type_len > 0 else b""
            meta_b = recv_exact(sock, meta_len) if meta_len > 0 else b""
            data_b = recv_exact(sock, data_len) if data_len > 0 else b""

            if msg_type == MSG_SHUTDOWN_REQ:
                if hasattr(mod, "stop"):
                    mod.stop()
                send_frame(sock, MSG_SHUTDOWN_ACK, 0, 0, "", "{}", b"")
                print("[worker_host] Shutdown acknowledged", flush=True)
                break

            if msg_type == MSG_PACKET_REQ:
                ptype = type_b.decode("utf-8", errors="replace")
                meta = json.loads(meta_b.decode("utf-8")) if meta_b else {}
                try:
                    out_meta, out_data = mod.process(packet_id, timestamp_ns, ptype, meta, data_b)
                    out_meta_json = json.dumps(out_meta, separators=(",", ":"))
                    send_frame(
                        sock,
                        MSG_PACKET_RESP,
                        packet_id,
                        timestamp_ns,
                        ptype,
                        out_meta_json,
                        out_data,
                    )
                except Exception as exc:
                    err_json = json.dumps({"error": str(exc)})
                    send_frame(sock, MSG_ERROR_RESP, packet_id, timestamp_ns, ptype, err_json, b"")
    except ConnectionError:
        print("[worker_host] Connection closed", file=sys.stderr, flush=True)
        return 1
    finally:
        sock.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
