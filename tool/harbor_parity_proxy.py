"""harbor-parity: an HTTPS proxy that lets the agent reach only the model gateway.

The Harbor task gives the agent no network except the model endpoint. On this
machine the agent's processes may open TCP connections only to this proxy's port
(Landlock, codegen/landlock_exec.py --tcp-connect), and the proxy accepts only
`CONNECT <allowed host>:443`. Every request is logged.

usage: python harbor_parity_proxy.py --allow HOST --port PORT --log FILE
"""
import argparse
import asyncio
import time


async def pipe(reader, writer):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


def make_handler(allowed, log):
    async def handle(reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=30)
        except Exception:
            writer.close()
            return
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        parts = line.split()
        target = parts[1] if len(parts) >= 2 else ""
        ok = len(parts) >= 2 and parts[0] == "CONNECT" and target in allowed
        with open(log, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {'ALLOW' if ok else 'DENY'} {line[:200]}\n")
        if not ok:
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        host, port = target.rsplit(":", 1)
        try:
            up_reader, up_writer = await asyncio.wait_for(
                asyncio.open_connection(host, int(port)), timeout=30
            )
        except Exception:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await writer.drain()
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    return handle


async def serve(args):
    allowed = {f"{h}:443" for h in args.allow}
    server = await asyncio.start_server(
        make_handler(allowed, args.log), "127.0.0.1", args.port
    )
    async with server:
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow", action="append", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
