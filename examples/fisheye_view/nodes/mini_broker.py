## python mini_broker.py --port 6379
"""A minimal stand-in for the Redis server, for running the nodes on a machine without one (not for deployment).

It speaks the Redis protocol for just what the MSight nodes use: pub/sub (SUBSCRIBE, UNSUBSCRIBE, PUBLISH) and the
hash commands of the node and topic registry (HSET, HGET, HEXISTS, HDEL, HGETALL), plus PING, SELECT, CLIENT, DEL
and KEYS. As in Redis, a published message goes to the subscribers connected at that moment and is not stored.
"""
import argparse
import asyncio
import fnmatch


def bulk(v):
    return b"$-1\r\n" if v is None else b"$%d\r\n%s\r\n" % (len(v), v)


def array(items):
    return b"*%d\r\n" % len(items) + b"".join(items)


class Broker:
    def __init__(self):
        self.hashes = {}             # key -> {field: value}
        self.channels = {}           # channel -> set of writers

    async def read_command(self, reader):
        line = await reader.readline()
        if not line:
            return None
        if not line.startswith(b"*"):
            return line.split()
        args = []
        for _ in range(int(line[1:])):
            size = int((await reader.readline())[1:])
            args.append((await reader.readexactly(size + 2))[:-2])
        return args

    async def serve(self, reader, writer):
        mine = set()
        try:
            while True:
                args = await self.read_command(reader)
                if args is None:
                    break
                if not args:
                    continue
                writer.write(self.reply(args[0].upper(), args[1:], writer, mine))
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            for ch in mine:
                self.channels.get(ch, set()).discard(writer)
            writer.close()

    def reply(self, cmd, a, writer, mine):
        h = self.hashes
        if cmd == b"PUBLISH":
            subs = list(self.channels.get(a[0], ()))
            msg = array([bulk(b"message"), bulk(a[0]), bulk(a[1])])
            for w in subs:
                w.write(msg)
            return b":%d\r\n" % len(subs)
        if cmd == b"SUBSCRIBE":
            out = b""
            for ch in a:
                self.channels.setdefault(ch, set()).add(writer)
                mine.add(ch)
                out += array([bulk(b"subscribe"), bulk(ch), b":%d\r\n" % len(mine)])
            return out
        if cmd == b"UNSUBSCRIBE":
            out = b""
            for ch in (a or list(mine)):
                self.channels.get(ch, set()).discard(writer)
                mine.discard(ch)
                out += array([bulk(b"unsubscribe"), bulk(ch), b":%d\r\n" % len(mine)])
            return out or array([bulk(b"unsubscribe"), bulk(None), b":0\r\n"])
        if cmd == b"PING":
            if mine:
                return array([bulk(b"pong"), bulk(a[0] if a else b"")])
            return bulk(a[0]) if a else b"+PONG\r\n"
        if cmd == b"HSET":
            d = h.setdefault(a[0], {})
            new = sum(f not in d for f in a[1::2])
            d.update(zip(a[1::2], a[2::2]))
            return b":%d\r\n" % new
        if cmd == b"HGET":
            return bulk(h.get(a[0], {}).get(a[1]))
        if cmd == b"HEXISTS":
            return b":%d\r\n" % (a[1] in h.get(a[0], {}))
        if cmd == b"HDEL":
            return b":%d\r\n" % sum(h.get(a[0], {}).pop(f, None) is not None for f in a[1:])
        if cmd == b"HGETALL":
            return array([bulk(x) for kv in h.get(a[0], {}).items() for x in kv])
        if cmd == b"HKEYS":
            return array([bulk(k) for k in h.get(a[0], {})])
        if cmd == b"DEL":
            return b":%d\r\n" % sum(h.pop(k, None) is not None for k in a)
        if cmd == b"KEYS":
            return array([bulk(k) for k in h if fnmatch.fnmatchcase(k.decode(), a[0].decode())])
        if cmd == b"SCAN":
            pattern = a[a.index(b"MATCH") + 1].decode() if b"MATCH" in a else "*"
            return array([bulk(b"0"), array([bulk(k) for k in h if fnmatch.fnmatchcase(k.decode(), pattern)])])
        if cmd in (b"SELECT", b"CLIENT", b"QUIT", b"AUTH"):
            return b"+OK\r\n"
        return b"-ERR unknown command '%s'\r\n" % cmd


async def run(host, port):
    server = await asyncio.start_server(Broker().serve, host, port, limit=2 ** 20)
    print(f"[mini_broker] listening on {host}:{port}", flush=True)
    async with server:
        await server.serve_forever()


def start_in_thread(host="127.0.0.1", port=6379):
    import threading
    threading.Thread(target=lambda: asyncio.run(run(host, port)), daemon=True).start()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6379)
    args = ap.parse_args()
    asyncio.run(run(args.host, args.port))
