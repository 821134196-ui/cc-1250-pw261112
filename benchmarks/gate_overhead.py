"""Compare the writer cost of the two enable modes.

For each mode we run the same workload against a build that is parked in its
validation window:

* writers inserting *fresh* keys (not touched by validation),
* writers inserting or updating keys that validation must decide on.

``global`` parks every writer for the window; ``key`` parks only the second
class.  We report total parked time, per-writer latency, and throughput.

Run:  python3 -m benchmarks.gate_overhead
"""

from __future__ import annotations

import statistics
import threading
import time

from uniqidx.core import Store


def _workload(mode: str, n_fresh: int, n_affected: int, window: float, *, dirty: bool):
    store = Store()
    # A dirty starting table has a duplicate, so the build must fail.  A clean
    # table lets the build succeed and the index go live.
    if dirty:
        store.seed([{"name": "a"}, {"name": "dup"}, {"name": "dup"}])
    else:
        store.seed([{"name": "a"}, {"name": "dup"}, {"name": "dup-2"}])

    latencies: dict[str, list[float]] = {"fresh": [], "affected": []}
    blocked: dict[str, list[float]] = {"fresh": [], "affected": []}
    threads: list[threading.Thread] = []
    start = threading.Event()

    def writer(kind: str, name: str):
        start.wait()
        t0 = time.monotonic()
        txn = store.begin()
        txn.insert({"name": name})
        try:
            store.commit(txn)
        except Exception:
            pass
        dt = time.monotonic() - t0
        latencies[kind].append(dt)

    started_at = {}

    def hook(build):
        started_at["t"] = time.monotonic()
        for i in range(n_fresh):
            t = threading.Thread(target=writer, args=("fresh", f"fresh-{i}"))
            threads.append(t)
        for i in range(n_affected):
            kind = "dup" if dirty else "dup-2"
            t = threading.Thread(target=writer, args=("affected", kind))
            threads.append(t)
        for t in threads:
            t.start()
        start.set()
        # Hold the validation window open for a fixed duration.
        deadline = time.monotonic() + window
        while time.monotonic() < deadline:
            time.sleep(0.001)

    build = store.begin_unique_index(
        ("name",), mode=mode, hooks={"during_validation": hook}
    )
    build.scan()
    build.catch_up()
    t_build0 = time.monotonic()
    ok = build.validate_and_enable()
    build_wall = time.monotonic() - t_build0
    for t in threads:
        t.join(10.0)

    gate = build.gate
    total = len(threads)
    return {
        "mode": mode,
        "build_ok": ok,
        "build_status": build.status.name,
        "writers": total,
        "parked": gate.blocked_commits,
        "ran_through": gate.allowed_commits,
        "fresh_latency_ms": statistics.mean(latencies["fresh"]) * 1000,
        "affected_latency_ms": statistics.mean(latencies["affected"]) * 1000,
        "build_wall_ms": build_wall * 1000,
        "fresh_commits_landed": sum(
            1 for r in store.rows().values() if str(r.get("name", "")).startswith("fresh-")
        ),
    }


def main():
    window = 0.25
    for dirty in (False, True):
        label = "dirty start (build fails)" if dirty else "clean start (build succeeds)"
        print(f"== {label} ==")
        rows = [
            _workload(mode, n_fresh=24, n_affected=8, window=window, dirty=dirty)
            for mode in ("global", "key")
        ]
        header = "mode    parked/ran  fresh ms  affected ms  build ms  build"
        print(header)
        print("-" * len(header))
        for r in rows:
            print(
                f"{r['mode']:<7} {r['parked']:>3}/{r['ran_through']:<3}"
                f"     {r['fresh_latency_ms']:>8.2f}"
                f"    {r['affected_latency_ms']:>9.2f}"
                f"   {r['build_wall_ms']:>6.2f}"
                f"  {r['build_status']}"
            )
        g, k = rows
        print(
            f"  fresh-key writers: global parks {g['parked']}/{g['writers']},"
            f" key parks {k['parked']}/{k['writers']}"
        )
        if k["fresh_latency_ms"]:
            print(
                f"  fresh-key stall global/key:"
                f" {g['fresh_latency_ms'] / k['fresh_latency_ms']:.1f}x"
                f"  (key-mode fresh latency {k['fresh_latency_ms']:.2f} ms)"
            )
        if dirty:
            print(
                "  both modes fail on the same duplicate and install nothing;"
                " the difference is only which writers had to wait."
            )
        print()


if __name__ == "__main__":
    main()
