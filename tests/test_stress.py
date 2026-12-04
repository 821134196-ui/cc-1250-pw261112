"""Randomised concurrency checks for the online build.

Invariant: whenever a build reports ENABLED, the installed index contains
exactly one entry per live non-NULL key and matches a fresh scan of the table.
Every concurrent writer either committed a row that the index knows about, or
was rejected by an enabled index or an online check.
"""

import random
import threading
import unittest

from uniqidx.core import BuildStatus, Store, UniquenessConflict


def _aligned(store, columns=("name",)):
    index = store.indexes.get(tuple(columns))
    assert index is not None
    live = {}
    for rid, values in store.rows().items():
        key = Store.key_of(values, tuple(columns))
        if key is not None:
            live[key] = rid
    return index.entries == live, index.entries, live


class StressTests(unittest.TestCase):
    def _run(self, mode, dirty, seed, n_writers=12):
        rng = random.Random(seed)
        store = Store()
        base = [{"name": f"k{i}"} for i in range(20)]
        if dirty:
            base.append({"name": "k0"})  # duplicate -> build must fail
        store.seed(base)

        results = []
        threads = []
        stop = threading.Event()

        def writer(idx):
            while not stop.is_set():
                txn = store.begin()
                choice = rng.randint(0, 3)
                if choice == 0:
                    txn.insert({"name": f"new-{idx}-{rng.randint(0, 5)}"})
                elif choice == 1:
                    rids = list(store.rows())
                    if rids:
                        rid = rng.choice(rids)
                        txn.update(rid, {"name": f"k{rng.randint(0, 19)}"})
                elif choice == 2:
                    rids = list(store.rows())
                    if len(rids) > 1:
                        rid = rng.choice(rids)
                        targets = [r for r in rids if r != rid]
                        txn.update(rid, {"name": store.rows()[rng.choice(targets)]["name"]})
                try:
                    store.commit(txn)
                    results.append("ok")
                except UniquenessConflict:
                    results.append("conflict")
                    txn.abort()
                except Exception as exc:  # pragma: no cover - diagnostics
                    results.append(f"error:{exc!r}")
                break  # one attempt per thread; the stress loop restarts threads

        def hook(build):
            for _ in range(n_writers):
                t = threading.Thread(target=writer, args=(len(threads),))
                threads.append(t)
                t.start()

        build = store.begin_unique_index(
            ("name",), mode=mode, hooks={"during_validation": hook}
        )
        build.scan()
        build.catch_up()
        ok = build.validate_and_enable()
        for t in threads:
            t.join(10.0)
        stop.set()
        self.assertFalse(any(isinstance(r, str) and r.startswith("error") for r in results), results)
        return build, ok, store

    def test_key_mode_clean_index_matches_rescan(self):
        for seed in range(5):
            build, ok, store = self._run("key", dirty=False, seed=seed)
            if build.status is BuildStatus.ENABLED:
                aligned, entries, live = _aligned(store)
                self.assertTrue(aligned, (entries, live))
            else:
                self.assertEqual(build.status, BuildStatus.FAILED)
                self.assertNotIn(("name",), store.indexes)

    def test_global_mode_dirty_failure_installs_nothing(self):
        for seed in range(3):
            build, ok, store = self._run("global", dirty=True, seed=seed)
            self.assertFalse(ok)
            self.assertEqual(build.status, BuildStatus.FAILED)
            self.assertNotIn(("name",), store.indexes)
            self.assertIsNone(store.active_build)

    def test_retry_after_successful_repair(self):
        store = Store()
        store.seed([{"name": "a"}, {"name": "b"}, {"name": "a"}])
        build = store.create_unique_index(("name",))
        self.assertEqual(build.status, BuildStatus.FAILED)
        # Repair, then rebuild.
        dup_rid = [rid for rid, v in store.rows().items() if v["name"] == "a"][1]
        fix = store.begin()
        fix.update(dup_rid, {"name": "a2"})
        store.commit(fix)
        retry = store.create_unique_index(("name",))
        self.assertEqual(retry.status, BuildStatus.ENABLED)
        aligned, entries, live = _aligned(store)
        self.assertTrue(aligned)


if __name__ == "__main__":
    unittest.main()
