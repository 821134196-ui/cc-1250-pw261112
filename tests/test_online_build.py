"""Online unique-index build: catch-up, conflict attribution, cleanup, gates."""

import threading
import time
import unittest

from uniqidx.core import BuildStatus, Store, UniquenessConflict


class CatchUpBoundaryTests(unittest.TestCase):
    """Commits crossing the scan tail / enable boundary are merged, not lost."""

    def setUp(self):
        self.store = Store()
        self.rids = self.store.seed(
            [{"name": f"k{i}"} for i in range(5)]
        )

    def _count(self, build, pattern):
        keys = set()
        for record in self.store.commits:
            if record.kind != "commit":
                continue
            for rid, values in record.changes:
                if values is not None and values.get("name", "").startswith(pattern):
                    keys.add(rid)
        return len(keys)

    def test_commit_after_scan_before_enable_is_indexed(self):
        build = self.store.begin_unique_index(("name",))
        build.scan()

        # A fresh-key insert lands after the scan snapshot.
        txn = self.store.begin()
        txn.insert({"name": "late"})
        late = self.store.commit(txn)
        self.assertGreaterEqual(late.commit_ts, build.scan_snapshot)

        build.catch_up()
        self.assertGreaterEqual(build.commits_merged, 1)
        self.assertTrue(build.validate_and_enable())
        self.assertEqual(self.store.lookup(("name",), name="late") is not None, True)

    def test_unconstrained_commit_does_not_fail_build(self):
        build = self.store.begin_unique_index(("name",))
        build.scan()
        txn = self.store.begin()
        txn.insert({"name": "fresh"})
        self.store.commit(txn)  # not checked against the tentative index
        build.catch_up()
        ok = build.validate_and_enable()
        self.assertTrue(ok)

    def test_commit_that_creates_duplicate_fails_build(self):
        # No enabled index, so a plain commit can create a duplicate after the
        # scan.  It must be caught by catch-up, not silently indexed.
        build = self.store.begin_unique_index(("name",))
        build.scan()
        duplicate = self.store.begin()
        duplicate.insert({"name": "k0"})
        self.store.commit(duplicate)
        build.catch_up()
        ok = build.validate_and_enable()
        self.assertFalse(ok)
        self.assertEqual(build.status, BuildStatus.FAILED)
        self.assertEqual(build.conflicts[0].key, ("k0",))
        self.assertNoneInstalled()

    def assertNoneInstalled(self):
        self.assertNotIn(("name",), self.store.indexes)
        self.assertIsNone(self.store.active_build)

    def test_conflict_attribution_spans_scan_and_post_scan(self):
        build = self.store.begin_unique_index(("name",))
        build.scan()
        txn = self.store.begin()
        txn.insert({"name": "k1"})
        self.store.commit(txn)
        build.catch_up()
        ok = build.validate_and_enable()
        self.assertFalse(ok)
        sources = {o.source for o in build.conflicts[0].owners}
        self.assertEqual(sources, {"scan", "post-scan"})
        # The post-scan owner carries the commit that introduced it.
        post = [o for o in build.conflicts[0].owners if o.source == "post-scan"][0]
        self.assertIsNotNone(post.commit_ts)
        self.assertIsNotNone(post.txn_id)

    def test_failed_build_can_be_retried_after_repair(self):
        build = self.store.begin_unique_index(("name",))
        build.scan()
        dupe = self.store.begin()
        dupe.insert({"name": "k0"})
        dupe_rid = None
        record = self.store.commit(dupe)
        self.assertFalse(build.validate_and_enable())
        self.assertEqual(build.status, BuildStatus.FAILED)

        # Repair the data, then run a new build (the re-enable path).
        repair = self.store.begin()
        for rid, values in record.changes:
            if values is not None:
                dupe_rid = rid
        repair.update(dupe_rid, {"name": "k0-repaired"})
        self.store.commit(repair)

        retry = self.store.create_unique_index(("name",))
        self.assertEqual(retry.status, BuildStatus.ENABLED)
        self.assertEqual(
            self.store.lookup(("name",), name="k0-repaired"), dupe_rid
        )


class GlobalGateTests(unittest.TestCase):
    """``global`` mode: every writer is parked during validation."""

    def _setup(self):
        store = Store()
        store.seed([{"name": "a"}, {"name": "b"}])
        return store

    def test_blocked_commit_waits_then_succeeds(self):
        store = self._setup()
        result = {}
        threads = []

        def writer():
            txn = store.begin()
            txn.insert({"name": "new"})
            store.commit(txn)
            result["done"] = time.monotonic()

        def hook(build):
            # Start the writer while validation is in progress; it must block.
            t = threading.Thread(target=writer)
            threads.append(t)
            t.start()
            build.gate.wait_until(lambda g: g.blocked_commits >= 1, 5.0)
            result["blocked_at"] = time.monotonic()

        build = store.begin_unique_index(("name",), mode="global", hooks={"during_validation": hook})
        build.scan()
        build.catch_up()
        build.validate_and_enable()

        for t in threads:
            t.join(5.0)
        result["unblocked_at"] = time.monotonic()
        self.assertIn("done", result)
        self.assertGreaterEqual(result["done"], result["blocked_at"])
        self.assertEqual(build.gate.blocked_commits, 1)
        self.assertEqual(store.lookup(("name",), name="new") is not None, True)

    def test_blocked_writer_conflicts_against_final_index(self):
        store = self._setup()
        errors = []

        def writer():
            txn = store.begin()
            txn.insert({"name": "a"})
            try:
                store.commit(txn)
            except UniquenessConflict as exc:
                errors.append(exc)

        def hook(build):
            t = threading.Thread(target=writer)
            t.start()
            build.gate.wait_until(lambda g: g.blocked_commits >= 1, 5.0)

        build = store.begin_unique_index(("name",), mode="global", hooks={"during_validation": hook})
        build.scan()
        build.catch_up()
        build.validate_and_enable()
        # Give the writer a moment to observe the enabled index.
        time.sleep(0.05)
        self.assertEqual(build.status, BuildStatus.ENABLED)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].conflicts[0].origin, "enabled-index")

    def test_commit_that_enters_scan_tail_but_before_gate(self):
        # A writer that commits during the scan (no gate yet) is merged by
        # catch-up and is allowed, because there is no enabled index.
        store = self._setup()

        def hook(build):
            txn = store.begin()
            txn.insert({"name": "during-scan"})
            store.commit(txn)

        build = store.begin_unique_index(
            ("name",), mode="global", hooks={"after_scan": hook}
        )
        build.scan()
        build.catch_up()
        self.assertTrue(build.validate_and_enable())
        self.assertEqual(
            store.lookup(("name",), name="during-scan") is not None, True
        )


class KeyGateTests(unittest.TestCase):
    """``key`` mode: only writers touching affected keys are parked."""

    def _setup_duplicate(self):
        store = Store()
        store.seed([{"name": "a"}, {"name": "dup"}, {"name": "dup"}])
        return store

    def test_fresh_key_writer_passes_while_duplicate_writer_blocks(self):
        store = self._setup_duplicate()
        outcome = {}
        threads = []

        def fresh_writer():
            txn = store.begin()
            txn.insert({"name": "fresh"})
            store.commit(txn)
            outcome["fresh"] = "committed"

        def duplicate_writer():
            txn = store.begin()
            txn.insert({"name": "dup"})
            try:
                store.commit(txn)
                outcome["dup"] = "committed-after-failed-build"
            except UniquenessConflict as exc:
                outcome["dup_error"] = exc

        def hook(build):
            f = threading.Thread(target=fresh_writer)
            d = threading.Thread(target=duplicate_writer)
            threads.extend([f, d])
            f.start()
            build.gate.wait_until(lambda g: g.allowed_commits >= 1, 5.0)
            d.start()
            build.gate.wait_until(lambda g: g.blocked_commits >= 1, 5.0)

        build = store.begin_unique_index(
            ("name",), mode="key", hooks={"during_validation": hook}
        )
        build.scan()
        build.catch_up()
        ok = build.validate_and_enable()
        for t in threads:
            t.join(5.0)
        self.assertFalse(ok)  # pre-existing duplicates still fail the build
        self.assertEqual(build.status, BuildStatus.FAILED)
        self.assertEqual(outcome.get("fresh"), "committed")
        self.assertEqual(build.gate.allowed_commits, 1)
        self.assertEqual(build.gate.blocked_commits, 1)
        # A failed build installs nothing, so the parked duplicate writer is
        # not constrained once it wakes up -- the failure must be atomic.
        self.assertEqual(outcome.get("dup"), "committed-after-failed-build")
        self.assertIsNotNone(store.lookup_row_by_name("fresh"))
        self.assertNotIn(("name",), store.indexes)

    def test_single_fresh_writer_inside_validation_commits(self):
        store = Store()
        store.seed([{"name": "a"}])
        outcome = {}
        threads = []

        def writer():
            txn = store.begin()
            txn.insert({"name": "target"})
            store.commit(txn)
            outcome["first"] = "ok"

        def hook(build):
            t = threading.Thread(target=writer)
            threads.append(t)
            t.start()
            build.gate.wait_until(lambda g: g.allowed_commits >= 1, 5.0)

        build = store.begin_unique_index(
            ("name",), mode="key", hooks={"during_validation": hook}
        )
        build.scan()
        build.catch_up()
        # Clean data: the build must succeed even though a fresh-key writer
        # committed inside the validation window.
        self.assertTrue(build.validate_and_enable())
        for t in threads:
            t.join(5.0)
        self.assertEqual(outcome["first"], "ok")
        self.assertEqual(store.lookup(("name",), name="target") is not None, True)

    def test_racing_fresh_writers_same_key_one_wins(self):
        store = Store()
        store.seed([{"name": "a"}])
        results = []
        threads = []
        barrier = threading.Barrier(2)

        def writer():
            txn = store.begin()
            txn.insert({"name": "contended"})
            barrier.wait()
            try:
                store.commit(txn)
                results.append("ok")
            except UniquenessConflict as exc:
                self.assertIn(exc.conflicts[0].origin, ("online", "enabled-index"))
                results.append("conflict")

        def hook(build):
            for _ in range(2):
                t = threading.Thread(target=writer)
                threads.append(t)
                t.start()
            build.gate.wait_until(
                lambda g: g.allowed_commits >= 2, 5.0
            )

        build = store.begin_unique_index(
            ("name",), mode="key", hooks={"during_validation": hook}
        )
        build.scan()
        build.catch_up()
        self.assertTrue(build.validate_and_enable())
        for t in threads:
            t.join(5.0)
        self.assertEqual(sorted(results), ["conflict", "ok"])
        riders = [r for r, v in store.rows().items() if v["name"] == "contended"]
        self.assertEqual(len(riders), 1)
        self.assertEqual(store.lookup(("name",), name="contended"), riders[0])

    def test_update_to_duplicate_of_scan_is_caught_online(self):
        store = Store()
        a, b = store.seed([{"name": "a"}, {"name": "b"}])
        outcome = {}
        threads = []

        def writer():
            txn = store.begin()
            txn.update(b, {"name": "a"})
            try:
                store.commit(txn)
                outcome["r"] = "committed"
            except UniquenessConflict:
                outcome["r"] = "conflict"

        def hook(build):
            t = threading.Thread(target=writer)
            threads.append(t)
            t.start()
            build.gate.wait_until(lambda g: g.allowed_commits >= 1, 5.0)

        build = store.begin_unique_index(
            ("name",), mode="key", hooks={"during_validation": hook}
        )
        build.scan()
        build.catch_up()
        self.assertTrue(build.validate_and_enable())
        for t in threads:
            t.join(5.0)
        # "a" is held by the scan result, so the key-mode writer is allowed
        # through the gate (its old key b is not affected) but must be rejected
        # by the online check.
        self.assertEqual(outcome["r"], "conflict")
        self.assertEqual(store.row(b)["name"], "b")
        self.assertEqual(store.lookup(("name",), name="a"), a)


def _lookup_row_by_name(self, name):
    for rid, values in self.rows().items():
        if values.get("name") == name:
            return rid
    return None


Store.lookup_row_by_name = _lookup_row_by_name


if __name__ == "__main__":
    unittest.main()
