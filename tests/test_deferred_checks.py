"""Deferred uniqueness checks and online build lifecycle tests."""

import unittest

from uniqidx.core import (
    BuildError,
    BuildStatus,
    Store,
    UniquenessConflict,
)


class DeferredCheckTests(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.rid_a = None

    def seed(self):
        self.a, self.b = self.store.seed([{"name": "a"}, {"name": "b"}])
        self.store.create_unique_index(("name",))

    def test_swap_two_keys_in_one_transaction(self):
        self.seed()
        # Row a -> b and row b -> a.  After the first UPDATE the table would
        # contain b twice; only the final images are checked.
        txn = self.store.begin()
        txn.update(self.a, {"name": "b"})
        txn.update(self.b, {"name": "a"})
        self.store.commit(txn)
        self.assertEqual(self.store.row(self.a)["name"], "b")
        self.assertEqual(self.store.row(self.b)["name"], "a")
        self.assertEqual(self.store.lookup(("name",), name="a"), self.b)
        self.assertEqual(self.store.lookup(("name",), name="b"), self.a)

    def test_swap_via_single_rid_cycle_of_three(self):
        self.seed()
        third = self.store.begin()
        rid = third.insert({"name": "c"})
        self.store.commit(third)
        txn = self.store.begin()
        txn.update(self.a, {"name": "b"})
        txn.update(self.b, {"name": "c"})
        txn.update(rid, {"name": "a"})
        self.store.commit(txn)
        self.assertEqual(
            [self.store.row(r)["name"] for r in (self.a, self.b, rid)],
            ["b", "c", "a"],
        )

    def test_eager_check_rejects_intermediate_state(self):
        store = Store(defer_unique_checks=False)
        a, b = store.seed([{"name": "a"}, {"name": "b"}])
        store.create_unique_index(("name",))
        txn = store.begin()
        with self.assertRaises(UniquenessConflict) as caught:
            txn.update(a, {"name": "b"})
        self.assertEqual(caught.exception.conflicts[0].key, ("b",))
        txn.abort()

    def test_same_transaction_inserting_duplicate_is_rejected(self):
        self.seed()
        txn = self.store.begin()
        txn.insert({"name": "x"})
        txn.insert({"name": "x"})
        with self.assertRaises(UniquenessConflict) as caught:
            self.store.commit(txn)
        self.assertEqual(caught.exception.conflicts[0].origin, "candidate")

    def test_delete_then_insert_same_key_in_one_transaction(self):
        self.seed()
        txn = self.store.begin()
        txn.delete(self.a)
        txn.insert({"name": "a"})
        self.store.commit(txn)
        self.assertIsNone(self.store.row(self.a))

    def test_key_update_can_free_old_key_for_later_commit(self):
        self.seed()
        txn = self.store.begin()
        txn.update(self.a, {"name": "z"})
        self.store.commit(txn)
        txn2 = self.store.begin()
        txn2.insert({"name": "a"})
        self.store.commit(txn2)


class BuildBasicsTests(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.a, self.b, self.c = self.store.seed(
            [{"name": "a"}, {"name": "b"}, {"name": "c"}]
        )

    def test_build_scan_and_enable(self):
        build = self.store.create_unique_index(("name",))
        self.assertEqual(build.status, BuildStatus.ENABLED)
        self.assertIsNotNone(build.enable_ts)
        self.assertEqual(build.commits_merged, 0)
        self.assertEqual(len(self.store.indexes[("name",)].entries), 3)
        self.assertEqual(self.store.lookup(("name",), name="b"), self.b)

    def test_index_enforced_after_enable(self):
        self.store.create_unique_index(("name",))
        txn = self.store.begin()
        txn.insert({"name": "b"})
        with self.assertRaises(UniquenessConflict) as caught:
            self.store.commit(txn)
        self.assertEqual(caught.exception.conflicts[0].origin, "enabled-index")

    def test_second_build_on_same_columns_is_refused(self):
        self.store.create_unique_index(("name",))
        with self.assertRaises(BuildError):
            self.store.begin_unique_index(("name",))

    def test_null_keys_are_not_constrained(self):
        self.store.begin().insert({"name": None})
        self.store.create_unique_index(("name",))
        txn = self.store.begin()
        txn.insert({"name": None})
        self.store.commit(txn)


if __name__ == "__main__":
    unittest.main()
