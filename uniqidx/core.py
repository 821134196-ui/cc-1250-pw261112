"""Online unique-index construction over a small MVCC table.

The model keeps the interesting parts explicit:

* commits are timestamped under one store lock and keep full row images in a
  version chain, so a build can scan a stable snapshot;
* transactions stage changes locally and unique checks are deferred to commit,
  against the *final* images only -- that is what lets one transaction swap the
  keys of two rows even though its intermediate state temporarily collides;
* a unique index is only enforced once it has been enabled; commits made while
  an online build is running are not constrained by the new index;
* commits that land after the scan snapshot are merged into the tentative index
  before enable (the catch-up pass), so the scan result and those committed
  changes are reconciled before the index becomes visible;
* two enable modes are modelled: ``global`` blocks every writer for the brief
  validation window, ``key`` blocks only writers touching keys whose decision
  is in question (currently duplicate keys) and validates concurrent fresh-key
  writes online against the tentative index;
* a failed build installs nothing and discards its tentative state, and a new
  build (a re-enable) can run immediately afterwards.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Iterable, Optional

__all__ = [
    "BuildError",
    "BuildGate",
    "BuildStatus",
    "Conflict",
    "IndexDefinition",
    "OnlineUniqueIndexBuild",
    "Owner",
    "Store",
    "Transaction",
    "UniquenessConflict",
]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Owner:
    """One row claiming a key at a particular point in the build."""

    rid: int
    txn_id: Optional[int]
    commit_ts: Optional[int]
    source: str  # "scan" | "post-scan" | "candidate" | "enabled-index"
    key: Optional[tuple[Any, ...]] = None


@dataclass(frozen=True)
class Conflict:
    key: Any
    owners: tuple[Owner, ...]
    origin: str = "scan"  # "scan" | "post-scan" | "online" | "enabled-index"

    def describe(self) -> str:
        who = ", ".join(
            f"rid={o.rid} txn={o.txn_id} commit={o.commit_ts} ({o.source})"
            for o in self.owners
        )
        return f"duplicate key {self.key!r} [{self.origin}]: {who}"


class UniquenessConflict(Exception):
    """A commit (or a build) would leave two rows with the same unique key."""

    def __init__(self, columns: tuple[str, ...], conflicts: list[Conflict]):
        self.columns = columns
        self.conflicts = conflicts
        super().__init__(
            f"unique index on {columns} violated: "
            + "; ".join(c.describe() for c in conflicts)
        )


class BuildError(Exception):
    pass


# ---------------------------------------------------------------------------
# Commit records and the index itself
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommitRecord:
    txn_id: int
    commit_ts: int
    snapshot_end: int
    changes: tuple[tuple[int, Optional[dict[str, Any]]], ...]
    kind: str = "commit"

    def changes_dict(self) -> dict[int, Optional[dict[str, Any]]]:
        return dict(self.changes)


@dataclass
class IndexDefinition:
    columns: tuple[str, ...]
    build_id: str
    entries: dict[tuple[Any, ...], int] = field(default_factory=dict)
    rid_to_key: dict[int, tuple[Any, ...]] = field(default_factory=dict)

    def lookup(self, **values: Any) -> Optional[int]:
        key = tuple(values[c] for c in self.columns)
        if any(v is None for v in key):
            return None
        return self.entries.get(key)


class BuildStatus(Enum):
    PENDING = auto()
    BUILDING = auto()  # scanning; commits are not constrained by the new index
    CATCHING_UP = auto()  # merging post-scan commits; still unconstrained
    VALIDATING = auto()  # gate engaged; commits touching affected keys wait
    ENABLED = auto()
    FAILED = auto()


# ---------------------------------------------------------------------------
# Write gate
# ---------------------------------------------------------------------------


class BuildGate:
    """Blocks commits that must not race with the validation decision.

    ``global`` blocks every writer while active.  ``key`` blocks only writers
    whose touched key set intersects ``affected_keys``; writers of fresh keys
    pass and are validated online against the tentative index.
    """

    def __init__(self, mode: str, affected_keys: Iterable[tuple[Any, ...]]):
        if mode not in ("global", "key"):
            raise ValueError("mode must be 'global' or 'key'")
        self.mode = mode
        self.affected_keys = set(affected_keys)
        self.active = True
        self.blocked_commits = 0
        self.allowed_commits = 0
        self._cond = threading.Condition()

    def enter(self, touched_keys: Iterable[tuple[Any, ...]]) -> bool:
        """Return True when the caller had to wait for the build to finish."""
        with self._cond:
            if not self.active:
                return False
            must_wait = self.mode == "global" or bool(set(touched_keys) & self.affected_keys)
            if not must_wait:
                self.allowed_commits += 1
                self._cond.notify_all()
                return False
            self.blocked_commits += 1
            self._cond.notify_all()
            while self.active:
                self._cond.wait()
            return True

    def release(self) -> None:
        with self._cond:
            self.active = False
            self._cond.notify_all()

    def wait_until(self, predicate: Callable[["BuildGate"], bool], timeout: float) -> None:
        """Test helper: wait until *predicate(self)* holds."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while not predicate(self):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting on build gate")
                self._cond.wait(remaining)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class Store:
    """A tiny MVCC table with deferred unique checks and online index builds."""

    def __init__(self, table: str = "users", *, defer_unique_checks: bool = True):
        self.table = table
        self.defer_unique_checks = defer_unique_checks
        self._lock = threading.RLock()
        self._rid_seq = itertools.count(1)
        self._txn_seq = itertools.count(1)
        self._build_seq = itertools.count(1)
        self._commit_ts = 0
        self._rows: dict[int, dict[str, Any]] = {}
        self._versions: dict[int, list[tuple[int, Optional[dict[str, Any]]]]] = {}
        self._commits: list[CommitRecord] = []
        self._commits_by_ts: dict[int, CommitRecord] = {}
        self._indexes: dict[tuple[str, ...], IndexDefinition] = {}
        self._active_build: Optional[OnlineUniqueIndexBuild] = None

    # -- introspection ---------------------------------------------------

    @property
    def commit_ts(self) -> int:
        with self._lock:
            return self._commit_ts

    @property
    def commits(self) -> tuple[CommitRecord, ...]:
        with self._lock:
            return tuple(self._commits)

    @property
    def indexes(self) -> dict[tuple[str, ...], IndexDefinition]:
        with self._lock:
            return dict(self._indexes)

    @property
    def active_build(self) -> Optional["OnlineUniqueIndexBuild"]:
        with self._lock:
            return self._active_build

    def row(self, rid: int) -> Optional[dict[str, Any]]:
        with self._lock:
            values = self._rows.get(rid)
            return None if values is None else dict(values)

    def rows(self) -> dict[int, dict[str, Any]]:
        with self._lock:
            return {rid: dict(v) for rid, v in self._rows.items()}

    def lookup(self, columns: tuple[str, ...], **values: Any) -> Optional[int]:
        with self._lock:
            index = self._indexes.get(tuple(columns))
            if index is None:
                raise BuildError(f"no enabled index on {tuple(columns)}")
            return index.lookup(**values)

    def rows_at(self, snapshot_end: int) -> dict[int, dict[str, Any]]:
        """Rows visible to a reader whose boundary is *snapshot_end*."""
        with self._lock:
            out: dict[int, dict[str, Any]] = {}
            for rid, versions in self._versions.items():
                visible: Optional[dict[str, Any]] = None
                for ts, values in versions:
                    if ts < snapshot_end:
                        visible = values
                    else:
                        break
                if visible is not None:
                    out[rid] = dict(visible)
            return out

    # -- key helpers -----------------------------------------------------

    @staticmethod
    def key_of(
        values: dict[str, Any], columns: tuple[str, ...]
    ) -> Optional[tuple[Any, ...]]:
        key = tuple(values[c] for c in columns)
        # SQL-style unique indexes do not constrain NULLs.
        if any(v is None for v in key):
            return None
        return key

    def _owner_of(self, rid: int, *, source: str = "enabled-index") -> Owner:
        """Owner of the newest committed version of *rid*.  Caller holds the lock."""
        versions = self._versions.get(rid, [])
        chosen_ts: Optional[int] = None
        for ts, _values in versions:
            if ts <= self._commit_ts:
                chosen_ts = ts
            else:
                break
        if chosen_ts is None:
            return Owner(rid=rid, txn_id=None, commit_ts=None, source="none")
        record = self._commits_by_ts.get(chosen_ts)
        return Owner(
            rid=rid,
            txn_id=None if record is None else record.txn_id,
            commit_ts=chosen_ts,
            source=source,
        )

    def _build_owner(self, rid: int) -> Owner:
        """Owner attribution for a conflict found during a build."""
        owner = self._owner_of(rid, source="scan")
        if owner.commit_ts is not None:
            builder = self._active_build
            scan_snapshot = builder.scan_snapshot if builder is not None else self._commit_ts + 1
            if owner.commit_ts >= scan_snapshot:
                owner = Owner(
                    rid=owner.rid,
                    txn_id=owner.txn_id,
                    commit_ts=owner.commit_ts,
                    source="post-scan",
                )
        return owner

    # -- transactions ----------------------------------------------------

    def begin(self) -> "Transaction":
        with self._lock:
            snapshot_end = self._commit_ts + 1
            return Transaction(
                store=self, txn_id=next(self._txn_seq), snapshot_end=snapshot_end
            )

    def seed(self, rows: Iterable[dict[str, Any]]) -> list[int]:
        txn = self.begin()
        rids = [txn.insert(values) for values in rows]
        self.commit(txn)
        return rids

    def commit(self, txn: "Transaction") -> CommitRecord:
        """Commit *txn*; final images are checked, never intermediate ones."""
        if txn._finished:
            raise BuildError("transaction already finished")

        while True:
            # Phase 1: compute the final images and the build gate that governs
            # this commit.  The gate is entered outside the store lock so the
            # build can acquire that lock to release parked writers.
            with self._lock:
                images = txn._final_images()
                builder = self._active_build
                gate = (
                    builder.gate
                    if builder is not None and builder.status is BuildStatus.VALIDATING
                    else None
                )
                touched = (
                    self._touched_keys(images, builder.columns) if gate else set()
                )

            waited = gate.enter(touched) if gate is not None else False

            # Phase 2/3: apply under the lock.  The build may have enabled, or
            # failed, while we waited; a new validation window may also have
            # opened after phase 1.  Re-read and retry when the window we based
            # our decision on is gone.
            with self._lock:
                builder = self._active_build
                online = False
                if builder is not None and builder.status is BuildStatus.VALIDATING:
                    if builder.gate is not gate or (
                        builder.mode == "global" and not waited
                    ):
                        continue
                    online = builder.mode == "key" and not waited

                images = txn._final_images()
                if online:
                    builder.check_online(images, txn.txn_id)
                self._check_enabled_indexes(txn.txn_id, images)

                commit_ts = self._commit_ts + 1
                self._commit_ts = commit_ts

                actual: list[tuple[int, Optional[dict[str, Any]]]] = []
                for rid, values in images.items():
                    stored = None if values is None else dict(values)
                    if stored is None:
                        self._rows.pop(rid, None)
                    else:
                        self._rows[rid] = stored
                    self._versions.setdefault(rid, []).append((commit_ts, stored))
                    actual.append((rid, stored))

                self._maintain_indexes(actual)

                record = CommitRecord(
                    txn_id=txn.txn_id,
                    commit_ts=commit_ts,
                    snapshot_end=txn.snapshot_end,
                    changes=tuple(actual),
                    kind="commit",
                )
                self._commits.append(record)
                self._commits_by_ts[commit_ts] = record

                if online:
                    # The writer passed the key-mode gate; fold its committed
                    # changes into the tentative index so validation sees them.
                    builder.extend_tentative(record)

                txn._finished = True
                txn._commit_record = record
                return record

    def _touched_keys(
        self,
        images: dict[int, Optional[dict[str, Any]]],
        columns: tuple[str, ...],
    ) -> set[tuple[Any, ...]]:
        touched: set[tuple[Any, ...]] = set()
        for rid, values in images.items():
            old = self._rows.get(rid)
            if old is not None:
                key = self.key_of(old, columns)
                if key is not None:
                    touched.add(key)
            if values is not None:
                key = self.key_of(values, columns)
                if key is not None:
                    touched.add(key)
        return touched

    def _maintain_indexes(
        self, actual: list[tuple[int, Optional[dict[str, Any]]]]
    ) -> None:
        """Apply a batch of row images to every enabled index.

        Removals happen before additions so a transaction may swap keys.
        """
        for cols, index in self._indexes.items():
            for rid, values in actual:
                old_key = index.rid_to_key.pop(rid, None)
                if old_key is not None:
                    index.entries.pop(old_key, None)
        for cols, index in self._indexes.items():
            for rid, values in actual:
                if values is None:
                    continue
                key = self.key_of(values, cols)
                if key is not None:
                    index.entries[key] = rid
                    index.rid_to_key[rid] = key

    def _check_enabled_indexes(
        self,
        txn_id: int,
        images: dict[int, Optional[dict[str, Any]]],
    ) -> None:
        own = set(images)
        for cols, index in self._indexes.items():
            conflicts: list[Conflict] = []
            seen: dict[tuple[Any, ...], int] = {}
            for rid, values in images.items():
                if values is None:
                    continue
                key = self.key_of(values, cols)
                if key is None:
                    continue
                existing = index.entries.get(key)
                if existing is not None and existing not in own:
                    conflicts.append(
                        Conflict(
                            key,
                            (
                                Owner(rid, txn_id, None, "candidate", key),
                                self._owner_of(existing, source="enabled-index"),
                            ),
                            origin="enabled-index",
                        )
                    )
                if key in seen:
                    conflicts.append(
                        Conflict(
                            key,
                            (
                                Owner(seen[key], txn_id, None, "candidate", key),
                                Owner(rid, txn_id, None, "candidate", key),
                            ),
                            origin="candidate",
                        )
                    )
                else:
                    seen[key] = rid
            if conflicts:
                raise UniquenessConflict(cols, conflicts)

    # -- build entry points ----------------------------------------------

    def begin_unique_index(
        self,
        columns: Iterable[str],
        *,
        mode: str = "global",
        build_id: Optional[str] = None,
        hooks: Optional[dict[str, Callable[["OnlineUniqueIndexBuild"], None]]] = None,
    ) -> "OnlineUniqueIndexBuild":
        cols = tuple(columns)
        with self._lock:
            if self._active_build is not None:
                raise BuildError(
                    f"build {self._active_build.build_id!r} is still active"
                )
            if cols in self._indexes:
                raise BuildError(f"unique index on {cols} is already enabled")
            builder = OnlineUniqueIndexBuild(
                self,
                columns=cols,
                mode=mode,
                build_id=build_id or f"build-{next(self._build_seq)}",
                hooks=hooks,
            )
            self._active_build = builder
            return builder

    def create_unique_index(
        self,
        columns: Iterable[str],
        *,
        mode: str = "global",
        build_id: Optional[str] = None,
        hooks: Optional[dict[str, Callable[["OnlineUniqueIndexBuild"], None]]] = None,
    ) -> "OnlineUniqueIndexBuild":
        builder = self.begin_unique_index(
            columns, mode=mode, build_id=build_id, hooks=hooks
        )
        builder.run()
        return builder


# ---------------------------------------------------------------------------
# Transaction
# ---------------------------------------------------------------------------


class Transaction:
    """Staged row changes; uniqueness is checked on final images at commit."""

    def __init__(self, store: Store, txn_id: int, snapshot_end: int):
        self.store = store
        self.txn_id = txn_id
        self.snapshot_end = snapshot_end
        self._inserts: dict[int, dict[str, Any]] = {}
        self._updates: dict[int, dict[str, Any]] = {}
        self._deletes: set[int] = set()
        self._finished = False
        self._commit_record: Optional[CommitRecord] = None

    # -- staging ---------------------------------------------------------

    def insert(self, values: dict[str, Any]) -> int:
        with self.store._lock:
            self._ensure_open()
            rid = next(self.store._rid_seq)
            backup = self._backup()
            self._inserts[rid] = dict(values)
            self._immediate_check(backup)
            return rid

    def update(self, rid: int, patch: dict[str, Any]) -> None:
        with self.store._lock:
            self._ensure_open()
            backup = self._backup()
            if rid in self._inserts:
                self._inserts[rid].update(patch)
            else:
                self._updates.setdefault(rid, {}).update(patch)
            self._immediate_check(backup)

    def delete(self, rid: int) -> None:
        with self.store._lock:
            self._ensure_open()
            backup = self._backup()
            if rid in self._inserts:
                del self._inserts[rid]
                self._updates.pop(rid, None)
            else:
                self._deletes.add(rid)
            self._immediate_check(backup)

    def abort(self) -> None:
        with self.store._lock:
            self._inserts.clear()
            self._updates.clear()
            self._deletes.clear()
            self._finished = True

    def read(self, rid: int) -> Optional[dict[str, Any]]:
        with self.store._lock:
            if rid in self._inserts:
                return {**self._inserts[rid], **self._updates.get(rid, {})}
            row = self.store.rows_at(self.snapshot_end).get(rid)
            if row is None:
                return None
            row.update(self._updates.get(rid, {}))
            return row

    # -- internals -------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._finished:
            raise BuildError("transaction already finished")

    def _backup(self) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], set[int]]:
        return (
            {rid: dict(v) for rid, v in self._inserts.items()},
            {rid: dict(v) for rid, v in self._updates.items()},
            set(self._deletes),
        )

    def _restore(self, backup) -> None:
        inserts, updates, deletes = backup
        self._inserts = inserts
        self._updates = updates
        self._deletes = deletes

    def _immediate_check(self, backup) -> None:
        """Optional non-deferred mode, used to show the swap contrast."""
        if self.store.defer_unique_checks:
            return
        try:
            self.store._check_enabled_indexes(self.txn_id, self._final_images())
        except Exception:
            self._restore(backup)
            raise

    def _final_images(self) -> dict[int, Optional[dict[str, Any]]]:
        """Final row images for every rid this transaction touches.

        Only this result is ever checked for uniqueness.  Intermediate states
        created by individual statements are deliberately ignored.
        """
        images: dict[int, Optional[dict[str, Any]]] = {}
        for rid, values in self._inserts.items():
            images[rid] = {**values, **self._updates.get(rid, {})}
        for rid, patch in self._updates.items():
            if rid in self._inserts:
                continue
            base = self.store._rows.get(rid)
            if base is None:
                raise BuildError(f"row {rid} no longer exists")
            images[rid] = {**base, **patch}
        for rid in self._deletes:
            if rid in self._inserts:
                continue
            images[rid] = None
        return images

    def __enter__(self) -> "Transaction":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.abort()
        return False


# ---------------------------------------------------------------------------
# Online build
# ---------------------------------------------------------------------------


class OnlineUniqueIndexBuild:
    """Scan, catch up, validate, then enable -- or fail cleanly."""

    def __init__(
        self,
        store: Store,
        *,
        columns: tuple[str, ...],
        mode: str,
        build_id: str,
        hooks: Optional[dict[str, Callable[["OnlineUniqueIndexBuild"], None]]] = None,
    ):
        self.store = store
        self.columns = columns
        self.mode = mode
        self.build_id = build_id
        self.hooks = dict(hooks or {})
        self.status = BuildStatus.PENDING
        self.scan_snapshot: Optional[int] = None
        self.enable_ts: Optional[int] = None
        self.affected_keys: set[tuple[Any, ...]] = set()
        self.conflicts: list[Conflict] = []
        self.error: Optional[str] = None
        self.gate: Optional[BuildGate] = None
        self.commits_merged = 0
        self.installed_index: Optional[IndexDefinition] = None

        # Tentative view: rid -> current key, and key -> {rid}.  A set is used
        # because duplicates are possible until validation resolves them.
        self._tent_rids: dict[int, tuple[Any, ...]] = {}
        self._tent_keys: dict[tuple[Any, ...], set[int]] = {}
        self._applied_ts: set[int] = set()
        self.scan_boundary_ts = 0

    # -- public stepping API ---------------------------------------------

    def scan(self) -> None:
        with self.store._lock:
            if self.status is not BuildStatus.PENDING:
                raise BuildError(f"cannot scan a build in status {self.status.name}")
            self.status = BuildStatus.BUILDING
            self.scan_snapshot = self.store._commit_ts + 1
            self.scan_boundary_ts = self.store._commit_ts
            rows = self.store.rows_at(self.scan_snapshot)
            for rid, values in rows.items():
                key = self.store.key_of(values, self.columns)
                if key is not None:
                    self._tent_add(rid, key)

        # A scan is not instantaneous: hooks here let commits land right after
        # the snapshot was read but before catch-up notices them.
        self._run_hook("after_scan")

    def catch_up(self) -> None:
        with self.store._lock:
            self.status = BuildStatus.CATCHING_UP
            self._merge_commits(self.store._commit_ts)

        self._run_hook("during_catch_up")

        with self.store._lock:
            self._merge_commits(self.store._commit_ts)

    def validate_and_enable(self) -> bool:
        with self.store._lock:
            if self.status not in (BuildStatus.BUILDING, BuildStatus.CATCHING_UP):
                raise BuildError(
                    f"cannot validate a build in status {self.status.name}"
                )
            self._merge_commits(self.store._commit_ts)
            self.affected_keys = {
                key for key, rids in self._tent_keys.items() if len(rids) > 1
            }
            self.gate = BuildGate(self.mode, self.affected_keys)
            self.status = BuildStatus.VALIDATING

        # Validation is the expensive window.  Hook runs with the store lock
        # free; key-mode writers may commit fresh keys here and be validated
        # online, while blocked writers are parked on the gate.
        self._run_hook("during_validation")

        with self.store._lock:
            self._merge_commits(self.store._commit_ts)
            conflicts = self._collect_conflicts()
            if conflicts:
                self._fail(conflicts)
                ok = False
            else:
                self._enable()
                ok = True

        self._run_hook("after_enable" if ok else "after_fail")
        return ok

    def run(self) -> bool:
        self.scan()
        self.catch_up()
        return self.validate_and_enable()

    # -- tentative index bookkeeping -------------------------------------

    def _tent_add(self, rid: int, key: tuple[Any, ...]) -> None:
        self._tent_remove(rid)
        self._tent_rids[rid] = key
        self._tent_keys.setdefault(key, set()).add(rid)

    def _tent_remove(self, rid: int) -> None:
        old = self._tent_rids.pop(rid, None)
        if old is None:
            return
        rids = self._tent_keys.get(old)
        if rids is not None:
            rids.discard(rid)
            if not rids:
                del self._tent_keys[old]

    def _merge_commits(self, target_ts: int) -> int:
        """Replay commits from the last applied boundary through *target_ts*.

        Commits up to ``scan_boundary_ts`` are already reflected in the rows
        the scan read, so only strictly later commits need replaying.
        """
        merged = 0
        for record in self.store._commits:
            if record.kind != "commit":
                continue
            if record.commit_ts <= self.scan_boundary_ts:
                continue
            if record.commit_ts > target_ts:
                break
            if record.commit_ts in self._applied_ts:
                continue
            self._apply_record(record)
            merged += 1
        self.commits_merged += merged
        return merged

    def _apply_record(self, record: CommitRecord) -> None:
        self._applied_ts.add(record.commit_ts)
        for rid, values in record.changes:
            key = (
                None
                if values is None
                else self.store.key_of(values, self.columns)
            )
            if key is None:
                self._tent_remove(rid)
            else:
                self._tent_add(rid, key)

    def extend_tentative(self, record: CommitRecord) -> None:
        """Called under the store lock by a key-mode writer that was let through."""
        self._merge_commits(record.commit_ts)

    # -- online validation of concurrent writers -------------------------

    def check_online(
        self, images: dict[int, Optional[dict[str, Any]]], txn_id: int
    ) -> None:
        """Validate a writer allowed through the key-mode gate.

        Must see the tentative index *after* a no longer accurate view has been
        ruled out: first release the writer's own rids from it, then require
        every key it is about to claim to be free.
        """
        own = set(images)
        view: dict[tuple[Any, ...], set[int]] = {
            key: set(rids) for key, rids in self._tent_keys.items()
        }
        for rid in own:
            old = self._tent_rids.get(rid)
            if old is None:
                continue
            rids = view.get(old)
            if rids is not None:
                rids.discard(rid)
                if not rids:
                    del view[old]

        conflicts: list[Conflict] = []
        seen: dict[tuple[Any, ...], int] = {}
        for rid, values in images.items():
            if values is None:
                continue
            key = self.store.key_of(values, self.columns)
            if key is None:
                continue
            others = view.get(key)
            if others:
                existing = sorted(others)[0]
                conflicts.append(
                    Conflict(
                        key,
                        (
                            Owner(rid, txn_id, None, "candidate", key),
                            self.store._build_owner(existing),
                        ),
                        origin="online",
                    )
                )
            if key in seen:
                conflicts.append(
                    Conflict(
                        key,
                        (
                            Owner(seen[key], txn_id, None, "candidate", key),
                            Owner(rid, txn_id, None, "candidate", key),
                        ),
                        origin="candidate",
                    )
                )
            else:
                seen[key] = rid
            view.setdefault(key, set()).add(rid)

        if conflicts:
            raise UniquenessConflict(self.columns, conflicts)

    # -- final decision ---------------------------------------------------

    def _collect_conflicts(self) -> list[Conflict]:
        conflicts: list[Conflict] = []
        for key, rids in sorted(
            ((k, v) for k, v in self._tent_keys.items() if len(v) > 1),
            key=lambda kv: (kv[0] is not None, str(kv[0])),
        ):
            owners = []
            for rid in sorted(rids):
                owner = self.store._build_owner(rid)
                owners.append(
                    Owner(
                        rid=owner.rid,
                        txn_id=owner.txn_id,
                        commit_ts=owner.commit_ts,
                        source=owner.source,
                        key=key,
                    )
                )
            origin = "post-scan" if any(o.source == "post-scan" for o in owners) else "scan"
            conflicts.append(Conflict(key, tuple(owners), origin=origin))
        return conflicts

    def _enable(self) -> None:
        assert self.gate is not None and self.gate.active
        self.store._commit_ts += 1
        self.enable_ts = self.store._commit_ts
        entries: dict[tuple[Any, ...], int] = {}
        rid_to_key: dict[int, tuple[Any, ...]] = {}
        for rid, key in self._tent_rids.items():
            entries[key] = rid
            rid_to_key[rid] = key
        index = IndexDefinition(
            columns=self.columns, build_id=self.build_id, entries=entries, rid_to_key=rid_to_key
        )
        self.store._indexes[self.columns] = index
        self.installed_index = index
        record = CommitRecord(
            txn_id=0,
            commit_ts=self.enable_ts,
            snapshot_end=self.enable_ts,
            changes=(),
            kind="index_enable",
        )
        self.store._commits.append(record)
        self.store._commits_by_ts[self.enable_ts] = record
        self.status = BuildStatus.ENABLED
        if self.store._active_build is self:
            self.store._active_build = None
        self.gate.release()

    def _fail(self, conflicts: list[Conflict]) -> None:
        assert self.gate is not None and self.gate.active
        self.conflicts = conflicts
        self.error = "; ".join(c.describe() for c in conflicts)
        # Clean up every tentative artefact: no partial index may survive.
        self._tent_rids.clear()
        self._tent_keys.clear()
        self.status = BuildStatus.FAILED
        if self.store._active_build is self:
            self.store._active_build = None
        self.gate.release()

    def _run_hook(self, name: str) -> None:
        hook = self.hooks.get(name)
        if hook is not None:
            hook(self)
