# Deferred unique checks + online unique-index builds

A small, self-contained model of two related features:

1. **Deferred uniqueness checks.** Transactions stage their changes and uniqueness
   is checked only against the *final* row images at commit. That is what makes
   `UPDATE a SET key='b'; UPDATE b SET key='a'` legal in one transaction, even
   though the intermediate state contains `b` twice.
2. **Online unique-index construction.** The new index is scanned from a stable
   snapshot, commits made after the scan are merged into a tentative index, and
   only then is the index enabled. During the whole build old transactions may
   still commit writes that the new index does not constrain. A build that finds
   a collision fails atomically (nothing is installed) and can be retried.

Run the tests and the overhead comparison:

```
python3 -m unittest discover -s tests -v
python3 -m benchmarks.gate_overhead
```

## Model

`uniqidx/core.py` is the whole implementation; there are no external
dependencies.

* `Store` holds a single table (`rid -> row image`) plus per-row version
  chains (`commit_ts -> image`). Commits are timestamped under one lock, so a
  scan gets a consistent snapshot.
* `Transaction` stages inserts/updates/deletes. `Store.commit` computes the
  final images, checks enabled indexes, applies the rows, and maintains every
  enabled index in the same critical section.
* `OnlineUniqueIndexBuild` has explicit phases:

  | phase | writer visibility |
  | --- | --- |
  | `BUILDING` (scan) | new index not enforced at all |
  | `CATCHING_UP` (merge post-scan commits) | new index not enforced |
  | `VALIDATING` (gate engaged) | affected writers park; the rest are checked online |
  | `ENABLED` | index enforced for everyone |
  | `FAILED` | nothing installed, retry allowed |

  The scan snapshot is `scan_snapshot = commit_ts + 1`; catch-up replays every
  commit with `commit_ts > scan boundary`, so a commit that lands between the
  scan tail and the enable boundary is either indexed (if its key is free) or
  reported as a `post-scan` conflict owner.

## Two enable modes

* `mode="global"` — every writer is parked for the whole validation window. One
  linearisation point, simple, but the entire table stalls.
* `mode="key"` — only writers whose touched key set intersects the build's
  *affected keys* (the keys that currently have more than one claimant) are
  parked. Writers of fresh keys pass through and are validated online against
  the tentative index before their commit is applied, so two concurrent
  fresh-key writers for the same key cannot both win.

`benchmarks/gate_overhead.py` runs the same writer mix against both modes with a
fixed validation window. Representative output (0.25 s window, 24 fresh-key
writers, 8 writers touching an affected key):

```
clean start (build succeeds)
mode    parked/ran  fresh ms  affected ms  build ms  build
global  32/0         251.87       250.37   256.77  ENABLED
key      0/32          0.04         0.06   255.07  ENABLED

dirty start (build fails)
mode    parked/ran  fresh ms  affected ms  build ms  build
global  32/0         251.50       250.72   255.47  FAILED
key      8/24          0.05       248.94   255.96  FAILED
```

The full-table stall moves from *every* writer to only the writers whose keys
are actually in question (8 of 32 in the dirty case, 0 of 32 in the clean case).
The writers that remain parked pay the same window in both modes; fresh-key
writers pay essentially nothing.

## Conflict attribution

Every conflict carries `(key, owners)` where each owner has `rid`, `txn_id`,
`commit_ts` and a `source`:

* `scan` — the row was in the scan snapshot;
* `post-scan` — the row was committed after the scan snapshot and merged during
  catch-up (this is how a commit that crossed the boundary is attributed to the
  transaction that made it);
* `candidate` — the committing transaction's own row;
* `enabled-index` — the row already held the key in a live index.

A conflict with mixed `scan`/`post-scan` owners is tagged `origin="post-scan"`,
which is the case the boundary test asserts.

## Interaction with deferred checks

Both features share the rule "check final images only". The gate's
`_touched_keys` includes both the old and new image of every row, so an
update that moves a row *onto* an affected key is parked, while an insert of a
brand-new key is not. Because the index is only enforced after `ENABLED`, a
writer that parks during validation is re-checked in phase 3 against whatever
the build finally decided (enabled index, or nothing if the build failed).

## Tests

* `tests/test_deferred_checks.py` — key swaps (two rows and a three-row cycle),
  eager-mode contrast, same-transaction duplicates, delete-then-insert, NULL
  keys.
* `tests/test_online_build.py` — commits before/after the scan boundary, post-scan
  duplicates failing the build, conflict attribution, failed-build cleanup and
  retry, global-mode parking, key-mode fresh/affected split, online check of
  concurrent fresh-key writers and of an update onto a scanned key.
