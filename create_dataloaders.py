from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import polars as pl

from reweave.dataloader import DynamicBatchSampler, ThreadedDataLoader

# bucket key -> (lower_exclusive, upper_inclusive); None = unbounded.
BucketBounds = tuple[int | None, int | None]

# Columns every training parquet must have. `tools` is optional (rows
# without it train without tool definitions). The *_token_count columns
# other than total_token_count are informational metadata, not required.
REQUIRED_DATASET_COLUMNS = {"conversations", "context", "total_token_count"}


# --------------------------------------------------------------------------- #
# Loading + bucketing
# --------------------------------------------------------------------------- #
def _bucket_filter(lo: int | None, hi: int | None) -> pl.Expr:
    col = pl.col("total_token_count")
    cond = pl.lit(True)
    if lo is not None:
        cond = cond & (col > lo)
    if hi is not None:
        cond = cond & (col <= hi)
    return cond


def load_bucketed_pools(
    buckets: dict[int, BucketBounds],
    datasets: list[str],
) -> dict[str, dict[int, pl.DataFrame]]:
    """Load datasets into bucket pools. `datasets` are ".parquet"-less paths relative to the repo root."""
    assert len(set(datasets)) == len(datasets), f"Duplicate datasets in {datasets}"

    missing = [f"{ds}.parquet" for ds in datasets if not os.path.exists(f"{ds}.parquet")]
    if missing:
        shown = "\n  ".join(missing[:10])
        more = f"\n  ... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing)} dataset parquet file(s) not found:\n  {shown}{more}\n"
            "Download the Reweave preview datasets first, e.g.:\n"
            "  hf download --repo-type dataset cosense-labs/Reweave-Preview-Datasets "
            "--local-dir Reweave-Preview-Datasets\n"
            "Or point `datasets` at your own parquet files in the same "
            "schema (see README)."
        )

    bad_schema = []
    for ds in datasets:
        path = f"{ds}.parquet"
        cols = set(pl.read_parquet_schema(path).names())
        missing_cols = REQUIRED_DATASET_COLUMNS - cols
        if missing_cols:
            bad_schema.append(f"{path}: missing columns {sorted(missing_cols)}")
    if bad_schema:
        raise ValueError(
            "Dataset parquet files have the wrong schema:\n  "
            + "\n  ".join(bad_schema)
            + "\nRequired columns: conversations (chat message list), "
            "context (memory layer text), total_token_count (int, used for "
            "bucketing). `tools` is optional. See the Reweave-Preview-Datasets "
            "README for the full format, or adjust train_reweave.py to your "
            "own schema."
        )

    pools: dict[str, dict[int, pl.DataFrame]] = {}
    for ds_name in datasets:
        df = pl.read_parquet(f"{ds_name}.parquet")
        # df.filter(expr) panics on the arrow.json extension dtype in the "tools"
        # column (polars 2.0.0); filtering by a precomputed boolean Series avoids it.
        pools[ds_name] = {b: df.filter(df.select(_bucket_filter(lo, hi)).to_series()) for b, (lo, hi) in buckets.items()}
    return pools


# --------------------------------------------------------------------------- #
# Validation hold-out
# --------------------------------------------------------------------------- #
def allocate_evenly(n: int, capacity: dict[int, int]) -> dict[int, int]:
    """
    Distribute n rows as evenly as possible across buckets,
    respecting bucket capacities. Rows a bucket can't give are
    redistributed among buckets with remaining capacity.
    """
    alloc = {b: 0 for b in capacity}
    remaining = min(n, sum(capacity.values()))
    open_buckets = [b for b, c in capacity.items() if c > 0]

    while remaining and open_buckets:
        share, extra = divmod(remaining, len(open_buckets))

        for i, b in enumerate(open_buckets):
            want = share + (i < extra)
            take = min(want, capacity[b] - alloc[b])
            alloc[b] += take
            remaining -= take

        open_buckets = [b for b in open_buckets if alloc[b] < capacity[b]]

    return alloc


def holdout_validation(pools, val_criteria, val_seed):
    """
    Removes val rows from `pools` (in place).
    Returns val_data[criterion][bucket][ds_name] -> DataFrame.
    """
    rng = np.random.default_rng(val_seed)
    val_data = {}
    for criterion, specs in val_criteria.items():
        per_bucket: dict[int, dict[str, pl.DataFrame]] = defaultdict(dict)
        for ds_name, n_rows in specs:
            if ds_name not in pools:
                continue
            capacity = {b: df.height for b, df in pools[ds_name].items()}
            total = sum(capacity.values())
            alloc = allocate_evenly(n_rows, capacity)
            got = sum(alloc.values())
            if got < n_rows:
                print(f"[warn] {criterion}/{ds_name}: wanted {n_rows} rows, only {got} available")
            if total and got / total > 0.2:
                print(f"[warn] {criterion}/{ds_name}: val takes {got}/{total} rows of this dataset")
            for b, k in alloc.items():
                if k == 0:
                    continue
                df = pools[ds_name][b]
                perm = rng.permutation(df.height)
                per_bucket[b][ds_name] = df[perm[:k]]
                pools[ds_name][b] = df[perm[k:]]  # remainder stays available for train
        val_data[criterion] = dict(per_bucket)
    return val_data


def make_train_bucket_data(pools, buckets):
    return {b: [p[b] for p in pools.values() if p[b].height > 0] for b in buckets}


def make_val_bucket_data(per_bucket: dict[int, dict[str, pl.DataFrame]]):
    return {b: list(dfs.values()) for b, dfs in per_bucket.items() if dfs}


# --------------------------------------------------------------------------- #
# Dataloaders
# --------------------------------------------------------------------------- #
def _make_loader(buckets, bucket_data, bucket_probs, batch_size_per_bucket, tokenizer, prefetch_factor, device, static_random_seed=None):
    # Only buckets that actually have rows can be sampled; val criteria may not
    # cover every bucket, and empty train buckets carry no data either.
    active_buckets = [b for b in buckets if bucket_data.get(b)]

    sampler = DynamicBatchSampler(
        active_buckets,
        batch_size_per_bucket=batch_size_per_bucket,
        bucket_sampler_probs=bucket_probs,
        bucket_dfs=bucket_data,
        static_random_seed=static_random_seed,
    )
    return ThreadedDataLoader(sampler, tokenizer, prefetch_factor=prefetch_factor, device=device)


def build_dataloaders(
    tokenizer,
    buckets: dict[int, BucketBounds],
    batch_size_per_bucket: dict[int, int],
    bucket_probs: dict[int, float],
    datasets: list[str],
    val_criteria: dict[str, list],
    val_seed: int = 45,
    prefetch_factor: int = 3,
    device: str = "cuda",
):
    """
    Build train + validation dataloaders.

    `datasets` are paths without the ".parquet" extension.
    Validation rows are held out from the full bucketed pools first (seeded by
    `val_seed`), so the val split stays fixed; the remaining rows form the train pools.
    """
    train_pools = load_bucketed_pools(buckets, datasets)
    val_data = holdout_validation(train_pools, val_criteria, val_seed=val_seed)  # removes val rows from pools

    train_bucket_data = make_train_bucket_data(train_pools, buckets.keys())
    train_dataloader = _make_loader(
        buckets.keys(),
        train_bucket_data,
        bucket_probs,
        batch_size_per_bucket,
        tokenizer,
        prefetch_factor,
        device,
    )

    # ---- val (one dataloader per criterion) ----
    val_dataloaders = []
    for criterion, per_bucket in val_data.items():
        bucket_data = make_val_bucket_data(per_bucket)
        if not bucket_data:
            print(f"[warn] criterion '{criterion}' has no rows, skipping")
            continue
        # Sample buckets proportionally to the number of held-out rows in each.
        bucket_rows = {b: sum(df.height for df in dfs) for b, dfs in bucket_data.items()}
        total_rows = sum(bucket_rows.values())
        val_bucket_probs = {b: n / total_rows for b, n in bucket_rows.items()}
        loader = _make_loader(
            buckets.keys(),
            bucket_data,
            val_bucket_probs,
            batch_size_per_bucket,
            tokenizer,
            prefetch_factor,
            device,
            static_random_seed=val_seed,
        )
        val_dataloaders.append((criterion, loader))

    _print_summary(train_bucket_data, val_data)
    return train_dataloader, val_dataloaders


def _print_summary(train_bucket_data, val_data):
    print("TRAIN")
    for b, items in train_bucket_data.items():
        print(f"  bucket {b}: {len(items)} datasets, {sum(df.height for df in items):,} rows")
    print("VAL")
    for name, per_bucket in val_data.items():
        rows = {b: sum(df.height for df in d.values()) for b, d in per_bucket.items()}
        print(f"  {name}: {rows}")
