"""Feature definitions for the ranker, built from the interaction log as daily batch snapshots.

A snapshot row for day D summarises interactions up to the end of D and is stamped with the end of D,
the moment a daily batch job could have produced it. Windowed features (7/30-day popularity) are
on-demand differences of cumulative counts at t and t - window, so they stay correct for items that
had no activity on the query day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .store import Entity, FeatureStore, FeatureView, OnDemandFeatureView

DAY = 86400
WEEK, MONTH = 7 * DAY, 30 * DAY
item = Entity("item", "item")
user = Entity("user", "user")


def daily_cumulative(inter: pd.DataFrame, key: str) -> pd.DataFrame:
    d = inter.assign(day_end=(inter.ts // DAY + 1) * DAY)
    g = d.groupby([key, "day_end"], sort=True).agg(n=("ts", "size"), rsum=("rating", "sum"),
                                                   first=("ts", "min"), last=("ts", "max")).reset_index()
    g["cum_count"] = g.groupby(key).n.cumsum().astype(np.float64)
    g["cum_rating_sum"] = g.groupby(key).rsum.cumsum().astype(np.float64)
    g["first_ts"] = g.groupby(key)["first"].cummin().astype(np.float64)
    g["last_ts"] = g["last"].astype(np.float64)
    return g.rename(columns={"day_end": "ts"})[[key, "ts", "cum_count", "cum_rating_sum", "first_ts", "last_ts"]]


def _item_derived(df: pd.DataFrame) -> pd.DataFrame:
    c = df["cum_count"].fillna(0)
    now = df["event_timestamp"].astype(np.float64)
    return pd.DataFrame({
        "log_pop_all": np.log1p(c),
        "log_pop_7d": np.log1p(c - df[f"cum_count@-{WEEK}"].fillna(0)),
        "log_pop_30d": np.log1p(c - df[f"cum_count@-{MONTH}"].fillna(0)),
        "avg_rating": df["cum_rating_sum"] / df["cum_count"].where(c > 0),
        "item_age_days": (now - df["first_ts"]) / DAY,
        "item_days_since_last": (now - df["last_ts"]) / DAY,
    }, index=df.index)


ITEM_REFS = [f"item_derived:{f}" for f in
             ("log_pop_all", "log_pop_7d", "log_pop_30d", "avg_rating", "item_age_days", "item_days_since_last")]


def build_store(inter: pd.DataFrame) -> FeatureStore:
    """`inter` is the full interaction log; point-in-time joins decide what each query may see."""
    item_counts = FeatureView("item_counts", item, ["cum_count", "cum_rating_sum", "first_ts", "last_ts"],
                              daily_cumulative(inter, "item"))
    user_counts = FeatureView("user_counts", user, ["cum_count", "last_ts"],
                              daily_cumulative(inter, "user")[["user", "ts", "cum_count", "last_ts"]])
    item_derived = OnDemandFeatureView(
        "item_derived",
        ["item_counts:cum_count", "item_counts:cum_rating_sum", "item_counts:first_ts", "item_counts:last_ts",
         f"item_counts:cum_count@-{WEEK}", f"item_counts:cum_count@-{MONTH}"],
        [r.split(":")[1] for r in ITEM_REFS],
        _item_derived,
    )
    return FeatureStore().apply(item_counts, user_counts, item_derived)


def item_features_asof(store: FeatureStore, n_items: int, cutoff: int) -> pd.DataFrame:
    """Point-in-time item features for every item as of `cutoff` (one row per item, index = item id)."""
    ent = pd.DataFrame({"item": np.arange(n_items), "event_timestamp": cutoff})
    return store.get_historical_features(ent, ITEM_REFS).set_index("item")
