"""A small Feast-style feature store.

Concepts mirror Feast: `Entity`, `FeatureView` (keyed, timestamped rows from an offline source, with a TTL),
`OnDemandFeatureView` (features derived at request time from other views), an offline store queried with
point-in-time-correct joins, and an online store filled by `materialize` and updated by stream `push`.

Point-in-time correctness is the leakage guard: `get_historical_features` joins, for every entity row with
an `event_timestamp`, the latest feature row whose timestamp is *strictly earlier* than the event (and not
older than the TTL). A training example therefore can never see a feature value computed after it.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Entity:
    name: str
    join_key: str


@dataclass
class FeatureView:
    name: str
    entity: Entity
    features: list[str]
    source: pd.DataFrame  # columns: join_key, timestamp_field, *features
    timestamp_field: str = "ts"
    ttl_s: int | None = None

    def __post_init__(self):
        self.source = self.source.sort_values(self.timestamp_field, kind="stable").reset_index(drop=True)


@dataclass
class OnDemandFeatureView:
    """Derived features: fn(entity_df with the joined inputs) -> DataFrame of new columns."""

    name: str
    inputs: list[str]  # "view:feature" references (may include lagged refs "view:feature@-<seconds>")
    features: list[str]
    fn: Callable[[pd.DataFrame], pd.DataFrame]


@dataclass
class FeatureStore:
    views: dict[str, FeatureView] = field(default_factory=dict)
    odfvs: dict[str, OnDemandFeatureView] = field(default_factory=dict)
    online: dict[str, dict] = field(default_factory=dict)  # view -> {key: {feature: value, "_ts": ts}}

    def apply(self, *objs) -> FeatureStore:
        for o in objs:
            (self.odfvs if isinstance(o, OnDemandFeatureView) else self.views)[o.name] = o
        return self

    # ------------------------------------------------------------------ offline
    def _asof(self, entity_df: pd.DataFrame, view: FeatureView, feats: list[str], lag_s: int = 0,
              suffix: str = "") -> pd.DataFrame:
        key, tsf = view.entity.join_key, view.timestamp_field
        left = entity_df[[key, "event_timestamp"]].copy()
        left["_row"] = np.arange(len(left))
        left["_t"] = left["event_timestamp"].astype("int64") - lag_s
        left = left.sort_values("_t", kind="stable")
        right = view.source[[key, tsf] + feats].rename(columns={tsf: "_ft"})
        right["_ft"] = right["_ft"].astype("int64")
        j = pd.merge_asof(left, right, left_on="_t", right_on="_ft", by=key, direction="backward",
                          allow_exact_matches=False)
        if view.ttl_s is not None:
            stale = (j["_t"] - j["_ft"]) > view.ttl_s
            j.loc[stale, feats] = np.nan
        j = j.sort_values("_row").reset_index(drop=True)
        return j[feats].rename(columns={f: f + suffix for f in feats})

    def get_historical_features(self, entity_df: pd.DataFrame, refs: list[str]) -> pd.DataFrame:
        """entity_df needs the join keys and an `event_timestamp` column (unix seconds).

        refs: "view:feature", "view:feature@-<lag seconds>" (value as of event - lag), or "odfv:feature".
        """
        out = entity_df.reset_index(drop=True).copy()
        need = self._expand(refs)
        for (view, lag), feats in need.items():
            v = self.views[view]
            suffix = "" if lag == 0 else f"@-{lag}"
            out = pd.concat([out, self._asof(out, v, feats, lag, suffix)], axis=1)
        for name, odfv in self.odfvs.items():
            if any(r.startswith(name + ":") for r in refs):
                out = pd.concat([out, odfv.fn(out)], axis=1)
        keep = list(entity_df.columns) + [r.split(":", 1)[1] for r in refs]
        return out[[c for c in keep if c in out.columns]]

    def _expand(self, refs: list[str]) -> dict[tuple[str, int], list[str]]:
        need: dict[tuple[str, int], list[str]] = {}
        todo = list(refs)
        for r in refs:
            v = r.split(":", 1)[0]
            if v in self.odfvs:
                todo += self.odfvs[v].inputs
        for r in todo:
            v, f = r.split(":", 1)
            if v in self.odfvs:
                continue
            lag = 0
            if "@-" in f:
                f, lag_s = f.split("@-")
                lag = int(lag_s)
            lst = need.setdefault((v, lag), [])
            if f not in lst:
                lst.append(f)
        return need

    # ------------------------------------------------------------------ online
    def materialize(self, end_ts: int, lags: tuple[int, ...] = ()) -> None:
        """Load the latest row per key strictly before end_ts into the online store (plus lagged snapshots)."""
        for name, v in self.views.items():
            for lag in (0, *lags):
                src = v.source[v.source[v.timestamp_field] < end_ts - lag]
                last = src.groupby(v.entity.join_key, sort=False).tail(1)
                tag = name if lag == 0 else f"{name}@-{lag}"
                self.online[tag] = {
                    k: {**{f: row[f] for f in v.features}, "_ts": row[v.timestamp_field]}
                    for k, row in zip(last[v.entity.join_key].tolist(), last.to_dict("records"))
                }

    def push(self, view: str, rows: list[dict]) -> None:
        """Stream update of the online store (e.g. from the Kafka consumer)."""
        v = self.views[view]
        store = self.online.setdefault(view, {})
        for r in rows:
            k = r[v.entity.join_key]
            cur = store.get(k, {})
            store[k] = {**cur, **{f: r[f] for f in v.features if f in r}, "_ts": r.get(v.timestamp_field)}

    def get_online_features(self, refs: list[str], keys: list, now: int) -> pd.DataFrame:
        """Serve features for `keys` from the online store; `now` plays the role of event_timestamp."""
        cols: dict[str, list] = {"event_timestamp": [now] * len(keys)}
        odfv_inputs = [i for r in refs if (v := r.split(":", 1)[0]) in self.odfvs for i in self.odfvs[v].inputs]
        todo = list(refs) + odfv_inputs
        for r in todo:
            v, f = r.split(":", 1)
            if v in self.odfvs or f in cols:
                continue
            tag = v if "@-" not in f else f"{v}@-{f.split('@-')[1]}"
            fname = f.split("@-")[0]
            store = self.online.get(tag, {})
            cols[f] = [store.get(k, {}).get(fname, np.nan) for k in keys]
        df = pd.DataFrame(cols)
        for name, odfv in self.odfvs.items():
            if any(r.startswith(name + ":") for r in refs):
                df = pd.concat([df, odfv.fn(df)], axis=1)
        return df[[r.split(":", 1)[1] for r in refs if r.split(":", 1)[1] in df.columns]]
