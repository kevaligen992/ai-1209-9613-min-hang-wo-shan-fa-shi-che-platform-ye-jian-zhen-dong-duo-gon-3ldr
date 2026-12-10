from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN, getcontext
from typing import Iterable, Sequence

from turbofan_tip_vib.blade_gap_masker.contracts import ScaledStationFeature
from turbofan_tip_vib.flutter_shard_sum.contracts import (
    ShardAccumulator,
    ShardDigestConflictError,
    ShardReductionError,
    StationShardStats,
    build_payload_digest,
)

getcontext().prec = 34
QUANT_STEP = Decimal("1e-12")


def _to_dec(val: float) -> Decimal:
    if not math.isfinite(val):
        raise ShardReductionError(f"non-finite value encountered during shard reduction: {val}")
    return Decimal(str(val))


def _station_digest_rows(station_stats: dict[str, StationShardStats]) -> list[list[object]]:
    rows: list[list[object]] = []
    for st_id in sorted(station_stats):
        st = station_stats[st_id]
        rows.append(
            [
                st_id,
                st.active_count,
                str(st.sum_harmonic_z.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                str(st.sum_amp_z.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                str(st.sum_clearance_z.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                str(st.max_harmonic_z.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                str(st.max_amp_z.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
            ]
        )
    return rows


class FlutterShardSumService:
    """Deterministically reduces blade-tip station features across micro-batches and shards."""

    def canonicalize_features(
        self, features: Iterable[ScaledStationFeature]
    ) -> tuple[ScaledStationFeature, ...]:
        ordered = sorted(features, key=lambda item: item.sort_key())
        return tuple(ordered)

    def reduce_shard(
        self,
        features: Iterable[ScaledStationFeature],
        model_weights: Sequence[float],
        shard_id: str = "shard-0",
        calibration_rev: str = "",
        config_digest: str = "",
    ) -> ShardAccumulator:
        if len(model_weights) != 4:
            raise ShardReductionError("model_weights must contain exactly 4 parameters")

        w_dec = tuple(_to_dec(float(v)) for v in model_weights)
        ordered = self.canonicalize_features(features)

        if not ordered:
            return ShardAccumulator(
                shard_id=shard_id,
                calibration_rev=calibration_rev,
                config_digest=config_digest,
                active_count=0,
                masked_count=0,
                sum_bias=Decimal("0"),
                sum_clearance_z=Decimal("0"),
                sum_amp_z=Decimal("0"),
                sum_harmonic_z=Decimal("0"),
                sum_label=Decimal("0"),
                sum_rpm=Decimal("0"),
                grad_bias=Decimal("0"),
                grad_clearance=Decimal("0"),
                grad_amp=Decimal("0"),
                grad_harmonic=Decimal("0"),
                station_counts={},
                canonical_digest=build_payload_digest({"shard_id": shard_id, "active": 0}),
            )

        rev = calibration_rev or ordered[0].calibration_rev
        digest = config_digest or ordered[0].config_digest

        active_count = 0
        masked_count = 0
        sum_b = Decimal("0")
        sum_c = Decimal("0")
        sum_a = Decimal("0")
        sum_h = Decimal("0")
        sum_y = Decimal("0")
        sum_rpm = Decimal("0")
        g_b = Decimal("0")
        g_c = Decimal("0")
        g_a = Decimal("0")
        g_h = Decimal("0")
        station_counts: dict[str, int] = {}
        stats_acc: dict[str, list] = {}
        active_keys: list[tuple[str, int, int, str]] = []

        for feat in ordered:
            if feat.calibration_rev != rev or feat.config_digest != digest:
                raise ShardDigestConflictError(
                    f"mixed calibration inside shard {shard_id}: "
                    f"{feat.calibration_rev}/{feat.config_digest} != {rev}/{digest}"
                )
            if not feat.active_mask or feat.weight == 0.0:
                masked_count += 1
                continue

            active_count += 1
            active_keys.append(feat.sort_key())
            station_counts[feat.station_id] = station_counts.get(feat.station_id, 0) + 1

            wt = _to_dec(feat.weight)
            x_b = Decimal("1")
            x_c = _to_dec(feat.clearance_z)
            x_a = _to_dec(feat.amp_z)
            x_h = _to_dec(feat.harmonic_z)
            y = _to_dec(feat.flutter_label)
            rpm = _to_dec(feat.rpm)

            sum_b += wt * x_b
            sum_c += wt * x_c
            sum_a += wt * x_a
            sum_h += wt * x_h
            sum_y += wt * y
            sum_rpm += wt * rpm

            pred = w_dec[0] * x_b + w_dec[1] * x_c + w_dec[2] * x_a + w_dec[3] * x_h
            err = (pred - y) * wt
            g_b += err * x_b
            g_c += err * x_c
            g_a += err * x_a
            g_h += err * x_h

            st = stats_acc.get(feat.station_id)
            if st is None:
                st = [0] + [Decimal("0")] * 10 + [Decimal("-Infinity"), Decimal("-Infinity")]
                stats_acc[feat.station_id] = st
            st[0] += 1
            st[1] += wt * x_b
            st[2] += wt * x_c
            st[3] += wt * x_a
            st[4] += wt * x_h
            st[5] += wt * y
            st[6] += wt * rpm
            st[7] += err * x_b
            st[8] += err * x_c
            st[9] += err * x_a
            st[10] += err * x_h
            if x_h > st[11]:
                st[11] = x_h
            if x_a > st[12]:
                st[12] = x_a

        station_stats = {
            st_id: StationShardStats.from_accumulator(vals)
            for st_id, vals in stats_acc.items()
        }

        canon_digest = build_payload_digest(
            {
                "rev": rev,
                "digest": digest,
                "active_count": active_count,
                "keys": [list(k) for k in active_keys],
                "sum_c": str(sum_c.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_a": str(sum_a.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_h": str(sum_h.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "stations": _station_digest_rows(station_stats),
            }
        )

        return ShardAccumulator(
            shard_id=shard_id,
            calibration_rev=rev,
            config_digest=digest,
            active_count=active_count,
            masked_count=masked_count,
            sum_bias=sum_b,
            sum_clearance_z=sum_c,
            sum_amp_z=sum_a,
            sum_harmonic_z=sum_h,
            sum_label=sum_y,
            sum_rpm=sum_rpm,
            grad_bias=g_b,
            grad_clearance=g_c,
            grad_amp=g_a,
            grad_harmonic=g_h,
            station_counts=station_counts,
            station_stats=station_stats,
            canonical_digest=canon_digest,
        )

    def merge_shards(
        self,
        shards: Sequence[ShardAccumulator],
        target_shard_id: str = "merged",
    ) -> ShardAccumulator:
        if not shards:
            raise ShardReductionError("cannot merge empty shard sequence")

        non_empty = [s for s in shards if s.calibration_rev or s.active_count > 0 or s.masked_count > 0]
        anchor = non_empty[0] if non_empty else shards[0]
        rev = anchor.calibration_rev
        digest = anchor.config_digest

        ordered_shards = sorted(shards, key=lambda s: s.shard_id)
        active_count = 0
        masked_count = 0
        sum_b = Decimal("0")
        sum_c = Decimal("0")
        sum_a = Decimal("0")
        sum_h = Decimal("0")
        sum_y = Decimal("0")
        sum_rpm = Decimal("0")
        g_b = Decimal("0")
        g_c = Decimal("0")
        g_a = Decimal("0")
        g_h = Decimal("0")
        merged_stations: dict[str, int] = {}
        merged_stats: dict[str, StationShardStats] = {}

        for shard in ordered_shards:
            if (shard.calibration_rev and rev and shard.calibration_rev != rev) or (
                shard.config_digest and digest and shard.config_digest != digest
            ):
                raise ShardDigestConflictError(
                    f"shard {shard.shard_id} calibration {shard.calibration_rev}/{shard.config_digest} "
                    f"conflicts with {rev}/{digest}"
                )
            active_count += shard.active_count
            masked_count += shard.masked_count
            sum_b += shard.sum_bias
            sum_c += shard.sum_clearance_z
            sum_a += shard.sum_amp_z
            sum_h += shard.sum_harmonic_z
            sum_y += shard.sum_label
            sum_rpm += shard.sum_rpm
            g_b += shard.grad_bias
            g_c += shard.grad_clearance
            g_a += shard.grad_amp
            g_h += shard.grad_harmonic
            for st_id, cnt in shard.station_counts.items():
                merged_stations[st_id] = merged_stations.get(st_id, 0) + cnt
            for st_id, st_stats in shard.station_stats.items():
                prev = merged_stats.get(st_id)
                merged_stats[st_id] = st_stats if prev is None else prev.merged_with(st_stats)

        merged_digest = build_payload_digest(
            {
                "rev": rev,
                "digest": digest,
                "active_count": active_count,
                "sum_c": str(sum_c.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_a": str(sum_a.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_h": str(sum_h.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "stations": _station_digest_rows(merged_stats),
            }
        )

        return ShardAccumulator(
            shard_id=target_shard_id,
            calibration_rev=rev,
            config_digest=digest,
            active_count=active_count,
            masked_count=masked_count,
            sum_bias=sum_b,
            sum_clearance_z=sum_c,
            sum_amp_z=sum_a,
            sum_harmonic_z=sum_h,
            sum_label=sum_y,
            sum_rpm=sum_rpm,
            grad_bias=g_b,
            grad_clearance=g_c,
            grad_amp=g_a,
            grad_harmonic=g_h,
            station_counts=merged_stations,
            station_stats=merged_stats,
            canonical_digest=merged_digest,
        )

    def adjust_shard_for_station_verdicts(
        self,
        shard: ShardAccumulator,
        quarantined_stations: Iterable[str] = (),
        damped_stations: Iterable[str] = (),
        damping_factor: float = 1.0,
    ) -> ShardAccumulator:
        """Rebuild a shard after station adjudication.

        Quarantined stations are excluded entirely (their evidence lives in the
        quarantine ledger, not the main ledger). Damped stations keep their sample
        count but contribute weight/gradient sums scaled by ``damping_factor``;
        their raw label/rpm sums are preserved for audit. Rebuilding from the
        exact per-station Decimal decomposition keeps the result identical for
        any micro-batch split or input permutation.
        """
        quarantined = set(quarantined_stations)
        damped = set(damped_stations) - quarantined
        if not quarantined and not damped:
            return shard
        if not shard.station_stats:
            raise ShardReductionError(
                f"shard {shard.shard_id} lacks per-station statistics; cannot apply station verdicts"
            )
        unknown = (quarantined | damped) - set(shard.station_stats)
        if unknown:
            raise ShardReductionError(
                f"station verdicts reference stations absent from shard {shard.shard_id}: {sorted(unknown)}"
            )
        factor = _to_dec(float(damping_factor))
        if factor < 0:
            raise ShardReductionError("damping_factor must be non-negative")

        active_count = 0
        sum_b = Decimal("0")
        sum_c = Decimal("0")
        sum_a = Decimal("0")
        sum_h = Decimal("0")
        sum_y = Decimal("0")
        sum_rpm = Decimal("0")
        g_b = Decimal("0")
        g_c = Decimal("0")
        g_a = Decimal("0")
        g_h = Decimal("0")
        kept_counts: dict[str, int] = {}
        kept_stats: dict[str, StationShardStats] = {}

        for st_id in sorted(shard.station_stats):
            if st_id in quarantined:
                continue
            st = shard.station_stats[st_id]
            scale = factor if st_id in damped else Decimal("1")
            active_count += st.active_count
            kept_counts[st_id] = st.active_count
            kept_stats[st_id] = st
            sum_b += st.sum_weight * scale
            sum_c += st.sum_clearance_z * scale
            sum_a += st.sum_amp_z * scale
            sum_h += st.sum_harmonic_z * scale
            sum_y += st.sum_label
            sum_rpm += st.sum_rpm
            g_b += st.grad_bias * scale
            g_c += st.grad_clearance * scale
            g_a += st.grad_amp * scale
            g_h += st.grad_harmonic * scale

        adjusted_digest = build_payload_digest(
            {
                "rev": shard.calibration_rev,
                "digest": shard.config_digest,
                "active_count": active_count,
                "sum_c": str(sum_c.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_a": str(sum_a.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "sum_h": str(sum_h.quantize(QUANT_STEP, rounding=ROUND_HALF_EVEN)),
                "stations": _station_digest_rows(kept_stats),
            }
        )

        return ShardAccumulator(
            shard_id=shard.shard_id,
            calibration_rev=shard.calibration_rev,
            config_digest=shard.config_digest,
            active_count=active_count,
            masked_count=shard.masked_count,
            sum_bias=sum_b,
            sum_clearance_z=sum_c,
            sum_amp_z=sum_a,
            sum_harmonic_z=sum_h,
            sum_label=sum_y,
            sum_rpm=sum_rpm,
            grad_bias=g_b,
            grad_clearance=g_c,
            grad_amp=g_a,
            grad_harmonic=g_h,
            station_counts=kept_counts,
            station_stats=kept_stats,
            canonical_digest=adjusted_digest,
        )

    def reduce_exact_decimal_sum(
        self, values: Sequence[float], masks: Sequence[bool], quantum: str = "1e-9"
    ) -> float:
        """Exact Decimal accumulation over masked readings without cumulative float drift."""
        if len(values) != len(masks):
            raise ShardReductionError("values and masks length mismatch")
        q = Decimal(quantum)
        total = Decimal("0")
        for val, active in zip(values, masks):
            if not active or not math.isfinite(val):
                continue
            total += Decimal(str(val))
        return float(total.quantize(q, rounding=ROUND_HALF_EVEN))
