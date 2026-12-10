from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


class ShardReductionError(ValueError):
    """Base error for cross-station shard reduction."""


class ShardDigestConflictError(ShardReductionError):
    """Raised when merging shards generated under different calibration digests."""


@dataclass(frozen=True)
class StationShardStats:
    """Per-station exact decomposition of shard sums for neighbor-referenced adjudication."""

    active_count: int
    sum_weight: Decimal
    sum_clearance_z: Decimal
    sum_amp_z: Decimal
    sum_harmonic_z: Decimal
    sum_label: Decimal
    sum_rpm: Decimal
    grad_bias: Decimal
    grad_clearance: Decimal
    grad_amp: Decimal
    grad_harmonic: Decimal
    max_harmonic_z: Decimal
    max_amp_z: Decimal

    @classmethod
    def zeros(cls) -> "StationShardStats":
        return cls(
            active_count=0,
            sum_weight=Decimal("0"),
            sum_clearance_z=Decimal("0"),
            sum_amp_z=Decimal("0"),
            sum_harmonic_z=Decimal("0"),
            sum_label=Decimal("0"),
            sum_rpm=Decimal("0"),
            grad_bias=Decimal("0"),
            grad_clearance=Decimal("0"),
            grad_amp=Decimal("0"),
            grad_harmonic=Decimal("0"),
            max_harmonic_z=Decimal("-Infinity"),
            max_amp_z=Decimal("-Infinity"),
        )

    @classmethod
    def from_accumulator(cls, acc: list) -> "StationShardStats":
        return cls(
            active_count=acc[0],
            sum_weight=acc[1],
            sum_clearance_z=acc[2],
            sum_amp_z=acc[3],
            sum_harmonic_z=acc[4],
            sum_label=acc[5],
            sum_rpm=acc[6],
            grad_bias=acc[7],
            grad_clearance=acc[8],
            grad_amp=acc[9],
            grad_harmonic=acc[10],
            max_harmonic_z=acc[11],
            max_amp_z=acc[12],
        )

    def merged_with(self, other: "StationShardStats") -> "StationShardStats":
        return StationShardStats(
            active_count=self.active_count + other.active_count,
            sum_weight=self.sum_weight + other.sum_weight,
            sum_clearance_z=self.sum_clearance_z + other.sum_clearance_z,
            sum_amp_z=self.sum_amp_z + other.sum_amp_z,
            sum_harmonic_z=self.sum_harmonic_z + other.sum_harmonic_z,
            sum_label=self.sum_label + other.sum_label,
            sum_rpm=self.sum_rpm + other.sum_rpm,
            grad_bias=self.grad_bias + other.grad_bias,
            grad_clearance=self.grad_clearance + other.grad_clearance,
            grad_amp=self.grad_amp + other.grad_amp,
            grad_harmonic=self.grad_harmonic + other.grad_harmonic,
            max_harmonic_z=max(self.max_harmonic_z, other.max_harmonic_z),
            max_amp_z=max(self.max_amp_z, other.max_amp_z),
        )

    def harmonic_mean(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.sum_harmonic_z / Decimal(self.active_count))

    def amp_mean(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.sum_amp_z / Decimal(self.active_count))

    def clearance_mean(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.sum_clearance_z / Decimal(self.active_count))

    def harmonic_peak(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.max_harmonic_z)

    def amp_peak(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.max_amp_z)


@dataclass(frozen=True)
class ShardAccumulator:
    shard_id: str
    calibration_rev: str
    config_digest: str
    active_count: int
    masked_count: int
    sum_bias: Decimal
    sum_clearance_z: Decimal
    sum_amp_z: Decimal
    sum_harmonic_z: Decimal
    sum_label: Decimal
    sum_rpm: Decimal
    grad_bias: Decimal
    grad_clearance: Decimal
    grad_amp: Decimal
    grad_harmonic: Decimal
    station_counts: dict[str, int] = field(default_factory=dict)
    station_stats: dict[str, StationShardStats] = field(default_factory=dict)
    canonical_digest: str = ""

    def feature_means(self) -> tuple[float, float, float, float]:
        if self.active_count <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        n = Decimal(self.active_count)
        return (
            float(self.sum_bias / n),
            float(self.sum_clearance_z / n),
            float(self.sum_amp_z / n),
            float(self.sum_harmonic_z / n),
        )

    def gradient_sum_tuple(self) -> tuple[float, float, float, float]:
        return (
            float(self.grad_bias),
            float(self.grad_clearance),
            float(self.grad_amp),
            float(self.grad_harmonic),
        )

    def mean_gradient_tuple(self) -> tuple[float, float, float, float]:
        if self.active_count <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        n = Decimal(self.active_count)
        return (
            float(self.grad_bias / n),
            float(self.grad_clearance / n),
            float(self.grad_amp / n),
            float(self.grad_harmonic / n),
        )

    def mean_rpm(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(self.sum_rpm / Decimal(self.active_count))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "calibration_rev": self.calibration_rev,
            "config_digest": self.config_digest,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "feature_means": list(self.feature_means()),
            "mean_gradient": list(self.mean_gradient_tuple()),
            "mean_rpm": self.mean_rpm(),
            "station_counts": dict(sorted(self.station_counts.items())),
            "station_harmonic_means": {
                st_id: self.station_stats[st_id].harmonic_mean()
                for st_id in sorted(self.station_stats)
            },
            "station_harmonic_peaks": {
                st_id: self.station_stats[st_id].harmonic_peak()
                for st_id in sorted(self.station_stats)
            },
            "canonical_digest": self.canonical_digest,
        }


def build_payload_digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
