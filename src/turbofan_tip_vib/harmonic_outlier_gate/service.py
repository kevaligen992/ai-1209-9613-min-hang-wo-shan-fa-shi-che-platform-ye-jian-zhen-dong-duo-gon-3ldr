from __future__ import annotations

import math
from typing import Sequence

from turbofan_tip_vib.flutter_shard_sum.contracts import ShardAccumulator
from turbofan_tip_vib.hangar_wal_store.contracts import CalibrationVersion, LedgerSnapshot
from turbofan_tip_vib.harmonic_outlier_gate.contracts import (
    GateAdmissionResult,
    HarmonicWeightReport,
    StaleVersionGateError,
    StationAdjudication,
    StationGateDecision,
)
from turbofan_tip_vib.rotor_grad_accum.contracts import OptimizerStepResult


def _median_sorted(values: list[float]) -> float:
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


class HarmonicOutlierGateService:
    """Computes overflow-safe harmonic risk weights, damps burst outliers, and blocks stale commits."""

    def __init__(self) -> None:
        self._last_active_digest: str | None = None
        self._damped_history: dict[str, int] = {}

    def sync_ledger_version(self, snapshot: LedgerSnapshot) -> bool:
        if self._last_active_digest != snapshot.active_digest:
            self._last_active_digest = snapshot.active_digest
            self._damped_history.clear()
            return True
        return False

    def damped_station_counts(self, config_digest: str) -> dict[str, int]:
        if config_digest != self._last_active_digest:
            return {}
        return dict(self._damped_history)

    def compute_harmonic_risk_weights(
        self,
        station_ids: Sequence[str],
        harmonic_logits: Sequence[float],
        active_masks: Sequence[bool],
    ) -> HarmonicWeightReport:
        """Compute normalized risk weights and log-partition across stations with extreme-logit safety."""
        if not (len(station_ids) == len(harmonic_logits) == len(active_masks)):
            raise ValueError("station_ids, harmonic_logits, and active_masks must have equal length")

        finite_logits = [
            float(val)
            for val, mask in zip(harmonic_logits, active_masks)
            if mask and math.isfinite(val)
        ]
        if not finite_logits:
            zeros = tuple(0.0 for _ in station_ids)
            return HarmonicWeightReport(
                station_ids=tuple(station_ids),
                probabilities=zeros,
                log_partition=0.0,
                max_logit=0.0,
                all_masked=True,
            )

        peak = max(finite_logits)
        shifted_exps: list[float] = []
        exp_sum = 0.0
        for val, mask in zip(harmonic_logits, active_masks):
            if not mask or not math.isfinite(val):
                shifted_exps.append(0.0)
                continue
            diff = float(val) - peak
            term = math.exp(diff) if diff > -745.0 else 0.0
            shifted_exps.append(term)
            exp_sum += term

        if exp_sum <= 0.0 or not math.isfinite(exp_sum):
            zeros = tuple(0.0 for _ in station_ids)
            return HarmonicWeightReport(
                station_ids=tuple(station_ids),
                probabilities=zeros,
                log_partition=peak,
                max_logit=peak,
                all_masked=True,
            )

        probs = tuple(term / exp_sum for term in shifted_exps)
        log_part = peak + math.log(exp_sum)
        return HarmonicWeightReport(
            station_ids=tuple(station_ids),
            probabilities=probs,
            log_partition=log_part,
            max_logit=peak,
            all_masked=False,
        )

    def adjudicate_stations(
        self,
        shard: ShardAccumulator,
        calibration: CalibrationVersion,
    ) -> StationAdjudication:
        """Decide per station — referencing neighboring stations — intercept vs. damp.

        A station whose peak harmonic level deviates extremely upward from the
        median of its peer stations' peaks is intercepted (quarantined): a lone
        runaway, most likely a probe fault or blind-zone corruption, is kept out
        of the main ledger while its evidence is preserved. A station that is
        elevated but corroborated by its neighbors (machine-wide surge, a
        possible early-resonance precursor) is damped rather than dropped.
        Verdicts are a pure function of the merged shard's exact per-station
        sums and peaks, so any micro-batch split or input permutation yields
        identical decisions.
        """
        stats = shard.station_stats
        if not stats:
            return StationAdjudication(
                decisions=(),
                log_partition=0.0,
                quarantined_stations=(),
                damped_stations=(),
            )

        station_ids = tuple(sorted(stats.keys()))
        harmonic_peaks = {st_id: stats[st_id].harmonic_peak() for st_id in station_ids}
        amp_peaks = {st_id: stats[st_id].amp_peak() for st_id in station_ids}
        harmonic_means = {st_id: stats[st_id].harmonic_mean() for st_id in station_ids}
        amp_means = {st_id: stats[st_id].amp_mean() for st_id in station_ids}
        clearance_means = {st_id: stats[st_id].clearance_mean() for st_id in station_ids}

        logits = [
            2.0 * harmonic_peaks[st_id] + 0.5 * amp_peaks[st_id] - 0.1 * clearance_means[st_id]
            for st_id in station_ids
        ]
        weight_report = self.compute_harmonic_risk_weights(
            station_ids, logits, [True] * len(station_ids)
        )

        threshold = float(calibration.burst_z_threshold)
        intercept_margin = 2.0 * threshold
        damping = float(calibration.burst_damping_factor)

        decisions: list[StationGateDecision] = []
        damped_stations: list[str] = []
        quarantined_stations: list[str] = []

        for idx, st_id in enumerate(station_ids):
            h_z = harmonic_peaks[st_id]
            a_z = amp_peaks[st_id]
            peers = sorted(harmonic_peaks[other] for other in station_ids if other != st_id)
            neighbor_ref = _median_sorted(peers) if peers else 0.0
            deviation = h_z - neighbor_ref
            level = max(abs(h_z), abs(a_z))
            prob = weight_report.probabilities[idx]

            if deviation > intercept_margin and level > threshold:
                quarantined_stations.append(st_id)
                decisions.append(
                    StationGateDecision(
                        station_id=st_id,
                        harmonic_z=harmonic_means[st_id],
                        amp_z=amp_means[st_id],
                        risk_weight=0.0,
                        damped=False,
                        quarantined=True,
                        reason="neighbor_deviant_harmonic_intercept",
                        neighbor_ref=neighbor_ref,
                        deviation=deviation,
                    )
                )
            elif level > threshold:
                damped_stations.append(st_id)
                decisions.append(
                    StationGateDecision(
                        station_id=st_id,
                        harmonic_z=harmonic_means[st_id],
                        amp_z=amp_means[st_id],
                        risk_weight=prob * damping,
                        damped=True,
                        quarantined=False,
                        reason="harmonic_burst_damped",
                        neighbor_ref=neighbor_ref,
                        deviation=deviation,
                    )
                )
            else:
                decisions.append(
                    StationGateDecision(
                        station_id=st_id,
                        harmonic_z=harmonic_means[st_id],
                        amp_z=amp_means[st_id],
                        risk_weight=prob,
                        damped=False,
                        quarantined=False,
                        reason="nominal",
                        neighbor_ref=neighbor_ref,
                        deviation=deviation,
                    )
                )

        return StationAdjudication(
            decisions=tuple(decisions),
            log_partition=weight_report.log_partition,
            quarantined_stations=tuple(quarantined_stations),
            damped_stations=tuple(damped_stations),
        )

    def evaluate_admission(
        self,
        shard: ShardAccumulator,
        step_result: OptimizerStepResult,
        calibration: CalibrationVersion,
        ledger_snapshot: LedgerSnapshot,
        frame_seqs: Sequence[int],
        retracted_seqs: set[int] | None = None,
        adjudication: StationAdjudication | None = None,
    ) -> GateAdmissionResult:
        self.sync_ledger_version(ledger_snapshot)
        retracted = retracted_seqs or set()

        if (
            shard.calibration_rev != ledger_snapshot.active_version
            or shard.config_digest != ledger_snapshot.active_digest
            or step_result.config_digest != ledger_snapshot.active_digest
            or calibration.config_digest != ledger_snapshot.active_digest
        ):
            raise StaleVersionGateError(
                f"stale update rejected: shard={shard.calibration_rev}/{shard.config_digest}, "
                f"ledger={ledger_snapshot.active_version}/{ledger_snapshot.active_digest}"
            )

        quarantined_reasons: list[str] = []
        for seq in frame_seqs:
            if seq in retracted:
                quarantined_reasons.append(f"retracted_frame:{seq}")

        for val in step_result.updated_weights:
            if not math.isfinite(val):
                quarantined_reasons.append("non_finite_weight")
                break

        verdict = adjudication or self.adjudicate_stations(shard, calibration)
        for st_id in verdict.damped_stations:
            self._damped_history[st_id] = self._damped_history.get(st_id, 0) + 1

        admitted = len(quarantined_reasons) == 0
        return GateAdmissionResult(
            admitted=admitted,
            calibration_rev=calibration.version_id,
            config_digest=calibration.config_digest,
            damped_stations=verdict.damped_stations,
            quarantined_reasons=tuple(quarantined_reasons),
            harmonic_log_partition=verdict.log_partition,
            station_decisions=verdict.decisions,
            quarantined_stations=verdict.quarantined_stations,
        )
