from __future__ import annotations

import random
import unittest

from turbofan_tip_vib.coordinator import TestcellCoordinator
from turbofan_tip_vib.hangar_wal_store import CalibrationVersion
from turbofan_tip_vib.testcell_vib_feed import StationFrame
from turbofan_tip_vib.tip_order_replay import TipOrderReplayService


def _normal_frames(count: int, start_seq: int = 100, base_ts_ms: int = 1000) -> list[StationFrame]:
    stations = ("ST-01", "ST-02", "ST-03", "ST-04")
    frames: list[StationFrame] = []
    for i in range(count):
        frames.append(
            StationFrame(
                sample_id=f"N-{i:03d}",
                frame_seq=start_seq + (i // 4),
                station_id=stations[i % 4],
                blade_index=i % 12,
                rpm=8400.0 + (i % 6) * 120.0,
                capture_ts_ms=base_ts_ms + i * 5,
                tip_clearance_um=1448.0 + (i % 5) * 1.5,
                vib_amp_um=41.0 + (i % 4) * 1.2,
                harmonic_db=67.0 + (i % 3) * 1.4,
                flutter_label=0.3,
            )
        )
    return frames


def _burst_frame(station_id: str = "ST-09", frame_seq: int = 100, harmonic_db: float = 240.0) -> StationFrame:
    return StationFrame(
        sample_id=f"BURST-{station_id}",
        frame_seq=frame_seq,
        station_id=station_id,
        blade_index=3,
        rpm=9600.0,
        capture_ts_ms=1100,
        tip_clearance_um=1451.0,
        vib_amp_um=43.0,
        harmonic_db=harmonic_db,
        flutter_label=0.95,
    )


class TestNeighborAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.coords: list[TestcellCoordinator] = []

    def tearDown(self) -> None:
        for coord in self.coords:
            coord.close()

    def _coord(self) -> TestcellCoordinator:
        coord = TestcellCoordinator(":memory:")
        self.coords.append(coord)
        return coord

    def test_lone_runaway_station_intercepted_and_ledger_matches_clean_control(self) -> None:
        normal = _normal_frames(12)
        burst = _burst_frame()

        coord_burst = self._coord()
        rep = coord_burst.ingest_and_update(
            normal + [burst], idempotency_key="k-burst", window_cutoff_ms=5000, batch_size=4
        )
        self.assertTrue(rep.admitted)
        self.assertEqual(rep.quarantined_stations, ("ST-09",))
        self.assertEqual(rep.damped_stations, ())

        coord_clean = self._coord()
        rep_clean = coord_clean.ingest_and_update(
            normal, idempotency_key="k-clean", window_cutoff_ms=5000, batch_size=4
        )
        self.assertTrue(rep_clean.admitted)

        # Intercepting the runaway station must leave the main ledger exactly as if
        # the station's frames had never been ingested.
        self.assertEqual(rep.updated_weights, rep_clean.updated_weights)
        snap_burst = coord_burst.snapshot()
        snap_clean = coord_clean.snapshot()
        self.assertEqual(snap_burst.weights, snap_clean.weights)
        self.assertEqual(snap_burst.total_samples, snap_clean.total_samples)

        # Evidence is recorded, not hard-deleted: the intercept is auditable.
        self.assertEqual(snap_burst.quarantined_count, 1)
        evidence = coord_burst.store.list_quarantines()
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].reason, "station_intercept:ST-09")
        self.assertEqual(evidence[0].detail["station_id"], "ST-09")
        self.assertGreater(evidence[0].detail["deviation"], 7.0)
        self.assertIn("neighbor_ref", evidence[0].detail)

    def test_corroborated_surge_is_damped_not_intercepted(self) -> None:
        stations = ("ST-01", "ST-02", "ST-03", "ST-04")
        surge_frames = [
            StationFrame(
                sample_id=f"S-{st}",
                frame_seq=200,
                station_id=st,
                blade_index=i,
                rpm=9800.0,
                capture_ts_ms=2000,
                tip_clearance_um=1450.0,
                vib_amp_um=42.0,
                harmonic_db=130.0 + i,
                flutter_label=0.9,
            )
            for i, st in enumerate(stations)
        ]

        coord = self._coord()
        rep = coord.ingest_and_update(
            surge_frames, idempotency_key="k-surge", window_cutoff_ms=5000, batch_size=2
        )
        self.assertTrue(rep.admitted)
        self.assertEqual(rep.quarantined_stations, ())
        self.assertEqual(sorted(rep.damped_stations), sorted(stations))
        # Machine-wide surge is an early-resonance precursor: damped, kept, and
        # tracked — not quarantined into evidence.
        self.assertEqual(coord.snapshot().quarantined_count, 0)
        cal = coord.store.get_active_calibration()
        damped_hist = coord.gate.damped_station_counts(cal.config_digest)
        self.assertEqual(set(damped_hist.keys()), set(stations))

        # Damping must actually soften the step relative to an undamped control.
        control_cal = CalibrationVersion(version_id="cal-loose", burst_z_threshold=1e9)
        coord_control = TestcellCoordinator(":memory:", default_calibration=control_cal)
        self.coords.append(coord_control)
        rep_control = coord_control.ingest_and_update(
            surge_frames, idempotency_key="k-control", window_cutoff_ms=5000, batch_size=2
        )
        self.assertEqual(rep_control.damped_stations, ())
        self.assertNotEqual(rep.updated_weights, rep_control.updated_weights)

    def test_split_and_permutation_equivalence_with_burst_and_blind_frames(self) -> None:
        frames = _normal_frames(16)
        frames.append(_burst_frame())
        frames.append(
            StationFrame(
                sample_id="BLIND-1",
                frame_seq=101,
                station_id="ST-02",
                blade_index=7,
                rpm=8400.0,
                capture_ts_ms=1200,
                tip_clearance_um=0.0,
                vib_amp_um=0.0,
                harmonic_db=0.0,
                flutter_label=0.0,
                probe_online=False,
            )
        )
        frames.append(
            StationFrame(
                sample_id="PAD-1",
                frame_seq=101,
                station_id="ST-03",
                blade_index=8,
                rpm=8400.0,
                capture_ts_ms=1200,
                tip_clearance_um=999999.0,
                vib_amp_um=5000.0,
                harmonic_db=190.0,
                flutter_label=1.0,
                is_padding=True,
            )
        )

        results = []
        for key, batch_size, order in (
            ("k-bs1", 1, list(frames)),
            ("k-bs4", 4, list(frames)),
            ("k-shuf", 3, random.Random(7).sample(frames, len(frames))),
        ):
            coord = self._coord()
            rep = coord.ingest_and_update(
                order, idempotency_key=key, window_cutoff_ms=5000, batch_size=batch_size
            )
            results.append((rep, coord.snapshot()))

        base_rep, base_snap = results[0]
        for rep, snap in results[1:]:
            self.assertEqual(rep.updated_weights, base_rep.updated_weights)
            self.assertEqual(rep.quarantined_stations, base_rep.quarantined_stations)
            self.assertEqual(rep.damped_stations, base_rep.damped_stations)
            self.assertEqual(snap.weights, base_snap.weights)
            self.assertEqual(snap.total_samples, base_snap.total_samples)
        self.assertEqual(base_rep.quarantined_stations, ("ST-09",))

    def test_blind_zone_burst_frames_never_reach_adjudication(self) -> None:
        normal = _normal_frames(8)
        blind_burst = StationFrame(
            sample_id="BLIND-BURST",
            frame_seq=100,
            station_id="ST-09",
            blade_index=2,
            rpm=9500.0,
            capture_ts_ms=1100,
            tip_clearance_um=1450.0,
            vib_amp_um=42.0,
            harmonic_db=240.0,
            flutter_label=0.95,
            probe_online=False,
        )
        coord = self._coord()
        rep = coord.ingest_and_update(
            normal + [blind_burst], idempotency_key="k-blind", window_cutoff_ms=5000, batch_size=3
        )
        self.assertTrue(rep.admitted)
        self.assertEqual(rep.quarantined_stations, ())
        self.assertEqual(rep.damped_stations, ())
        self.assertEqual(coord.snapshot().quarantined_count, 0)

        coord_clean = self._coord()
        rep_clean = coord_clean.ingest_and_update(
            normal, idempotency_key="k-clean2", window_cutoff_ms=5000, batch_size=3
        )
        self.assertEqual(rep.updated_weights, rep_clean.updated_weights)

    def test_rollback_isolates_adjusted_commits_and_clears_gate_history(self) -> None:
        coord = self._coord()
        burst_frames = _normal_frames(8) + [_burst_frame()]
        rep_a = coord.ingest_and_update(
            burst_frames, idempotency_key="k-a", window_cutoff_ms=5000, batch_size=3
        )
        self.assertEqual(rep_a.quarantined_stations, ("ST-09",))
        weights_after_a = coord.snapshot().weights

        cal_v2 = CalibrationVersion(version_id="cal-v2.0", nominal_clearance_um=1410.0)
        rev_v2 = coord.activate_calibration(cal_v2, expected_lock_rev=rep_a.lock_rev)
        surge_frames = [
            StationFrame(
                sample_id=f"V2-{st}",
                frame_seq=300,
                station_id=st,
                blade_index=0,
                rpm=9700.0,
                capture_ts_ms=3000,
                tip_clearance_um=1410.0,
                vib_amp_um=42.0,
                harmonic_db=130.0,
                flutter_label=0.9,
            )
            for st in ("ST-01", "ST-02")
        ]
        rep_b = coord.ingest_and_update(
            surge_frames, idempotency_key="k-b", window_cutoff_ms=5000, batch_size=1
        )
        self.assertEqual(sorted(rep_b.damped_stations), ["ST-01", "ST-02"])
        self.assertNotEqual(coord.gate.damped_station_counts(cal_v2.config_digest), {})

        outcome = coord.rollback_calibration("cal-v1.0", expected_lock_rev=rep_b.lock_rev)
        self.assertEqual(outcome.active_version, "cal-v1.0")
        self.assertGreater(rev_v2, rep_a.lock_rev)
        # Rollback rebuilds totals from cal-v1.0 commits only: the adjusted
        # (intercept-applied) commit is exactly what the ledger reconciles to.
        self.assertEqual(coord.snapshot().weights, weights_after_a)
        self.assertEqual(coord.gate.damped_station_counts(cal_v2.config_digest), {})

    def test_service_level_adjudication_parity_with_runaway_station(self) -> None:
        replay = TipOrderReplayService()
        cal = CalibrationVersion(version_id="cal-v1.0")
        frames = list(
            replay.generate_synthetic_frames(
                32, seed=4242, base_ts_ms=20_000, include_faults=True, start_frame_seq=300
            )
        )
        frames.append(_burst_frame(station_id="ST-03", frame_seq=301, harmonic_db=238.0))
        report = replay.verify_adjudication_parity(tuple(frames), cal, window_cutoff_ms=50_000)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.details["decisions_match"])
        self.assertEqual(report.details["quarantined_stations"], ["ST-03"])

    def test_bench_defense_line_keeps_memory_bounded(self) -> None:
        replay = TipOrderReplayService()
        cal = CalibrationVersion(version_id="cal-v1.0")
        small = replay.run_linear_bench(items=60, batch_size=15, calibration=cal)
        larger = replay.run_linear_bench(items=180, batch_size=15, calibration=cal)
        self.assertGreaterEqual(small.gate_interventions, 0)
        self.assertGreater(larger.throughput_items_per_sec, 0.0)
        self.assertLess(larger.peak_memory_kb, max(small.peak_memory_kb * 6.0, 512.0))


if __name__ == "__main__":
    unittest.main()
