"""Protocol tests for matched physical cut allocation and comparison."""

import json
import tempfile
import unittest
from pathlib import Path

from nx_epoch import check_controls
from nx_matched import OPTIONS, schedule, split_records


class EpochTest(unittest.TestCase):
    def test_schedule(self):
        plan = list(schedule(0, 4))
        for i in range(4):
            self.assertEqual({m for j, m in plan if i == j}, set(OPTIONS))
            self.assertEqual({m for j, m in plan[i::4]}, set(OPTIONS))
        self.assertEqual(plan, list(schedule(0, 2)) + list(schedule(2, 4)))

    def test_audit_shard_order(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "file"
            lines = [
                json.dumps(
                    {"case": i, "config": {"inputs": "staged23", "nx": OPTIONS[k]}}
                )
                for i, k in schedule(0, 4)
            ]
            f.write_text("\n".join(lines))
            shards = [((0, 4), f)]
            pack = split_records(23, shards)
            self.assertEqual(set(pack), set(OPTIONS))
            self.assertTrue(all(len(v) == 4 for v in pack.values()))
            for n, rows in (
                (13, lines),
                (23, lines[:-1]),
                (23, lines + [lines[0]]),
                (23, lines[::-1]),
            ):
                f.write_text("\n".join(rows))
                with self.assertRaises(ValueError):
                    split_records(n, shards)
            with self.assertRaises(ValueError):
                split_records(23, [((1, 4), f)])

    def test_controls_charge_every_network_evaluation(self):
        trial = {
            "id": "ff" * 32,
            "band_lifts": [[1, 5, 4, 10, 6, 0.5], [1, 4, 4, 25, 16, 2]],
            "lift_control": [
                [1, 5, 5171401 - 1 + 1009 + 5, 6, 6],
                [1, 4, 5171401 - 1 + 1000003 + 1009 + 4, 21, 16],
            ],
        }
        check_controls(trial)
        for k in range(5):
            bad = json.loads(json.dumps(trial))
            bad["lift_control"][1][k] += 1
            with self.assertRaises(ValueError):
                check_controls(bad)
        with self.assertRaises(ValueError):
            check_controls(dict(trial, lift_control=[]))
