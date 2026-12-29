import json
from pathlib import Path
import runpy
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "extract_dhp_profile.py"
EXTRACT = runpy.run_path(str(SCRIPT))


class TestDhpTraceExtraction(unittest.TestCase):
    def test_duration_union_and_single_critical_rank(self):
        rules = EXTRACT["compile_rules"]([
            {"process": "Device", "event": "FA", "component": "attention_compute"},
            {"process": "Device", "event": "MLP", "component": "compute"},
            {"process": "Device", "event": "P2P", "component": "attention_communication"},
        ])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(name, fa, mlp, p2p):
                events = [{"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "Device"}}]
                for label, duration, start in (("FA", fa, 0), ("MLP", mlp, 1000), ("P2P", p2p, 1000)):
                    events.append(dict(ph="X", name=label, pid=1, tid=1, ts=start, dur=duration))
                (root / name).write_text(json.dumps(events), encoding="utf8")
            save("r0.json", 2000, 2000, 4000)
            save("r1.json", 2500, 500, 1000)
            row = dict(cp_size=2, length=1024, traces=["r0.json", "r1.json"],
                       mask_factor=0, bandwidth_bytes_per_ms=1000)
            obs = EXTRACT["observation"](row, root, rules, None)
            self.assertEqual([obs[k] for k in ("compute_ms", "communication_ms", "attention_compute_ms",
                                               "attention_communication_ms")], [3, 4, 2, 4])
            timed = EXTRACT["observation"](dict(row, unprofiled_forward_backward_ms=6.0), root, rules, None)
            self.assertEqual(timed["unprofiled_forward_backward_ms"], 6.0)
            with self.assertRaisesRegex(ValueError, "unclassified device event"):
                EXTRACT["observation"](row, root, rules[:-1], None)
            with self.assertRaisesRegex(ValueError, "distinct"):
                EXTRACT["observation"](dict(row, traces=["r0.json"] * 2), root, rules, None)


if __name__ == "__main__":
    unittest.main()
