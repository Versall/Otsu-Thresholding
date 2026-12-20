import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.experiments.runner import benchmark,save
from src.visualization.report import analyze

class TestOutput(unittest.TestCase):
    def test_export_fixture(self):
        cfg=json.loads(Path("configs/smoke.json").read_text())
        cfg["budgets"]=[25]
        h=np.asarray(np.arange(1,257))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for key in ["summary","raw","figures","segmentation"]:
                (out/key).mkdir()
            save(out/"metadata.json",dict(environment={"fixture":True}))
            benchmark(np,cfg,out,{"Red":h})
            snapshot = {p:p.stat().st_mtime_ns for p in (out/"raw").glob("*.json")}
            benchmark(np,cfg,out,{"Red":h})
            self.assertEqual(len(snapshot),2)
            for path,mtime in snapshot.items():
                self.assertEqual(path.stat().st_mtime_ns,mtime)
                self.assertEqual(json.loads(path.read_text())["row"]["device"],"cpu")
            with patch("src.visualization.report.channels",return_value={"Red":np.asarray(np.arange(256,dtype=np.uint8).reshape(16,16))}):
                analyze(np,cfg,out,{"Red":h})
            self.assertTrue((out/"report.html").is_file())
            self.assertEqual(len((out/"summary/trials.csv").read_text(encoding="utf8").splitlines()),26)

