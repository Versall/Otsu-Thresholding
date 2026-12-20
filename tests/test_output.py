import json, tempfile, unittest, csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.experiments.runner import benchmark,save
from src.visualization.report import analyze

class HostTestArray(np.ndarray):
    def get(self):
        return np.asarray(self)

def array(x):
    return np.asarray(x).view(HostTestArray)

class TestOutput(unittest.TestCase):
    def test_export_fixture(self):
        cfg=json.loads(Path("configs/smoke.json").read_text())
        cfg["budgets"]=[25]
        h=array(np.arange(1,257))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for key in ["summary","raw","figures","segmentation"]:
                (out/key).mkdir()
            save(out/"metadata.json",dict(environment={"fixture":True}))
            from src.otsu.core import exact
            from src.optimizers.tpe import run
            def wrap(fn):
                return lambda *args: tuple(array(v) for v in fn(*args))
            with patch.object(np,"cuda",create=True), patch("src.experiments.runner.exact",wrap(exact)), patch("src.experiments.runner.run",wrap(run)):
                benchmark(np,cfg,out,{"Red":h})
                benchmark(np,cfg,out,{"Red":h})
            with patch("src.visualization.report.channels",return_value={"Red":array(np.arange(256,dtype=np.uint8).reshape(16,16))}):
                analyze(np,cfg,out,{"Red":h})
            self.assertTrue((out/"report.html").is_file())
            self.assertEqual(len((out/"summary/trials.csv").read_text(encoding="utf8").splitlines()),26)

