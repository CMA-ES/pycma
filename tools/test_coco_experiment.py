"""Run with python -m unittest tools.test_coco_experiment from the repository root."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from tools import coco_experiment


class ExperimentOutputTests(unittest.TestCase):
    def setUp(self):
        output = tempfile.TemporaryDirectory()
        self.addCleanup(output.cleanup)
        self.directory = Path(output.name).resolve()
        self.coco = Mock(known_suite_names=["bbob", "bbob-biobj"])
        self.coco.log_level.return_value = "info"
        self.coco.Observer.side_effect = lambda name, options: Mock(result_folder=name)
        self.coco.Suite.side_effect = self.make_suite

    def make_suite(self, name, instance, options):
        counts = [5, 9] if name == "bbob" else [3]
        suite = MagicMock()
        suite.__len__.return_value = len(counts)
        suite.get_problem.side_effect = [
            Mock(id="{}_f{}".format(name, i), dimension=2, evaluations=count)
            for i, count in enumerate(counts, 1)
        ]
        return suite

    def run_experiment(self, *flags, error=None):
        modules = {"cocoex": self.coco, "cma": Mock(__version__="test", __file__="cma.py")}
        args = ["--algorithm", "test", "--output-dir", str(self.directory)]
        output = io.StringIO()
        with patch.dict(sys.modules, modules), redirect_stdout(output):
            with patch.object(coco_experiment, "run_problem", side_effect=error):
                coco_experiment.main(args + list(flags))
        return output.getvalue().splitlines()

    def test_default_reports_actual_evaluations_per_suite(self):
        lines = self.run_experiment()
        self.assertEqual(
            lines,
            [
                "CMA test from cma.py",
                "bbob: 2 problems, 14 evaluations. COCO data: {}".format(self.directory / "bbob"),
                "bbob-biobj: 1 problem, 3 evaluations. COCO data: {}".format(
                    self.directory / "bbob-biobj"
                ),
            ],
        )
        self.coco.log_level.assert_any_call("warning")
        self.coco.log_level.assert_called_with("info")

    def test_verbose_includes_each_problem_and_the_summary(self):
        lines = self.run_experiment("--suite", "bbob", "--verbose")
        self.assertEqual(lines[1:3], ["bbob_f1: 5 evaluations", "bbob_f2: 9 evaluations"])
        self.assertIn("bbob: 2 problems, 14 evaluations", lines[3])

    def test_failed_run_restores_log_level_and_directory(self):
        original = Path.cwd()
        with self.assertRaisesRegex(RuntimeError, "solver failed"):
            self.run_experiment(error=RuntimeError("solver failed"))
        self.assertEqual(Path.cwd(), original)
        self.coco.log_level.assert_called_with("info")
