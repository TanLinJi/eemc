import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rich.console import Console

from eemc.evaluation.dashboard import EvaluationDashboard
from eemc.evaluation.logging_utils import redirect_to_log
from eemc.evaluation.protocols import build_dataset_spec, get_backbone_spec
from eemc.evaluation.result_writer import RESULT_COLUMNS


class DashboardTests(unittest.TestCase):
    def make_dashboard(self, dataset="scanobjnn_c", severity=2, terminal=False):
        self.output = io.StringIO()
        self.now = 0.0
        console = Console(file=self.output, width=100, height=24, force_terminal=terminal, color_system=None)
        return EvaluationDashboard(
            build_dataset_spec(dataset, severity), get_backbone_spec("ulip"), "GPU 1",
            console=console, clock=lambda: self.now,
        )

    def rendered(self, dashboard):
        output = io.StringIO()
        Console(file=output, width=100, color_system=None).print(dashboard.render())
        return output.getvalue()

    def test_single_severity_progress_and_accuracy_update(self):
        for severity in (0, 2, 4):
            dashboard = self.make_dashboard(severity=severity)
            key = f"add_global_{severity}"
            dashboard.start_stream(key)
            dashboard.update_stream(key, "cache", 20, 100, None)
            text = self.rendered(dashboard)
            self.assertIn(f"Severity: S{severity}", text)
            self.assertIn("Overall: 0/7 completed", text)
            self.assertNotIn("Accuracy: 0.00%", text)
            dashboard.update_stream(key, "eval", 0, 100, None)
            self.now = 10
            dashboard.update_stream(key, "eval", 50, 100, 28.77)
            text = self.rendered(dashboard)
            self.assertIn("50/100 (50.0%)", text)
            self.assertIn("28.77%", text)
            self.assertIn("ETA (current evaluation): 00:10", text)
            dashboard.update_stream(key, "eval", 80, 100, 30.25)
            self.assertIn("30.25%", self.rendered(dashboard))
            dashboard.finish_stream(key, 31.0, 100)
            self.assertIn("Overall: 1/7 completed", self.rendered(dashboard))

    def test_all35_uses_severity_grid_and_counts_only_finished_streams(self):
        dashboard = self.make_dashboard(severity=None)
        dashboard.start_stream("add_global_4")
        dashboard.finish_stream("add_global_4", 27.52, 2882)
        dashboard.start_stream("add_local_1")
        dashboard.update_stream("add_local_1", "eval", 100, 2882, 22.5)
        dashboard.fail_stream("add_local_1")
        dashboard.fail(ValueError("example failure"))
        text = self.rendered(dashboard)
        self.assertIn("Overall: 1/35 completed", text)
        self.assertIn("Severity: All (S0-S4)", text)
        for level in range(5):
            self.assertIn(f"S{level}", text)
        self.assertIn("27.52%", text)
        self.assertIn("Failed", text)
        self.assertIn("Mean accuracy (completed 1/35): 27.52%", text)

    def test_clean_has_one_task_and_final_terminal_panel_is_retained(self):
        dashboard = self.make_dashboard(dataset="modelnet", severity=None, terminal=True)
        dashboard.start()
        self.assertFalse(dashboard.live.transient)
        dashboard.start_stream("clean")
        dashboard.finish_stream("clean", 75.0, 4)
        dashboard.finish()
        dashboard.stop()
        self.assertIn("Overall: 1/1 completed", self.output.getvalue())
        self.assertIn("Completed", self.output.getvalue())
        self.assertIn("75.00%", self.output.getvalue())
        self.assertIn("Severity: Clean", self.output.getvalue())

    def test_interrupt_keeps_partial_progress_and_does_not_count_it_as_done(self):
        dashboard = self.make_dashboard()
        dashboard.start_stream("add_global_2")
        dashboard.update_stream("add_global_2", "eval", 10, 100, 20.0)
        dashboard.interrupt()
        text = self.rendered(dashboard)
        self.assertIn("Interrupted", text)
        self.assertIn("10/100", text)
        self.assertIn("Overall: 0/7 completed", text)

    def test_console_is_bound_before_log_redirection(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(output):
            dashboard = EvaluationDashboard(build_dataset_spec("modelnet"), get_backbone_spec("ulip"), "CPU")
            log_file = Path(folder) / "run.log"
            with redirect_to_log(log_file):
                print("original log content")
                dashboard.start_stream("clean")
                dashboard.update_stream("clean", "eval", 1, 2, 50.0)
                dashboard.console.print(dashboard.render())
            self.assertEqual(log_file.read_text(), "original log content\n")
        self.assertIn("EEMC Evaluation", output.getvalue())

    def test_evaluator_preserves_log_and_csv_formats(self):
        import torch
        from eemc.evaluation.evaluator import _evaluate_one_stream
        from eemc.method.engine import StreamResult

        spec = build_dataset_spec("scanobjnn_c", 2)
        backbone = get_backbone_spec("ulip")
        dashboard = self.make_dashboard()

        def fake_run_stream(*_args, progress_callback=None, **_kwargs):
            print("---- building positive caches .... ----")
            progress_callback("cache", 0, 2, None)
            progress_callback("cache", 2, 2, None)
            print("---- positive caches ready; evaluating test stream ! -----")
            progress_callback("eval", 0, 2, None)
            progress_callback("eval", 2, 2, 50.0)
            print(">>> final tested samples: 2, cumulative accuracy: 50.00 <<<")
            return StreamResult(50.0, 2)

        with tempfile.TemporaryDirectory() as folder:
            log_file = Path(folder) / "run.log"
            result_file = Path(folder) / "result.csv"
            with patch("eemc.evaluation.model_setup.set_release_seed"), \
                 patch("eemc.evaluation.model_setup.build_release_loader", return_value=(SimpleNamespace(dataset=[0, 1]), ["a", "b"], ["{}"])), \
                 patch("eemc.evaluation.model_setup.build_clip_weights_once", return_value=torch.eye(2)), \
                 patch("eemc.evaluation.model_setup.build_text_distribution_template", return_value=["{}"]), \
                 patch("eemc.evaluation.model_setup.build_text_distribution_once", return_value={}), \
                 patch("eemc.method.engine.run_stream", side_effect=fake_run_stream), \
                 patch("eemc.evaluation.evaluator._free_stream_objects"):
                _evaluate_one_stream(
                    SimpleNamespace(seed=1), {"positive": {}, "negative": {}}, None, None, {},
                    spec, backbone, spec.corruption_specs[0], result_file, log_file, 1, 7, dashboard,
                )
            text = log_file.read_text()
            self.assertIn("stream started: sonn_c/add_global_2", text)
            self.assertIn("stream finished: sonn_c/add_global_2, acc=50.00, total=2", text)
            self.assertIn(">>> final tested samples: 2, cumulative accuracy: 50.00 <<<", text)
            self.assertNotIn("EEMC Evaluation", text)
            self.assertNotIn("\x1b", text)
            with result_file.open() as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[0], RESULT_COLUMNS)
            self.assertEqual(rows[1], ["sonn_c", "add_global", "add_global_2", "ULIP", "50.00", "done"])

    def test_progress_callback_does_not_change_cache_scoring_or_logged_accuracy(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from eemc.method.engine import run_stream

        labels = torch.arange(16) % 4
        points = torch.zeros(16, 8, 3)
        points[:, :, 0] = labels[:, None]
        loader = DataLoader(TensorDataset(points, labels, labels, torch.full_like(points, 0.4)), batch_size=1)
        weights = torch.eye(4) * 0.025
        args = SimpleNamespace(print_freq=500)
        positive = {"enabled": True, "beta": 3.0}
        negative = {"enabled": True, "beta": 1.0, "entropy_threshold": {"lower": 0.2, "upper": 0.5}, "mask_threshold": {"lower": 0.03, "upper": 1.0}}

        def fake_logits(_args, features, _model, clip_weights):
            label = features[:, :, 0].float().mean(dim=1).round().long()
            feature = torch.nn.functional.one_hot(label, num_classes=4).float()
            logits = 100 * feature @ clip_weights
            probabilities = logits.softmax(1)
            entropy = -(probabilities * logits.log_softmax(1)).sum(1)
            return feature, feature.repeat(3, 1), logits, entropy, probabilities, int(label.item())

        baseline_text, observed_text = io.StringIO(), io.StringIO()
        events = []
        with patch("eemc.method.engine._get_logits", side_effect=fake_logits):
            with redirect_stdout(baseline_text):
                baseline = run_stream(args, positive, negative, loader, None, weights)
            with redirect_stdout(observed_text):
                observed = run_stream(args, positive, negative, loader, None, weights, progress_callback=lambda *event: events.append(event))
        self.assertEqual(observed, baseline)
        self.assertEqual(observed_text.getvalue(), baseline_text.getvalue())
        cache_events = [event for event in events if event[0] == "cache"]
        evaluation_events = [event for event in events if event[0] == "eval"]
        self.assertLess(cache_events[-1][1], len(labels))  # Cache construction may finish early.
        self.assertIsNone(cache_events[-1][3])
        self.assertEqual(evaluation_events[0], ("eval", 0, 16, None))
        self.assertEqual(evaluation_events[-1], ("eval", 16, 16, observed.acc))


if __name__ == "__main__":
    unittest.main()
