"""Live terminal output, independent of the existing experiment records."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
import sys
import time
from typing import Optional

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


_NAMES = {
    "clean": "Clean",
    "add_global": "Add Global",
    "add_local": "Add Local",
    "dropout_global": "Drop Global",
    "dropout_local": "Drop Local",
    "rotate": "Rotate",
    "scale": "Scale",
    "jitter": "Jitter",
}
_DATASETS = {
    "modelnet": "ModelNet",
    "scanobjnn": "ScanObjectNN / hardest",
    "modelnet_c": "ModelNet-C",
    "scanobjnn_c": "ScanObjectNN-C / hardest",
}


def _duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


@dataclass
class StreamProgress:
    corruption: str
    cor_type: str
    severity: Optional[int]
    status: str = "Pending"
    samples: int = 0
    total: Optional[int] = None
    accuracy: Optional[float] = None
    started: Optional[float] = None
    phase_started: Optional[float] = None
    finished: Optional[float] = None
    last_snapshot: int = 0


class EvaluationDashboard:
    def __init__(self, dataset_spec, backbone_spec, device_label, *, print_freq=500, console=None, clock=time.monotonic):
        # Bind to the original terminal before redirect_to_log replaces sys.stdout.
        self.console = console if console is not None else Console(file=sys.stdout, highlight=False, markup=False)
        self.clock = clock
        self.lock = RLock()
        self.started = clock()
        self.finished = None
        self.status = "Checking inputs"
        self.message = ""
        self.backbone = backbone_spec.display_name
        self.dataset = _DATASETS.get(dataset_spec.dataset_key, dataset_spec.dataset_key)
        self.device = device_label
        self.print_freq = max(1, int(print_freq))
        self.rows = {}
        for spec in dataset_spec.corruption_specs:
            severity = None if spec.cor_type == "clean" else int(spec.cor_type.rsplit("_", 1)[1])
            self.rows[spec.cor_type] = StreamProgress(spec.corruption, spec.cor_type, severity)
        self.levels = sorted({row.severity for row in self.rows.values() if row.severity is not None})
        self.active = None
        self.live = None

    def start(self):
        if self.console.is_terminal:
            self.live = Live(
                console=self.console,
                get_renderable=self.render,
                refresh_per_second=4,
                redirect_stdout=False,
                redirect_stderr=False,
                transient=False,
            )
            self.live.start(refresh=True)
        else:
            self.console.print(self.render())

    def stop(self):
        if self.live is not None:
            self.live.stop()
            self.live = None
        else:
            self.console.print(self.render())

    def set_status(self, status):
        with self.lock:
            self.status = status
        if not self.console.is_terminal:
            self.console.print(f"Status: {status}")

    def start_stream(self, cor_type):
        with self.lock:
            row = self.rows[cor_type]
            self.active = cor_type
            self.status = "Running"
            row.started = row.phase_started = self.clock()
            row.status = "Preparing"
        self._snapshot(row)

    def prepare_stream(self, cor_type, status, total=None):
        with self.lock:
            row = self.rows[cor_type]
            row.status = status
            if total is not None:
                row.total = total
        self._snapshot(row)

    def update_stream(self, cor_type, phase, samples, total, accuracy):
        with self.lock:
            row = self.rows[cor_type]
            status = "Building caches" if phase == "cache" else "Evaluating"
            changed = row.status != status
            if changed:
                row.phase_started = self.clock()
                row.last_snapshot = 0
            row.status = status
            row.samples = samples
            row.total = total
            row.accuracy = accuracy
            snapshot = changed or samples == 1 or samples - row.last_snapshot >= self.print_freq or samples == total
            if snapshot:
                row.last_snapshot = samples
        if snapshot:
            self._snapshot(row)

    def finish_stream(self, cor_type, accuracy, total):
        with self.lock:
            row = self.rows[cor_type]
            row.status = "Done"
            row.samples = row.total = total
            row.accuracy = accuracy
            row.finished = self.clock()
            self.active = None
        self._snapshot(row)

    def fail_stream(self, cor_type):
        with self.lock:
            row = self.rows[cor_type]
            row.status = "Failed"
            row.finished = self.clock()
        self._snapshot(row)

    def finish(self):
        with self.lock:
            self.status = "Completed"
            self.finished = self.clock()

    def fail(self, error):
        with self.lock:
            self.status = "Failed"
            detail = str(error).splitlines()
            self.message = f"{type(error).__name__}: {detail[0] if detail else 'Evaluation failed'}"
            self.finished = self.clock()

    def interrupt(self):
        with self.lock:
            self.status = "Interrupted"
            self.finished = self.clock()
            if self.active is not None:
                row = self.rows[self.active]
                row.status = "Interrupted"
                row.finished = self.finished

    def _snapshot(self, row):
        # Pipes and redirected terminals receive readable checkpoints without ANSI.
        if self.console.is_terminal:
            return
        level = "Clean" if row.severity is None else f"S{row.severity}"
        samples = f"{row.samples}/{row.total if row.total is not None else '?'}"
        accuracy = "-" if row.accuracy is None else f"{row.accuracy:.2f}%"
        self.console.print(f"{_NAMES.get(row.corruption, row.corruption)} | {level} | {row.status} | Samples: {samples} | Accuracy: {accuracy}")

    def _elapsed(self, row, now):
        if row.started is None:
            return "-"
        return _duration((row.finished if row.finished is not None else now) - row.started)

    def _table(self, now):
        table = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1))
        if len(self.levels) > 1:
            table.add_column("Corruption", width=12)
            for level in self.levels:
                table.add_column(f"S{level}", justify="right", width=9)
            for corruption in dict.fromkeys(row.corruption for row in self.rows.values()):
                cells = []
                for level in self.levels:
                    row = self.rows.get(f"{corruption}_{level}")
                    if row is None or row.status == "Pending":
                        cell, style = "-", "dim"
                    elif row.status == "Done":
                        cell, style = f"{row.accuracy:.2f}%", "green"
                    elif row.status in {"Failed", "Interrupted"}:
                        cell, style = row.status, "red"
                    elif row.status == "Evaluating" and row.accuracy is not None:
                        cell, style = f"{row.accuracy:.2f}%*", "yellow"
                    elif row.status == "Building caches":
                        cell = f"C {100 * row.samples / row.total:.0f}%" if row.total else "Cache"
                        style = "cyan"
                    else:
                        cell, style = "Prep", "cyan"
                    cells.append(Text(cell, style=style))
                table.add_row(_NAMES.get(corruption, corruption), *cells)
        else:
            widths = {"Corruption": 12, "Level": 5, "Status": 11, "Samples": 11, "Accuracy": 8, "Elapsed": 8}
            for name, width in widths.items():
                table.add_column(name, width=width, justify="right" if name in {"Samples", "Accuracy", "Elapsed"} else "left")
            for row in self.rows.values():
                status = "Preparing" if row.status in {"Text prototypes", "Text distribution"} else row.status
                if status == "Building caches":
                    status = "Caching"
                style = "green" if row.status == "Done" else "red" if row.status in {"Failed", "Interrupted"} else "cyan" if row.status != "Pending" else "dim"
                samples = "-" if row.total is None else f"{row.samples}/{row.total}"
                accuracy = "-" if row.accuracy is None else f"{row.accuracy:.2f}%"
                table.add_row(_NAMES.get(row.corruption, row.corruption), "Clean" if row.severity is None else f"S{row.severity}", Text(status, style=style), samples, accuracy, self._elapsed(row, now))
        return table

    def render(self):
        with self.lock:
            now = self.finished if self.finished is not None else self.clock()
            done = [row for row in self.rows.values() if row.status == "Done"]
            severity = "Clean" if not self.levels else f"S{self.levels[0]}" if len(self.levels) == 1 else "All (S0-S4)"
            header = Text(f"{self.backbone} | {self.dataset} | Severity: {severity} | {self.device}", style="bold")
            summary = Text(f"Overall: {len(done)}/{len(self.rows)} completed | {self.status} | Run time: {_duration(now - self.started)}")
            parts = [header, summary, self._table(now)]
            if len(self.levels) > 1:
                parts.append(Text("Accuracy | * evaluating | C caching | Prep preparing | - pending", style="dim"))
            if self.active is not None:
                row = self.rows[self.active]
                level = "Clean" if row.severity is None else f"S{row.severity}"
                current = f"Current: {_NAMES.get(row.corruption, row.corruption)} / {level} | {row.status}"
                if row.total:
                    current += f" | {row.samples}/{row.total} ({100 * row.samples / row.total:.1f}%)"
                if row.accuracy is not None:
                    current += f" | Accuracy: {row.accuracy:.2f}%"
                parts.append(Text(current))
                if row.status == "Evaluating" and row.samples and row.total and row.phase_started is not None:
                    remaining = (now - row.phase_started) * max(0, row.total - row.samples) / row.samples
                    parts.append(Text(f"Elapsed: {self._elapsed(row, now)} | ETA (current evaluation): {_duration(remaining)}"))
            if done:
                mean = sum(row.accuracy for row in done) / len(done)
                parts.append(Text(f"Mean accuracy (completed {len(done)}/{len(self.rows)}): {mean:.2f}%", style="bold green"))
            if self.message:
                parts.append(Text(self.message, style="red"))
            return Panel(Group(*parts), title="EEMC Evaluation", border_style="blue", padding=(0, 1))
