from __future__ import annotations

import gc
import os
import traceback
from functools import partial
from pathlib import Path

from eemc.evaluation.cli import parse_args, project_root
from eemc.evaluation.logging_utils import (
    append_log_footer,
    append_log_header,
    append_log_line,
    redirect_to_log,
)
from eemc.evaluation.protocols import build_dataset_spec, get_backbone_spec, run_dir_name
from eemc.evaluation.result_writer import make_result_row, upsert_result_rows


def _resolve_under_root(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _precheck_data_files(root: Path, dataset_spec, backbone_spec, result_file: Path):
    missing = []
    for corruption_spec in dataset_spec.corruption_specs:
        data_file = _resolve_under_root(root, corruption_spec.file_path)
        if not data_file.exists():
            missing.append((corruption_spec, data_file))

    if not missing:
        return

    upsert_result_rows(
        result_file,
        [
            make_result_row(dataset_spec, backbone_spec, corruption_spec, None, "missing_file")
            for corruption_spec, _data_file in missing
        ],
    )
    missing_text = "\n".join(str(path.relative_to(root)) for _spec, path in missing)
    raise FileNotFoundError(f"Missing data files:\n{missing_text}")


def _free_stream_objects(test_loader) -> None:
    import torch

    try:
        if test_loader is not None:
            del test_loader
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _evaluate_one_stream(
    args,
    cfg,
    clip_model,
    lm3d_model,
    clip_weights_state,
    dataset_spec,
    backbone_spec,
    corruption_spec,
    result_file: Path,
    log_file: Path,
    stream_index: int,
    stream_count: int,
    dashboard=None,
):
    from eemc.evaluation.model_setup import (
        build_clip_weights_once,
        build_release_loader,
        build_text_distribution_once,
        build_text_distribution_template,
        set_release_seed,
    )
    from eemc.method.engine import run_stream

    args.cor_type = corruption_spec.cor_type
    test_loader = None
    stream_label = f"{dataset_spec.dataset_name}/{corruption_spec.cor_type}"

    try:
        if dashboard is None:
            print(f"---- stream {stream_index}/{stream_count}: {stream_label} ----", flush=True)
        else:
            dashboard.start_stream(corruption_spec.cor_type)
        with redirect_to_log(log_file):
            append_log_line(log_file, f"stream started: {stream_label}")
            set_release_seed(args.seed)
            test_loader, classnames, template = build_release_loader(args)
            if dashboard is not None:
                dashboard.prepare_stream(corruption_spec.cor_type, "Text prototypes", len(test_loader.dataset))
            clip_weights = build_clip_weights_once(args, clip_model, clip_weights_state, classnames, template)

            if dashboard is not None:
                dashboard.prepare_stream(corruption_spec.cor_type, "Text distribution")
            if clip_weights_state.get("text_dist") is None:
                text_template = build_text_distribution_template(args, classnames, template)
            else:
                text_template = template
            text_dist = build_text_distribution_once(args, clip_model, clip_weights_state, classnames, text_template)

        with redirect_to_log(log_file, tee_stdout=dashboard is None):
            result = run_stream(
                args,
                cfg["positive"],
                cfg["negative"],
                test_loader,
                lm3d_model,
                clip_weights,
                text_dist=text_dist,
                progress_callback=partial(dashboard.update_stream, corruption_spec.cor_type) if dashboard is not None else None,
            )

        append_log_line(log_file, f"stream finished: {stream_label}, acc={result.acc:.2f}, total={result.total}")
        upsert_result_rows(
            result_file,
            [make_result_row(dataset_spec, backbone_spec, corruption_spec, result.acc, "done")],
        )
        if dashboard is not None:
            dashboard.finish_stream(corruption_spec.cor_type, result.acc, result.total)
        return result

    except Exception:
        if dashboard is not None:
            dashboard.fail_stream(corruption_spec.cor_type)
        with redirect_to_log(log_file):
            append_log_line(log_file, f"stream failed: {stream_label}")
            traceback.print_exc()
        upsert_result_rows(
            result_file,
            [make_result_row(dataset_spec, backbone_spec, corruption_spec, None, "failed")],
        )
        raise

    finally:
        _free_stream_objects(test_loader)


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from eemc.evaluation.dashboard import EvaluationDashboard

    from eemc.evaluation.model_setup import (
        apply_runtime_defaults,
        backbone_matches,
        get_backbone_name,
        load_release_config,
        load_release_models,
        set_release_seed,
        validate_text_prompt_cache,
    )

    root = project_root()
    backbone_spec = get_backbone_spec(args.backbone)
    dataset_spec = build_dataset_spec(args.dataset, severity=args.severity)
    apply_runtime_defaults(args, dataset_spec, backbone_spec)

    actual_backbone = get_backbone_name(args)
    if not backbone_matches(backbone_spec, actual_backbone):
        raise ValueError(f"Requested {backbone_spec.display_name}, but model arguments describe {actual_backbone}")

    result_root = _resolve_under_root(root, args.result_root)
    run_dir = result_root / run_dir_name(backbone_spec, dataset_spec)
    result_file = run_dir / "result.csv"
    log_file = run_dir / "run.log"
    run_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        device_index = int(args.device)
        physical_gpu = visible[device_index].strip() if device_index < len(visible) and visible[device_index].strip() else str(device_index)
        device_label = f"GPU {physical_gpu}"
    else:
        device_label = "CPU"
    dashboard = EvaluationDashboard(dataset_spec, backbone_spec, device_label, print_freq=args.print_freq)

    old_cwd = os.getcwd()
    os.chdir(root)
    append_log_header(log_file)

    try:
        dashboard.start()
        _precheck_data_files(root, dataset_spec, backbone_spec, result_file)
        with redirect_to_log(log_file):
            prompt_cache = validate_text_prompt_cache(args, dataset_spec.prompt_dataset, root)
            if prompt_cache:
                append_log_line(log_file, f"text prompt cache: {prompt_cache.relative_to(root)}")

        if torch.cuda.is_available():
            torch.cuda.set_device(int(args.device))

        dashboard.set_status("Loading models")
        with redirect_to_log(log_file):
            append_log_line(log_file, f"loading models: {backbone_spec.display_name}")
            set_release_seed(args.seed)
            clip_model, lm3d_model = load_release_models(args)
            cfg = load_release_config(args)
            append_log_line(log_file, "models ready")
        dashboard.set_status("Models ready")

        clip_weights_state = {
            "clip_weights": None,
            "classnames": None,
            "template": None,
            "text_dist": None,
        }
        stream_count = len(dataset_spec.corruption_specs)
        for stream_index, corruption_spec in enumerate(dataset_spec.corruption_specs, start=1):
            _evaluate_one_stream(
                args=args,
                cfg=cfg,
                clip_model=clip_model,
                lm3d_model=lm3d_model,
                clip_weights_state=clip_weights_state,
                dataset_spec=dataset_spec,
                backbone_spec=backbone_spec,
                corruption_spec=corruption_spec,
                result_file=result_file,
                log_file=log_file,
                stream_index=stream_index,
                stream_count=stream_count,
                dashboard=dashboard,
            )

        append_log_footer(log_file, "done")
        dashboard.finish()
        return 0

    except KeyboardInterrupt:
        dashboard.interrupt()
        raise

    except Exception as error:
        append_log_footer(log_file, "failed")
        dashboard.fail(error)
        raise

    finally:
        try:
            dashboard.stop()
        finally:
            os.chdir(old_cwd)
