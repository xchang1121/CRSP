"""Shared model and data paths for the portable experiment entry points."""

import json
import os
import sys
import tempfile
from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parent
# Colab launchers place the source files directly in /content/cspd.
RUN_ROOT = SOURCE_DIR.parent if SOURCE_DIR.name == "src" else SOURCE_DIR
STUDENT_ID = os.getenv("CRSP_MODEL_ID", "Jackwang111/M2RL-SFT")
TEACHER_IF_ID = os.getenv("CRSP_TEACHER_IF_ID", "Jackwang111/M2RL-RL_IF")
TEACHER_MATH_ID = os.getenv("CRSP_TEACHER_MATH_ID", "Jackwang111/M2RL-RL_Math")
IFBENCH_DIR = Path(os.getenv("CRSP_IFBENCH_DIR", "/content/IFBench")).resolve()


def experiment_output_dir(default_name: str) -> Path:
    return Path(os.getenv("CRSP_OUTPUT_DIR", str(RUN_ROOT / default_name)))


def exp1_teacher_data_path() -> Path:
    return Path(os.getenv("CRSP_EXP1_DIR", str(RUN_ROOT / "exp1_results"))) / "teacher_data.json"


def write_experiment_json(path: Path, data: dict, *, indent: int | None = None) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        pending = Path(tmp_dir) / path.name
        with pending.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=indent, ensure_ascii=False)
        pending.replace(path)


def model_reference(model_id: str) -> str:
    path = Path(model_id)
    return str(path.resolve()) if path.is_dir() else model_id


def _teacher_trace_models() -> dict[str, str]:
    return {
        "student": model_reference(STUDENT_ID),
        "if_teacher": model_reference(TEACHER_IF_ID),
        "math_teacher": model_reference(TEACHER_MATH_ID),
    }


def read_teacher_trace_cache(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as stream:
            traces = json.load(stream)
    except FileNotFoundError:
        return None

    if not isinstance(traces, dict) or traces.pop("trace_models", None) != _teacher_trace_models():
        print(f"Skipping {path}: teacher trace model metadata is missing or does not match.", flush=True)
        return None
    return traces


def write_teacher_trace_cache(path: Path, traces: dict) -> None:
    write_experiment_json(path, {**traces, "trace_models": _teacher_trace_models()})


def load_exp1_teacher_data() -> dict:
    path = exp1_teacher_data_path()
    traces = read_teacher_trace_cache(path)
    if traces is None:
        raise ValueError(
            f"No teacher traces for the configured models at {path}. "
            "Run exp1_reproduce_cspd.py with those models and set CRSP_EXP1_DIR to its output directory."
        )
    return traces


def load_ifbench_evaluator():
    if str(IFBENCH_DIR) not in sys.path:
        sys.path.insert(0, str(IFBENCH_DIR))
    import evaluation_lib

    return evaluation_lib


def read_ifbench_prompts():
    path = IFBENCH_DIR / "data" / "IFBench_test.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; set CRSP_IFBENCH_DIR to the IFBench checkout")
    return load_ifbench_evaluator().read_prompt_list(str(path))
