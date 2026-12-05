from pathlib import Path

from .config import load_config, model_spec, resolve_path
from .images import list_images
from .nodes import select_conv_nodes
from .quantize_helpers import build_reader as _build_reader, convert_fp16, quantize_dynamic_int8

__all__ = ["quantize_int8", "quantize_dynamic_int8", "convert_fp16"]


def quantize_int8(
    model_name: str,
    fp32_path: Path | None = None,
    int8_path: Path | None = None,
    calib_dir: Path | None = None,
    strategy_override: str | None = None,
    quant_format_override: str | None = None,
    calibrate_method_override: str | None = None,
    calib_count_override: int | None = None,
    per_channel: bool = True,
) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    cfg = load_config()
    spec = model_spec(model_name, cfg)
    paths = cfg["paths"]

    src = Path(fp32_path) if fp32_path else resolve_path(paths["fp32_dir"]) / f"{model_name}_fp32.onnx"
    prep = src.with_name(f"{model_name}_prep.onnx")
    out = Path(int8_path) if int8_path else resolve_path(paths["int8_dir"]) / f"{model_name}_int8.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    cdir = Path(calib_dir) if calib_dir else resolve_path(spec.get("calibration_dir", paths["calibration_dir"]))

    quant_pre_process(str(src), str(prep), skip_symbolic_shape=True)
    graph = onnx.load(str(prep)).graph
    strategy = strategy_override or spec["strategy"]
    nodes = select_conv_nodes(graph, strategy, int(spec.get("tail_count", 13)))
    limit = calib_count_override if calib_count_override is not None else int(cfg["calibration"]["count"])
    imgs = list_images(cdir, limit)
    if not imgs:
        raise FileNotFoundError(f"no calibration images in {cdir}")

    fmt_map = {"qdq": QuantFormat.QDQ, "qoperator": QuantFormat.QOperator}
    cal_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    fmt = fmt_map[(quant_format_override or spec.get("quant_format", "qoperator")).lower()]
    cal = cal_map[(calibrate_method_override or spec.get("calibrate_method", "minmax")).lower()]
    reader = _build_reader(imgs, int(spec["input_size"]), spec["input_name"], spec.get("mean"), spec.get("std"))
    nodes_arg = None if (fmt == QuantFormat.QDQ and strategy == "conv_all") else nodes

    quantize_static(
        model_input=str(prep),
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=fmt,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_quantize=nodes_arg,
        per_channel=per_channel,
        calibrate_method=cal,
    )
    prep.unlink(missing_ok=True)
    return out
