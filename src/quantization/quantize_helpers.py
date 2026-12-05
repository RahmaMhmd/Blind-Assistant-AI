from pathlib import Path

from .images import load_tensor


def build_reader(
    image_paths: list[Path],
    size: int,
    input_name: str,
    mean: list[float] | None = None,
    std: list[float] | None = None,
):
    from onnxruntime.quantization import CalibrationDataReader

    class Reader(CalibrationDataReader):
        def __init__(self):
            self._idx = 0

        def get_next(self):
            if self._idx >= len(image_paths):
                return None
            tensor = load_tensor(image_paths[self._idx], size, mean=mean, std=std)
            self._idx += 1
            return {input_name: tensor}

    return Reader()


def quantize_dynamic_int8(fp32_path: Path, out_path: Path, per_channel: bool = True) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        per_channel=per_channel,
        weight_type=QuantType.QInt8,
    )
    return out_path


def convert_fp16(fp32_path: Path, out_path: Path) -> Path:
    import onnx
    from onnxruntime.transformers import float16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(fp32_path))
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(out_path))
    return out_path
