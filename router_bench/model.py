import gc
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


def pick_dtype(min_major: int):
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= min_major else torch.float16


def load(hub_id: str, precision: str, single_gpu: bool, min_major: int):
    dtype = pick_dtype(min_major)
    gc.collect()
    torch.cuda.empty_cache()
    for index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(index)
    kwargs = {"torch_dtype": dtype, "device_map": {"": 0} if single_gpu else "auto"}
    if precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    start = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(hub_id, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(hub_id)
    return model, processor, time.perf_counter() - start, str(dtype)


def messages(system: str, question: str, image) -> list[dict]:
    content = ([{"type": "image", "image": image}] if image is not None else [])
    content.append({"type": "text", "text": question})
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": content}]


def generate(model, processor, chat: list[dict], options: dict) -> tuple[str, float, int]:
    inputs = processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, **options)
    torch.cuda.synchronize()
    new = output[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(new, skip_special_tokens=True)[0]
    return text, (time.perf_counter() - start) * 1000, int(new.shape[1])


def gpu_info() -> dict:
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    peak = sum(torch.cuda.max_memory_allocated(i) for i in range(len(names))) / 2**30
    return {"gpus": names, "peak_gb": round(peak, 2)}
