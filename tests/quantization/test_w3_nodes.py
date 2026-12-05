from types import SimpleNamespace

from src.quantization.nodes import select_conv_nodes


def _node(name: str, group: int = 1, kernel: list[int] | None = None, op: str = "Conv"):
    attrs = [SimpleNamespace(name="group", i=group)]
    if kernel is not None:
        attrs.append(SimpleNamespace(name="kernel_shape", ints=kernel))
    return SimpleNamespace(name=name, op_type=op, attribute=attrs)


def test_mobilenet_safe_and_pw_exclude_sensitive_nodes():
    graph = SimpleNamespace(
        node=[
            _node("/conv_stem/Conv", 1, [3, 3]),
            _node("/blocks/blocks.0/conv_dw/Conv", 16, [3, 3]),
            _node("/blocks/blocks.0/conv_pw/Conv", 1, [1, 1]),
            _node("/blocks/blocks.2/se/conv_reduce/Conv", 1, [1, 1]),
            _node("/blocks/blocks.2/se/conv_expand/Conv", 1, [1, 1]),
            _node("/conv_head/Conv", 1, [1, 1]),
            _node("/classifier/Gemm", 1, None, op="Gemm"),
        ]
    )
    assert select_conv_nodes(graph, "mobilenet_safe") == [
        "/blocks/blocks.0/conv_dw/Conv",
        "/blocks/blocks.0/conv_pw/Conv",
    ]
    assert select_conv_nodes(graph, "mobilenet_pw") == [
        "/blocks/blocks.0/conv_pw/Conv",
    ]
