import torch


def run(*inputs):
    if len(inputs) != 3:
        raise ValueError(f"Expected 3 inputs (a, b, bias), got {len(inputs)}")
    a, b, bias = inputs
    out = torch.matmul(a, b)
    if bias is not None:
        out = out + bias
    return out