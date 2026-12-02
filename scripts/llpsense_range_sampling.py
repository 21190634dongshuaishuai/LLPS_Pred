"""LLPSense 条件采样规则，输入与输出使用原物理单位。

数值规则来自 LLPSense 的 preprocess/process_db.py 和 preprocess/misc.py。
蛋白浓度用 µM，盐浓度用 mM，温度用摄氏度，拥挤剂用百分数。
"""

from collections.abc import Iterator
from itertools import product
from math import isfinite, prod
from random import Random

import numpy as np


# 每轴的上界、点数和步长。上界仅用于下限型条件的扩展。
_AXIS_GUIDE = {
    "conc": (1000.0, 10, 0.0),
    "ph": (14.0, 10, 0.1),
    "temp": (60.0, 50, 1.0),
    "nacl": (2000.0, 50, 10.0),
    "kcl": (1000.0, 50, 10.0),
    "mgcl2": (50.0, 10, 1.0),
    "cagent": (50.0, 30, 1.0),
    "glyc": (10.0, 10, 1.0),
}
_RANGE_FACTOR = 10.0


def sample_axis(
    field: str, quantity: tuple[str, float | None, float | None] | None
) -> list[float | None]:
    """展开一个已解析的条件。None 保持缺失，开闭边界由调用方处理。"""
    if field not in _AXIS_GUIDE and field != "zncl2":
        raise ValueError(f"Unsupported LLPSense sampling field: {field!r}")
    if quantity is None:
        return [None]

    kind, lower, upper = quantity
    if any(value is not None and not isfinite(value) for value in (lower, upper)):
        raise ValueError(f"{field}: non-finite quantity {quantity!r}")

    if kind == "scalar":
        value = lower if lower is not None else upper
        if value is None or (upper is not None and upper != value):
            raise ValueError(f"{field}: inconsistent scalar quantity {quantity!r}")
        return [float(value)]

    if field == "zncl2":
        raise ValueError(f"ZnCl2 (zncl2) only supports scalar quantities, got {quantity!r}")

    maximum, points, step = _AXIS_GUIDE[field]
    if kind == "interval" and lower is not None and upper is not None and lower <= upper:
        start, stop = lower, upper
    elif kind == "lower_bound" and lower is not None and upper is None:
        start, stop = lower, min(maximum, lower * _RANGE_FACTOR)
    elif kind == "upper_bound" and lower is None and upper is not None:
        start, stop = max(0.0, upper / _RANGE_FACTOR), upper
    else:
        raise ValueError(f"{field}: invalid quantity {quantity!r}")

    if step:
        values = np.arange(start, stop - step, step)
        if kind == "lower_bound":
            return values[:points].tolist()
        if kind == "upper_bound":
            return values[-points:].tolist()
        if len(values) >= 10:
            return values.tolist()
        points = 10

    end = stop - (stop - start) / points
    return np.linspace(start, end, points).tolist()


def sample_product(
    axes: list[list[float | None]], rng: Random
) -> Iterator[tuple[float | None, ...]]:
    """依照 LLPSense 的组合数上限规则，从笛卡尔积索引无放回抽样。"""
    total = prod(len(axis) for axis in axes)
    if total <= 100:
        yield from product(*axes)
        return

    for index in rng.sample(range(total), max(100, total // 10)):
        values = []
        # itertools.product 的最后一轴变化最快。
        for axis in reversed(axes):
            index, offset = divmod(index, len(axis))
            values.append(axis[offset])
        yield tuple(reversed(values))
