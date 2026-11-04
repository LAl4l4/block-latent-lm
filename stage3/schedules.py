"""阶段 3 的可见关系：在阶段 2 的调度上加块窗口；三级解码按组错开的词时刻与可见关系。"""


import torch

from stage2.schedules import visibility


def window_visibility(schedule, prompt, blocks, block_size, stagger=None, segment=1,
                      window=2):
    """在 visibility 上加块窗口：第 t 块只读第 t−window..t 块（prompt 算第 −1 块）。

    schedule 为 "zonly" 时生成位置一个词都不读（解码器只靠 z，等于 CALM 的块内并行解码）。
    窗口只限制每层读哪些位置，多层叠加后感受野可以更远，但读到的都是已生成的词，不会泄漏。
    """
    if window < 0:
        raise ValueError("window must be nonnegative")
    base = "causal" if schedule == "zonly" else schedule
    allowed = visibility(base, prompt, blocks, block_size, stagger, segment)
    n = prompt + blocks * block_size
    position = torch.arange(n)
    generated = position >= prompt
    block = torch.where(generated, (position - prompt) // block_size, -1)
    near = block[:, None] - block[None, :] <= window
    if schedule == "zonly":
        near = ~generated[:, None]
    return allowed & torch.where(generated[:, None], near, True)


GROUP_SCHEDULES = ("causal", "forward", "reverse")


def group_clock(schedule, groups, parts, part_size, stagger=None, segment=1):
    """三级解码中生成词的时刻 [groups·parts·L]（不含 prompt）。

    每组 parts 份、每份 L 词。组内各份按阶段 2 的方式错开 s 步起步（forward 块内正序，
    reverse 按段倒序），一组全部写完下一组才起步：组跨度 = (parts−1)·s + L。
    causal 是逐词从左到右（上界）。时刻只用于比较先后，同一时刻的词在同一轮并行写。
    """
    if schedule not in GROUP_SCHEDULES:
        raise ValueError(f"schedule must be one of {GROUP_SCHEDULES}")
    words = groups * parts * part_size
    index = torch.arange(words)
    part = index // part_size
    slot = index % part_size
    if schedule == "causal":
        return index
    if stagger is None or not 0 <= stagger <= part_size:
        raise ValueError("stagger must be in [0, part_size]")
    if schedule == "forward":
        order = slot
    else:
        if segment < 1 or part_size % segment:
            raise ValueError("segment must divide part_size")
        last = part_size // segment - 1
        order = (last - slot // segment) * segment + slot % segment
    span = (parts - 1) * stagger + part_size
    start = (part // parts) * span + (part % parts) * stagger
    return start + order


def group_visibility(schedule, prompt, groups, parts, part_size, stagger=None, segment=1,
                     window=None):
    """返回 [N, N] 布尔矩阵 V（N = prompt + groups·parts·L）：V[i, k] 表示写位置 i 时能读到词 k。

    规则与阶段 2 相同：k 更早写出，且 k 所在的份不在 i 右边。前面各组都已写完，所以
    全部可读；组内只读左边各份已写的部分。prompt 完全已知、内部普通因果。
    window 不为 None 时，生成词只读本份和左边 window 份以内的词（prompt 按每 L 词一份
    计入，编号为负）。这只限制每一层直接读谁，多层叠加后信息仍可经左边份的内容表示
    继续向左传，层数为 D 时最多传到左边 D·window 份。
    """
    if prompt < 1 or prompt % part_size:
        raise ValueError("prompt must be a positive multiple of part_size")
    if window is not None and window < 0:
        raise ValueError("window must be nonnegative")
    n = prompt + groups * parts * part_size
    position = torch.arange(n)
    generated = position >= prompt
    part = torch.div(position - prompt, part_size, rounding_mode="floor")
    clock = torch.full((n,), -1, dtype=torch.long)
    clock[prompt:] = group_clock(schedule, groups, parts, part_size, stagger, segment)
    allowed = (clock[None, :] < clock[:, None]) & (part[None, :] <= part[:, None])
    rows, keys = generated[:, None], generated[None, :]
    allowed = torch.where(rows & ~keys, True, allowed)
    allowed = torch.where(~rows, ~keys & (position[None, :] < position[:, None]), allowed)
    if window is not None:
        near = part[:, None] - part[None, :] <= window
        allowed &= torch.where(rows, near, True)
    return allowed
