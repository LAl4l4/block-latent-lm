"""在拼接后的故事 token 流上取定长窗口。"""


import numpy as np
import torch


class Windows:
    """在拼接后的故事 token 流上取定长窗口；故事之间已有 EOS 分隔。"""

    def __init__(self, path, length):
        self.tokens = np.memmap(path, mode="r", dtype="<u4")
        self.length = length
        if len(self.tokens) <= length:
            raise ValueError("Token stream shorter than one window")

    def batch(self, starts):
        return torch.from_numpy(
            np.stack([self.tokens[s : s + self.length] for s in starts]).astype(np.int64)
        )

    def random_starts(self, rng, count):
        return [rng.randrange(len(self.tokens) - self.length) for _ in range(count)]

    def epoch_windows(self):
        """一个 epoch 不重叠窗口的个数（起始偏移最大时）。"""
        return (len(self.tokens) - 2 * self.length) // self.length

    def epoch_starts(self, rng):
        """无放回地遍历整个 token 流：随机起始偏移，切成不重叠的窗口，打乱顺序，无限循环 epoch。"""
        while True:
            offset = rng.randrange(self.length)
            starts = list(range(offset, len(self.tokens) - self.length, self.length))
            rng.shuffle(starts)
            yield from starts
