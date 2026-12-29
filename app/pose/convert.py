"""把旧格式（PyTorch 1.6 以前）的模型安全地转成新格式。

新版 PyTorch 的安全模式（weights_only）不再支持旧格式。直接关掉安全模式，等于允许模型文件运行任意代码，
所以这里改用白名单：文件里只能有张量和字典，出现别的东西就拒绝。
"""
import os
import pickle
import types
from pathlib import Path

import torch

ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # 张量的存储类型由 torch 自己处理，不会走到这里
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"模型文件里有不允许的内容：{module}.{name}")


SAFE_PICKLE = types.SimpleNamespace(
    __name__="safe_pickle", Unpickler=SafeUnpickler, load=lambda f, **kw: SafeUnpickler(f, **kw).load()
)


def load(path):
    with open(path, "rb") as f:
        new_format = torch.serialization._is_zipfile(f)
    if new_format:
        return torch.load(path, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=SAFE_PICKLE)


def convert_folder(src, dst):
    """把 src 里的 .pth 转到 dst；转过的不重复转。"""
    dst.mkdir(exist_ok=True)
    for f in sorted(Path(src).glob("*.pth")):
        out = dst / f.name
        if not out.exists():
            tmp = out.with_suffix(".part")
            torch.save(load(f), tmp)
            os.replace(tmp, out)
