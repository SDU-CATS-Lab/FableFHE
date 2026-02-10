import pickle
import sys
import os
import numpy as np
import torch
from collections.abc import Mapping, Sequence
from types import ModuleType, FunctionType

from torch.fhe import PreEncodeValues, Plaintext

# ----------- 配置路径 -----------
# pkl_path = "/data/yhh/data/q/GPU-FHE-CONTEXT_11_14_4-4_16_6_52_60_SPARSE_TERNARY_FIXEDMANUAL_None.pkl"
# pkl_path = "/data/yhh/data/GPU-FHE-CONTEXT_17_14_4-4_16_3_55_60_SPARSE_TERNARY_FLEXIBLEAUTO_None.pkl"
pkl_path = input("read in pkl path: ")

# ----------- 加载 -----------
with open(pkl_path, "rb") as f:
    obj = pickle.load(f)

print(f"\n📦 Total file size: {os.path.getsize(pkl_path) / (1024 ** 3):.3f} GB\n")

# ----------- 内存估算函数 -----------
def get_deep_size(obj, seen=None):
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    if isinstance(obj, (int, float, str, bytes, bytearray, np.number)):
        return sys.getsizeof(obj)
    elif isinstance(obj, np.ndarray):
        return obj.nbytes
    elif isinstance(obj, torch.Tensor):
        return obj.element_size() * obj.nelement()
    elif isinstance(obj, PreEncodeValues):
        return get_deep_size(obj.encoded_values, seen)
    elif isinstance(obj, Plaintext):
        return get_deep_size(obj.cv, seen)
    # elif isinstance(obj, PreEncodeValues):
    #     return get_deep_size(obj.x, seen)
    elif isinstance(obj, (FunctionType, ModuleType)):
        return 0

    size = sys.getsizeof(obj)

    if isinstance(obj, Mapping):
        size += sum(get_deep_size(k, seen) + get_deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        size += sum(get_deep_size(i, seen) for i in obj)
    # elif isinstance(obj, PreEncodeValues):
    #     size += get_deep_size(obj.encoded_values, seen) + get_deep_size(obj.values, seen)
    return size

# ----------- 结构探索函数 -----------
def explore_container(container, path="root"):
    print(f"\n📍 Exploring: {path}  [{type(container).__name__}]")

    # 如果是 NumPy ndarray 或 torch.Tensor，单独处理
    if isinstance(container, np.ndarray):
        print(f"📊 numpy.ndarray | shape={container.shape}, dtype={container.dtype}, size={container.size}")
        print(f"🧠 Memory usage: {container.nbytes / (1024 ** 3):.4f} GB")
        return
    elif isinstance(container, torch.Tensor):
        print(f"📊 torch.Tensor | shape={tuple(container.shape)}, dtype={container.dtype}, size={container.numel()}")
        print(f"🧠 Memory usage: {(container.element_size() * container.nelement()) / (1024 ** 3):.4f} GB")
        return

    # 如果是 dict/list/tuple，则展开展示
    if isinstance(container, dict):
        items = container.items()
    elif isinstance(container, (list, tuple)):
        items = enumerate(container)
    else:
        print(f"❌ {path} is not a container (type: {type(container).__name__})")
        return

    print(f"{'Index/Key':40s} | {'Type':20s} | {'Size (GB)':>10s} | {'Size (MB)':>10s} | {'Size (KB)':>10s}")
    print("-" * 96)
    total_size_mb = 0
    for k, v in items:
        size = get_deep_size(v)
        size_gb = size / (1024 ** 3)
        size_mb = size / (1024 ** 2)
        size_kb = size / (1024 ** 1)
        total_size_mb += size_mb
        typename = type(v).__name__
        print(f"{str(k):40s} | {typename:20s} | {size_gb:10.4f} | {size_mb:10.4f} | {size_kb:10.4f}")

    print(f"✅ Total entries: {len(container)}")
    print(f"🧠 Total size: {total_size_mb:.4f} MB")
    print(f"🧠 Total size: {total_size_mb/1024:.4f} GB")
    print(f"\n📦 Total file size: {os.path.getsize(pkl_path) / (1024 ** 3):.4f} GB\n")

# ----------- 初次调用 -----------
explore_container(obj)

# ----------- 递归交互式探索 -----------
def interactive_explore(obj):
    while True:
        inp = input("\n🔍 Enter index/key to explore further (or 'exit'): ").strip()
        if inp.lower() in {"exit", "quit"}:
            break

        try:
            if isinstance(obj, dict):
                key = inp
                if key.isdigit() and key not in obj:  # 如果是数字但不在key里，尝试转成 int
                    key = int(key)
                sub = obj[key]
            elif isinstance(obj, (list, tuple)):
                key = int(inp)
                sub = obj[key]
            else:
                print("❌ Current object is not indexable.")
                break

            explore_container(sub)
            obj = sub  # 进入下一层
        except Exception as e:
            print(f"⚠️ Error: {e}")

# 开启交互
interactive_explore(obj)
