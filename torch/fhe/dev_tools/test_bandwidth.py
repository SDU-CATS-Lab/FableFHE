import torch
import math

MAX_HOST_CHUNK_BYTES = 256 * 1024**2          # 256 MiB

# 基于可用显存、PCIe 单次 DMA 上限、以及自定义上限综合取较小者
def get_recommended_chunk(total_bytes: int) -> int:
    free_mem, _ = torch.cuda.mem_get_info()
    max_elems = 2**31 - 1                      # CUDA 单次拷贝元素数上限
    max_chunk_bytes = max_elems * 4            # float32 → 4 B
    return int(min(total_bytes,
                   free_mem * 0.8,             # 留 20 % 缓冲
                   max_chunk_bytes,
                   MAX_HOST_CHUNK_BYTES))

# 仅做正确性校验（H2D→D2H，逐块往返一次）
def verify_transfer(total_bytes: int, chunk_bytes: int | None = None):
    if chunk_bytes is None:
        chunk_bytes = get_recommended_chunk(total_bytes)

    device = torch.device("cuda")
    num_full   = total_bytes // chunk_bytes
    last_bytes = total_bytes - num_full * chunk_bytes
    iters      = num_full + (1 if last_bytes else 0)

    host_chunk = torch.empty(chunk_bytes // 4,
                             dtype=torch.float32,
                             pin_memory=True)
    dev_chunk  = torch.empty_like(host_chunk, device=device)

    for idx in range(iters):
        this_bytes = last_bytes if (idx == iters - 1 and last_bytes) else chunk_bytes
        elems = this_bytes // 4
        host_chunk[:elems].fill_(float(idx))

        dev_chunk[:elems].copy_(host_chunk[:elems], non_blocking=True)
        host_back = dev_chunk[:elems].to("cpu", non_blocking=True)

        torch.cuda.synchronize()               # 等待往返完成
        if not torch.equal(host_chunk[:elems], host_back):
            raise RuntimeError(f"Mismatch at chunk {idx}")

    print(f"[✔] Correct for {total_bytes/1024**2:.1f} MB "
          f"with {chunk_bytes/1024**2:.1f} MB chunks")

# 计时函数；使用 CUDA Events 只测 DMA 内核时间
def _time_copy(dst, src, num_full, last_bytes):
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(num_full):                  # 整块
        dst.copy_(src, non_blocking=True)
    if last_bytes:                             # 尾块
        elems = last_bytes // 4
        dst[:elems].copy_(src[:elems], non_blocking=True)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1e3       # 返回秒

def measure_bandwidth(total_bytes: int, chunk_bytes: int | None = None):
    if chunk_bytes is None:
        chunk_bytes = get_recommended_chunk(total_bytes)

    device = torch.device("cuda")
    num_full   = total_bytes // chunk_bytes
    last_bytes = total_bytes - num_full * chunk_bytes
    iters      = num_full + (1 if last_bytes else 0)

    # 仅分配一次缓冲区，避免多余 malloc/free
    host_chunk = torch.empty(chunk_bytes // 4,
                             dtype=torch.float32,
                             pin_memory=True).random_()
    dev_chunk  = torch.empty_like(host_chunk, device=device)

    # 简单 warm-up，避免第一次 copy 启动开销污染计时
    dev_chunk.copy_(host_chunk, non_blocking=True)
    torch.cuda.synchronize()

    t_h2d = _time_copy(dev_chunk, host_chunk, num_full, last_bytes)
    t_d2h = _time_copy(host_chunk, dev_chunk, num_full, last_bytes)

    bw_h2d = total_bytes / t_h2d / 1024**3     # GB/s
    bw_d2h = total_bytes / t_d2h / 1024**3
    avg_h2d = t_h2d / iters                    # 单次延迟
    avg_d2h = t_d2h / iters
    total_time_h2d = t_h2d  # 秒
    total_time_d2h = t_d2h
    return bw_h2d, bw_d2h, avg_h2d, avg_d2h, total_time_h2d, total_time_d2h


if __name__ == "__main__":
    sizes = [
        500  * 1024**2,    # 500 MB
        3    * 1024**3,    #   3 GB
        10   * 1024**3,    #  10 GB
        20   * 1024**3,    #  10 GB
        30   * 1024**3,    #  10 GB
    ]
    for sz in sizes:
        verify_transfer(sz)
        h2d, d2h, lat_h2d, lat_d2h, tot_h2d, tot_d2h = measure_bandwidth(sz)
        print(f"Size: {sz/1024**2:6.1f} MB → "
              f"H2D: {h2d:6.2f} GB/s, 单次延迟 {lat_h2d*1e3:6.3f} ms;  "
              f"D2H: {d2h:6.2f} GB/s, 单次延迟 {lat_d2h*1e3:6.3f} ms; "
              f"总耗时 {tot_h2d:6.3f} s, {tot_d2h:6.3f} s")
