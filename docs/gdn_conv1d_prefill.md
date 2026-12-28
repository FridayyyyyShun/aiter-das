# GDN Prefill 四点因果卷积和 QKV 拆分

`aiter.gdn_conv1d_prefill` 是 gfx936 上独立的 HIP 入口。它融合逐通道四点因果卷积、SiLU、BF16 写回和 Q/K/V 拆分，原地更新每个请求的三行历史。调用方显式选择该接口，既有 Triton 和 MTP Decode 调用保持不变。

```python
q, k, v = aiter.gdn_conv1d_prefill(
    x, weight, state, offsets, slots, history, bias=bias, max_seqlen=max_len
)
```

| 参数 | 同一张卡上的布局 |
|---|---|
| x | BF16 [T,8192]，1 ≤ T ≤ 10240。最内维连续，起始地址对齐 8 字节，行距是 4 个元素的倍数 |
| weight / bias | 连续 BF16 [8192,4] 和可选 [8192] |
| state | BF16 [S,8192,H]，H ≥ 3，支持 DS 和转置 SD 布局，只写前三个历史位置 |
| offsets / slots / history | 连续 int32 [B+1] 请求前缀和、正步长 int32 [B] 槽号、bool [B] 历史标志 |
| q / k / v | 连续 BF16 [T,16,128]、[T,16,128]、[T,32,128]，共享输出底层分配 |

前缀和从 0 到 T，每个有效请求独占一个 1 到 S−1 的槽。槽 0 仅用于填充，跳过其输出和状态，调用方不得使用对应输出。历史标志为假时窗口补零。1、2 个 token 的短请求保留仍有效的历史，新 token 右对齐。仅首个分块读写缓存，后续分块直接从输入读取前三行。各 tap 的乘积先舍入到 BF16，再按顺序用 FP32 累加。

## 调度与验证

传入已有的主机端最长请求长度 max_seqlen，缺省取 T。不要为了调度同步回读设备前缀和。Graph 回放时末尾工作组根据真实设备长度补齐剩余输入。长度提示只影响性能。显式传入 `ctas_per_cu=6`、`20` 或 `32` 可复测固定 8-token 调度。

当后续算子需要混合 QKV，使用以下接口直接写连续的 [T,8192]，无需拼接。

```python
mixed = aiter.gdn_conv1d_prefill_mixed(
    x, weight, state, offsets, slots, history, bias=bias, max_seqlen=max_len
)
```

混合输出根据最长请求、批量和长度偏斜选择 2、4、6 或 8 行 tile。预填充调度针对 gfx936 上的 512–10240 个 token 和 1–8 个请求。分离输出采用独立调度。两种接口均在当前 HIP stream 上更新缓存，调用方必须避免并发复用活动槽。

```bash
python3 -m pytest -q op_tests/test_gdn_conv1d_prefill.py
python3 -m op_tests.op_benchmarks.bench_gdn_prefill_schedule
```
