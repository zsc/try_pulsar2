# RPi5 运行与对齐（ax_run_model）

这个目录包含一组 **FP32 输入** 和在 PC 上用 `pulsar2 run` 得到的 **golden 输出**，用于在 RPi5（或你的板端系统）上跑 `compiled.axmodel` 并对齐输出“分”（logits/score）。

## 文件结构

- `input/0/input.bin`：模型输入（FP32，shape=`1x3x32x32`）
- `golden/0/output.bin`：golden 输出（FP32，shape=`1x10`）
- `list.txt`：只包含一行 `0`
- `compare_output.py`：对比分数（max abs diff / cosine / top1）

## 在 RPi5 上跑并对分

1) 拷贝模型与本目录到 RPi5（示例）：

```bash
scp -r toy_pulsar2_model/output/compiled.axmodel toy_pulsar2_model/rpi5_verify pi@<rpi5-ip>:~/toy_pulsar2_model/
```

2) 在 RPi5 上运行模型输出到 `board_out/`：

```bash
cd ~/toy_pulsar2_model/rpi5_verify
mkdir -p board_out/0
ax_run_model -m ../output/compiled.axmodel -i input -o board_out -l list.txt
```

3) 对比分数：

```bash
python3 compare_output.py --golden golden/0/output.bin --test board_out/0/output.bin
```

> 如果你只想做“逐 byte 对齐”校验，也可以直接用 golden 目录做 `--verify`：
>
> `ax_run_model -m ../output/compiled.axmodel -i input -o golden -l list.txt --verify`

## 注意

- 当前 `compiled.axmodel` 是用默认 `--target_hardware` 编译的（本次构建记录为 `AX650A`）。如果你的 RPi5 侧连接/使用的是其它芯片（如 `AX620E/M57/...`），需要在 PC 侧重新 `pulsar2 build --target_hardware <...>` 再上板测试。

