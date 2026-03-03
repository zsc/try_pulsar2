# Toy Pulsar2 model (ONNX)

生成一个简单的 `Conv/Relu/Pool/Gemm` ONNX 模型（opset=10, ir_version=6），并准备 `.npy` 校准集（tar 包），用于 `pulsar2 build` 编译验证。

## 1) 生成模型与校准集

```bash
python3 toy_pulsar2_model/generate_toy_cnn.py
```

生成：

- `toy_pulsar2_model/model/toy_cnn.onnx`
- `toy_pulsar2_model/dataset/calib_npy.tar`

## 2) 使用 pulsar2 编译

```bash
./pulsar2.sh build \
  --input toy_pulsar2_model/model/toy_cnn.onnx \
  --output_dir toy_pulsar2_model/output \
  --config toy_pulsar2_model/config/toy_build_config.json
```

输出文件默认名为 `compiled.axmodel`，位于 `toy_pulsar2_model/output/`。

## 3) 在 RPi5 上跑并对分（可选）

我在本机用 `pulsar2 run` 生成了一组可上板验证的输入/输出（golden），目录见：

- `toy_pulsar2_model/rpi5_verify/README.md`

