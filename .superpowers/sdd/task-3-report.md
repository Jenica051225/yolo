# Task 3 训练、评估与基准报告

## TDD 红灯证据

1. 首次运行 `& .venv312\Scripts\python.exe -m pytest tests\test_training_config.py -v` 在收集阶段失败：`ImportError: cannot import name 'evaluate' from 'scripts'`。当时 `scripts/train.py` 与 `scripts/evaluate.py` 均不存在。
2. 集成日志显示 Ultralytics 8.4.95 将相对项目目录解析为 `runs/detect/artifacts/train`。为此先将训练输出路径期望改为绝对 `artifacts` 目录；测试随即按预期失败（`project='.'`、`name='artifacts/train'` 与期望不一致），随后改为绝对 `project` 并通过。最终日志确认 `save_dir=C:\Users\96406\Documents\Codex\2026-07-15\new-chat\artifacts\train`。
3. 直接执行评估时，`python scripts/evaluate.py` 初始失败：`ModuleNotFoundError: No module named 'scripts'`。新增 CLI 帮助命令回归测试后，评估和基准脚本均改为支持直接执行。

## 验证命令

```powershell
& .venv312\Scripts\python.exe -m pytest tests\test_training_config.py -v
& .venv312\Scripts\python.exe -m pytest -q
& .venv312\Scripts\python.exe scripts\train.py
& .venv312\Scripts\python.exe scripts\evaluate.py --checkpoint artifacts\train\weights\best.pt
& .venv312\Scripts\python.exe scripts\benchmark.py --checkpoint artifacts\train\weights\best.pt --source data\neu_det\images\test\crazing_101.jpg
& .venv312\Scripts\python.exe -m py_compile scripts\train.py scripts\evaluate.py scripts\benchmark.py
```

最终自动化测试为 `14 passed`，`py_compile` 成功。

## 真实训练与产物

- 设备：`cuda:0`，NVIDIA GeForce RTX 2060 6 GB；PyTorch `2.13.0+cu126`，Ultralytics `8.4.95`。
- 固定配置：`yolo11n.pt`、`configs/neu_det.yaml`、`imgsz=640`、`batch=4`、`epochs=50`、`seed=42`、`workers=2`。
- 训练用时：`2529.9100106000005` 秒。
- 训练内验证指标（明确不是测试集指标）：precision `0.6719080615069132`、recall `0.6769941451082787`、mAP50 `0.7268663262549172`、mAP50-95 `0.4079801222844112`。
- 产物：`artifacts/train/weights/best.pt`、`artifacts/train/results.csv`、`artifacts/train/args.yaml`、`artifacts/train/training_summary.json` 及 Ultralytics 图表。

## 独立测试集评估

评估命令只传入并记录 `split='test'`；`metrics/test_metrics.json` 的真实返回值为：

- precision：`0.669598077925467`
- recall：`0.724325005421902`
- mAP50：`0.732774667333747`
- mAP50-95：`0.42203096058586487`
- elapsed seconds：`31.2744062999991`

预测可视化位于 `metrics/test_predictions/`。

## 20 次推理基准

来源图像：`data/neu_det/images/test/crazing_101.jpg`。完成 1 次预热后执行 20 次 CUDA 推理，结果写入 `metrics/benchmark.json`：

- mean latency：`21.67926999991323 ms`
- P50 latency：`21.103199999743083 ms`
- P95 latency：`24.75866499980839 ms`
- FPS：`46.1270144245633`

基准 JSON 不包含测试集质量指标。

## OOM 与重试

未发生 OOM。完整 50 epoch 训练在最终绝对输出路径配置下成功完成。此前两次训练启动在确认 Ultralytics 相对输出路径行为后被主动停止并重启；它们未用于任何指标或产物报告。一次前台训练命令还受到会话 64 秒命令超时影响，随后改为带持久日志的后台进程。

## 提交

实现提交：`f2d99996abf0eafd90a9aebfb54f77fddf48631e`（`Add reproducible training evaluation scripts`）。本报告将在后续提交中保存。
