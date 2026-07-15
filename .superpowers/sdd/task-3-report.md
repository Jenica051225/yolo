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

## 审查 P1 修复（2026-07-15）

- 评估脚本不再提供 `--data` 覆盖项；`build_evaluation_kwargs()` 也会拒绝解析后不是 `configs/neu_det.yaml` 的任何路径，因此独立测试评估始终使用已登记的 NEU-DET 配置。
- 训练脚本保留默认数据集的既有行为。传入其他数据 YAML 时，`resolve_dataset_manifest_path()` 读取该 YAML 的 `path` 字段，将其解析为绝对数据目录，并在该目录查找 `dataset_manifest.json`。缺失 YAML、缺失/空 `path` 或缺失 manifest 均会抛出包含对应路径的明确异常。
- 训练摘要的 `dataset_manifest_sha256` 现在由 `dataset_manifest_sha256(args.data)` 在训练开始前取得，保证哈希来自实际选定 YAML 所指向的数据目录，而不是固定的 `data/neu_det`。

## 审查 P1 验证

- 红灯：新增评估配置回归测试和自定义 YAML manifest 路径回归测试后，运行 2 项测试得到预期失败：评估端未抛出 `ValueError`，训练端缺少 `resolve_dataset_manifest_path`。随后为摘要哈希增加专门测试，得到预期 `AttributeError`（缺少 `dataset_manifest_sha256`）。
- 绿灯：`& .venv312\Scripts\python.exe -m pytest tests/test_training_config.py::test_evaluator_rejects_data_config_other_than_neu_det tests/test_training_config.py::test_training_manifest_path_uses_custom_yaml_path_field tests/test_training_config.py::test_training_summary_hash_uses_custom_yaml_path_field -v`：3 passed。
- 完整回归：`& .venv312\Scripts\python.exe -m pytest -v`：17 passed（12.68s）。
- 本次仅修改脚本、测试和本报告；未重新训练、评估或运行基准，因此既有模型、指标和其他产物未被改写。

## 审查 P1 回归修复（2026-07-15）

- 根因：移除评估 CLI 的 `--data` 参数后，`main()` 仍读取 `args.data`，因此有效 checkpoint 的真实命令路径会在创建 YOLO 前触发 `AttributeError`；此前测试只覆盖了 `--help`。
- 新增 `test_evaluator_main_uses_fixed_data_config_without_data_cli_arg`：通过 `sys.argv` 走完整 `parse_args()`/`main()` 路径，使用临时 `best.pt`、YOLO 替身和指标写入替身，断言评估参数及记录配置固定为 `configs/neu_det.yaml` 和 `split="test"`，且不写入真实指标产物。
- 最小修复：`main()` 明确向 `build_evaluation_kwargs()` 传入 `DEFAULT_DATA`，不再访问不存在的 `args.data`。

## 审查 P1 回归验证

- 红灯：上述新测试在修复前按预期失败于 `scripts/evaluate.py:110`，错误为 `AttributeError: 'Namespace' object has no attribute 'data'`。
- 绿灯：同一测试修复后通过。
- 完整回归：`& .venv312\Scripts\python.exe -m pytest -v`：18 passed（12.81s）。
- 未执行真实训练、评估或基准；既有训练、指标和预测产物均未被改写。
