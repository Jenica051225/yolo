# 工业钢材表面缺陷检测平台设计

## 目标

在单台 Windows 机器上完成一个可复现的工业视觉项目：使用公开 NEU-DET 数据训练轻量 YOLO 模型，固定独立测试集评估指标，并将最佳模型封装为带持久化记录的 REST API 与 Docker Compose 服务。

## 范围

- 数据：从公开 GitHub 镜像下载含 XML 标注的 NEU-DET 图像；转换为 YOLO 格式后按类别分层拆分为 80% 训练、10% 验证、10% 测试。
- 训练：使用 CUDA 可用时的 `yolo11n.pt` 预训练权重；使用固定随机种子、`imgsz=640`、`batch=4`、50 个 epoch 训练。
- 评估：仅在测试集输出 Precision、Recall、mAP50、mAP50-95、混淆矩阵、PR 曲线和预测样例；所有值由本机运行生成。
- 服务：FastAPI 提供健康检查、图片检测、历史任务查询；MySQL 保存检测元数据与每个预测框。
- 部署：Docker Compose 启动 API 与 MySQL。训练不放入 Docker，以便直接使用本机 GPU。

## 非目标

- 不宣称该公开数据集的结果可直接代表任意真实工厂产线。
- 不实施前端页面、用户账户体系、持续训练或云端部署。
- 不伪造训练或评估指标。

## 架构

`scripts/prepare_dataset.py` 负责下载、校验、转换和划分数据；`scripts/train.py` 与 `scripts/evaluate.py` 调用 Ultralytics 输出训练与测试证据。API 在启动时读取 `MODEL_PATH` 指向的最佳权重，`services/inference.py` 将推理结果交给 `services/repository.py` 写入 MySQL。Docker 只运行在线服务和数据库，训练产物通过挂载目录提供给 API。

## 成功标准

1. 数据准备脚本生成格式完整、互不重叠的 train/val/test 三个集合。
2. CUDA 环境可被 PyTorch 与 Ultralytics 识别，或明确退回 CPU 并停止长时间训练。
3. `metrics/test_metrics.json` 和 `metrics/test_predictions/` 来自独立测试集的真实评估。
4. `docker compose up --build` 后健康检查与一次图片检测均可完成，且记录写入 MySQL。

