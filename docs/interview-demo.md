# 3 分钟面试演示：工业钢材表面缺陷检测平台

## 0:00–0:25 开场

“这是一个从公开 NEU-DET 数据到可调用检测 API 的完整交付：用 YOLO11n 检测 6 类钢材表面缺陷，FastAPI 提供上传和历史查询，MySQL 持久化作业与检测框，Docker Compose 一键启动。”

展示 `README.md` 的架构行，并强调这是实验项目，不宣称工厂生产精度。

## 0:25–0:55 数据证据

打开 `data/neu_det/dataset_manifest.json`。说明数据来源链接、随机种子 42 和按类别分层的 80/10/10 切分：训练 1440、验证 180、独立测试 180。6 个类别每类各为 240/30/30，清单还保存了输入输出文件散列，便于审计和避免切分重叠。

## 0:55–1:30 训练和评估证据

打开 `artifacts/train/training_summary.json`：模型是 `yolo11n.pt`，50 epoch、640 输入、batch 4、`cuda:0`，训练用时 2529.91 秒。接着打开 `metrics/test_metrics.json`，明确读出独立保留 NEU-DET test 的 Precision 0.6696、Recall 0.7243、mAP@50 0.7328、mAP@50-95 0.4220。最后展示 `metrics/test_predictions/val_batch0_pred.jpg` 或 PR 曲线作为原始可视化证据。

## 1:30–2:20 现场 API 调用

```powershell
docker compose up -d
python scripts/smoke_test.py --base-url http://localhost:8000 --image data/neu_det/images/test/crazing_101.jpg
```

说明 Compose 把宿主机已训练的 `artifacts/train/weights/best.pt` 只读挂载到 `/app/artifacts/train/weights/best.pt`，没有用 mock 模型。冒烟脚本会等待 `/health`，上传真实测试图片，检查 `completed`、至少一个检测框和标注图 URL，取回标注图，再查询历史记录。可继续展示：

```powershell
curl.exe "http://localhost:8000/api/v1/detections?page=1&page_size=20"
docker compose ps
```

## 2:20–2:40 限制说明

“这些是公开 NEU-DET 的独立测试结果，而不是工厂生产准确率。现场图像分布、相机和光照变化可能导致显著漂移。当前 API 还是同步单进程，缺少认证、限流和队列；生产化前需要以目标产线数据重新验证，并补齐安全与运维能力。”

## 2:40–3:00 常见技术问答

**为什么可以相信指标不是验证集结果？**

`metrics/test_metrics.json` 明确记录 `split: test`；训练摘要中的验证指标与该文件分开保存，演示只报告前者独立测试文件中的四个数值。

**Docker 中如何确保加载的是训练模型而不是假的推理服务？**

`compose.yaml` 将宿主机 `./artifacts` 以只读方式挂到 `/app/artifacts`，并把 `MODEL_PATH` 指向其中的 `train/weights/best.pt`。冒烟测试向运行中的 HTTP 服务上传真实 JPG，API 的 `InferenceService` 使用 Ultralytics `YOLO(model_path)` 加载该文件。

**为什么 Docker 使用 CPU PyTorch，而训练使用 CUDA？**

训练证据来自宿主机 `cuda:0`，而交付镜像固定官方 CPU 索引的 PyTorch，便于在没有 GPU 的机器上部署推理。CPU 延迟不应与 `metrics/benchmark.json` 的 GPU 46.13 FPS 直接比较。
