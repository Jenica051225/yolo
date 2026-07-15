# 工业钢材表面缺陷检测平台

该项目将公开 NEU-DET 钢材表面缺陷数据集训练得到的 YOLO11n 检测模型，封装为可持久化推理结果的 FastAPI 服务。它用于展示可复现的数据处理、训练、独立测试与容器化交付流程，并非工厂生产准确率声明。

## 架构

`数据准备脚本 -> YOLO11n 训练/测试 -> best.pt -> FastAPI -> MySQL 8 -> 标注图与历史记录`。

- API 在请求时加载 `artifacts/train/weights/best.pt`，保存上传图、标注图、检测框和作业历史。
- Docker Compose 使用 MySQL 8.4；API 仅在数据库健康检查通过后启动。
- Compose 将宿主机 `artifacts/` 只读挂载到容器，将 `outputs/` 读写挂载为推理证据目录。

## 数据与复现

数据来源为公开 [NEU-DET GitHub 镜像](https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection)。数据准备以固定种子 42 按类别分层切分：训练 1440、验证 180、测试 180（80/10/10）。可审计清单位于 `data/neu_det/dataset_manifest.json`。

训练使用 Python 3.12、`yolo11n.pt`、`imgsz=640`、`batch=4`、`epochs=50`、`seed=42` 与 `cuda:0`。本次产物记录的精确复现命令为：

```powershell
.\.venv312\Scripts\python.exe scripts\train.py
```

训练设置和耗时可在 `artifacts/train/training_summary.json` 查看：50 epoch 用时 **2529.91 秒**。重新训练前先安装适配本机 CUDA 和驱动的 PyTorch；训练脚本不会将请求的 CUDA 静默降级为 CPU。

## 独立保留测试集结果

以下均为独立保留的 **NEU-DET test** 集结果，来自 `metrics/test_metrics.json`，不是验证集结果：

| 指标 | 数值 |
| --- | ---: |
| Precision | 0.6696 |
| Recall | 0.7243 |
| mAP@50 | 0.7328 |
| mAP@50-95 | 0.4220 |

基准记录在 `metrics/benchmark.json`：在 `cuda:0`、640 输入、单张 `crazing_101.jpg`、1 次预热及 20 次迭代的条件下，测得 **46.13 FPS**（平均 21.68 ms）。该数值不代表 Docker CPU 推理吞吐量或生产 SLA。

## 本机安装与运行

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements-cuda-cu126.txt
python -m pip install -r requirements.txt
Copy-Item config/.env.example config/.env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`config/.env` 是本机配置，已被 Git 忽略。请按自己的 MySQL 账户和模型路径调整它。

## Docker Compose（CPU 推理）

Docker 镜像通过 `requirements-cpu.txt` 从官方 CPU PyTorch 索引安装固定版本 `torch==2.7.1+cpu` 和 `torchvision==0.22.1+cpu`；CUDA 训练依赖保持在宿主机环境中。

### 全新克隆的模型前置条件

仓库**不包含或版本管理**训练权重。启动 Compose 前，宿主机必须已有可读的 `artifacts/train/weights/best.pt`；Compose 只会将该路径只读挂载进容器。

选择以下其中一种方式准备工件：

1. 在受 CUDA 支持的训练环境中准备数据并训练：

   ```powershell
   .\.venv312\Scripts\python.exe scripts\prepare_dataset.py
   .\.venv312\Scripts\python.exe scripts\train.py
   ```

2. 从受信任的工件包将 `best.pt` 放到 `artifacts/train/weights/best.pt`，并将以下哈希与该工件包发布方提供的 SHA-256 值核对：

   ```powershell
   Test-Path artifacts/train/weights/best.pt
   Get-FileHash artifacts/train/weights/best.pt -Algorithm SHA256
   ```

确认模型就绪后启动并验证：

```powershell
docker compose build api
docker compose up -d
python scripts/smoke_test.py --base-url http://localhost:8000 --image data/neu_det/images/test/crazing_101.jpg
docker compose logs --no-color api
docker compose ps
docker compose down
```

```powershell
curl.exe -i http://localhost:8000/health
```

只有响应为 `200` 且包含 `"model":true` 时才可执行推理。若未按上述任一方式提供 `best.pt`，`/health` 返回 `503` 与 `"model":false` 是预期行为；这不表示 Compose 或数据库启动失败。

如果宿主机的 8000 端口已被其他服务占用，可仅覆盖宿主机映射端口（容器内 API 仍为 8000）：`$env:API_PORT=8002; docker compose up -d`，随后将冒烟脚本的 `--base-url` 改为 `http://localhost:8002`。

Compose 中的 `defect_user`、`defect_password` 与 `local-root-password` 均是**仅限本机演示**的默认值，不是生产密钥。生产部署必须通过外部密钥管理或已注入的环境变量覆盖 `MYSQL_DATABASE`、`MYSQL_USER`、`MYSQL_PASSWORD` 和 `MYSQL_ROOT_PASSWORD`，并限制 MySQL 网络访问。

## API 示例

```powershell
curl.exe http://localhost:8000/health
curl.exe -X POST http://localhost:8000/api/v1/detections -F "file=@data/neu_det/images/test/crazing_101.jpg;type=image/jpeg"
curl.exe "http://localhost:8000/api/v1/detections?page=1&page_size=20"
```

`POST /api/v1/detections` 返回作业 ID、真实模型路径、延迟、检测框和 `/outputs/annotated/...` 标注图 URL。`GET /api/v1/detections` 返回不包含本地源文件路径的分页历史记录。

## 证据位置

- 模型：`artifacts/train/weights/best.pt`
- 训练配置和时长：`artifacts/train/training_summary.json`
- 独立测试指标：`metrics/test_metrics.json`
- 测试预测可视化：`metrics/test_predictions/`
- 推理原图：`outputs/uploads/`（仅服务端保存，不通过 HTTP 公开）；标注图：`outputs/annotated/`（仅通过 `/outputs/annotated/...` 公开）
- 容器端到端检查：`scripts/smoke_test.py`

## 限制

- 数据集是公开实验数据，未覆盖现场光照、相机、材料、速度、缺陷分布或业务阈值；投入生产前必须使用目标产线数据做验证、漂移监控和验收。
- 目前的 API 是同步单进程推理，未提供认证、限流、审计、队列、模型版本治理或高可用部署。
- 当前 Compose 默认凭证只用于本机演示，不能作为生产安全配置。
- 不应将上述独立测试集指标或基准速度表述为工厂生产准确率、召回率或吞吐量承诺。

## 许可与来源致谢

NEU-DET 数据来自上述公开镜像；使用、再分发或商业化前请核对其上游数据条款。模型与训练使用 [Ultralytics](https://www.ultralytics.com/license)；请根据其 AGPL-3.0 或企业许可条款选择合适许可。项目交付时应一并保留数据来源、模型产物与指标证据。
