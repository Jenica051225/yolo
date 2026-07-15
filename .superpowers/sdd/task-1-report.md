# Task 1：Python 环境与依赖报告

## 状态

完成。环境实现提交：`37fe1e3410020c0e36a73eb900a800b15640908f`（`chore: bootstrap CUDA Python environment`）。

## 改动

- 新建 `.gitignore`，忽略 `.venv312`、本地 `config/.env`、数据集、权重、数据库、生成图像、训练运行目录和指标输出。
- 新建 `requirements.txt`：固定 YOLO/图像/配置核心依赖，并加入 API 运行时依赖 `fastapi`、`uvicorn[standard]`、`SQLAlchemy`、`PyMySQL` 和 `python-multipart`。
- 新建 `requirements-dev.txt`：引入运行时清单并固定 `pytest` 与 `ruff`。
- 新建 `config/.env.example`，给出任务规定的 `cuda:0`、`yolo11n.pt`、`imgsz=640`、`batch=4`、`epochs=50` 和 `seed=42` 默认值。
- 在本机创建未纳入 Git 的 `.venv312`（Python 3.12 x64），安装 CUDA 版 PyTorch、项目依赖和开发依赖。

## 安装命令

```powershell
winget install --id Python.Python.3.12 --exact --scope user --silent --accept-package-agreements --accept-source-agreements
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install --upgrade pip
.\.venv312\Scripts\python.exe -m pip install -r requirements-cuda-cu126.txt
.\.venv312\Scripts\python.exe -m pip install -r requirements-dev.txt
```

已安装的 CUDA 核心包为 `torch==2.13.0+cu126` 和 `torchvision==0.28.0+cu126`。PyTorch 不写入 `requirements.txt`，以避免在非 NVIDIA 平台错误安装 CUDA wheel。

## 验证命令与输出

```powershell
py -3.12 -c "import platform, sys; print(sys.version); print(platform.architecture()[0])"
```

输出：`3.12.10 ... [MSC v.1943 64 bit (AMD64)]`，`64bit`。

```powershell
.\.venv312\Scripts\python.exe -c "import torch; assert torch.cuda.is_available()"
.\.venv312\Scripts\python.exe -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'Device: {torch.cuda.get_device_name(0)}')"
```

输出：

```text
PyTorch: 2.13.0+cu126
CUDA: 12.6
Device: NVIDIA GeForce RTX 2060
```

```powershell
.\.venv312\Scripts\python.exe -c "import cv2, dotenv, fastapi, pymysql, sqlalchemy, ultralytics, uvicorn, yaml; print('critical imports: OK'); print(f'FastAPI: {fastapi.__version__}; SQLAlchemy: {sqlalchemy.__version__}; Uvicorn: {uvicorn.__version__}')"
.\.venv312\Scripts\python.exe -c "from dotenv import dotenv_values; expected={'TRAIN_DEVICE':'cuda:0','YOLO_MODEL':'yolo11n.pt','YOLO_IMGSZ':'640','YOLO_BATCH':'4','YOLO_EPOCHS':'50','RANDOM_SEED':'42'}; actual=dotenv_values('config/.env.example'); assert actual == expected, actual; print('example configuration: OK')"
.\.venv312\Scripts\python.exe -m pip check
```

输出：

```text
critical imports: OK
FastAPI: 0.139.0; SQLAlchemy: 2.0.51; Uvicorn: 0.51.0
example configuration: OK
No broken requirements found.
```

`git check-ignore -v` 已确认 `.venv312`、`data/`、`weights/`、`runs/` 和 `config/.env` 被忽略，`config/.env.example` 由否定规则保留。`git diff --cached --check` 在环境提交前通过（无输出）。

## 担忧与边界

- 未执行训练：该任务仅要求环境与 GPU 可用性验证；训练需要真实数据集并会下载 `yolo11n.pt`。
- CUDA 已在当前 RTX 2060 / 驱动 581.29 上验证可用；部署到其他主机时必须再次执行 CUDA 断言，训练代码仍需按任务要求在请求 `cuda:0` 不可用时快速失败。
- 所有直接依赖已固定为精确版本；尚未生成包含哈希的完整传递依赖锁文件，若需跨时间严格字节级复现，应在发布阶段新增平台专用 lockfile。
- `ruff check .` 报告 `work/neu-det-source` 既有文件的 74 项问题（主要为未使用导入）；这些文件不属于本任务，未作修改。环境导入、CUDA 断言和依赖一致性验证均通过。

## P1 可复现性修复（2026-07-15）

- `requirements.txt` 与 `requirements-dev.txt` 中的所有直接依赖均已固定为当前已验证环境的精确版本；通用清单不包含 `torch` 或 `torchvision`。
- 新增 `requirements-cuda-cu126.txt`，以 `https://download.pytorch.org/whl/cu126` 为索引并精确固定 `torch==2.13.0+cu126` 和 `torchvision==0.28.0+cu126`。
- 新环境安装顺序：

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements-cuda-cu126.txt
.\.venv312\Scripts\python.exe -m pip install -r requirements-dev.txt
```

- 已在现有 `.venv312` 执行 `pip install --dry-run -r requirements-cuda-cu126.txt` 和 `pip install --dry-run -r requirements-dev.txt`；两者均解析为已安装的精确版本。
- 导入与 CUDA 验证通过：`torch==2.13.0+cu126`、`torchvision==0.28.0+cu126`、CUDA `12.6`、设备 `NVIDIA GeForce RTX 2060`；关键导入和 `pip check` 均通过。
