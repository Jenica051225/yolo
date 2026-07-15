# Task 4 实施报告：持久化推理 API

## 实施范围

- 新增 FastAPI 应用工厂、环境配置、SQLAlchemy 数据库模型、Pydantic 响应模式、推理服务与仓储层。
- `POST /api/v1/detections` 验证 JPEG/PNG、大小及可解码性；写入唯一源文件和标注图；成功任务与检测框在同一事务中持久化。
- `GET /api/v1/detections` 返回最新优先的分页任务历史及检测框。
- `GET /health` 仅验证数据库访问和模型文件存在性；不会构造或下载 YOLO 权重。
- 推理服务将 `ultralytics.YOLO` 延迟到首次真实推理时才导入并构造；自动化测试注入假推理服务，不加载 YOLO。
- MySQL 部署配置已写入 `config/.env.example`；测试使用临时 SQLite。输出目录已忽略 Git。

## TDD 红灯记录

1. 先只创建 `tests/test_api.py` 并运行。测试客户端所需的 `httpx2` 不在原开发依赖中，先补入 `requirements-dev.txt` 后重新执行。
2. 随后收集测试按预期失败：`ModuleNotFoundError: No module named 'app'`，即 `app.main` 尚不存在。
3. 手工冒烟暴露 Windows SQLite 文件句柄未在应用关闭时释放。新增 `test_shutdown_releases_sqlite_database_file` 后，修复前以 `PermissionError: [WinError 32]` 失败；在 lifespan 关闭时调用 `engine.dispose()` 后转绿。

## 自动化验证

- ` .venv312\\Scripts\\python.exe -m pytest tests/test_api.py -v`：8 passed。
  - 覆盖健康就绪、错误 MIME、空图片、不可解码图片、成功响应和真实 SQLite 持久化、分页最新优先、推理失败持久化、Windows SQLite 关闭释放。
- ` .venv312\\Scripts\\python.exe -m pytest -v`：26 passed。
- ` .venv312\\Scripts\\python.exe -m ruff check app tests`：All checks passed。

## 接口冒烟验证

使用临时 SQLite、临时模型文件和注入的 `FakeService`（复制上传图为标注图、返回一个 `patches` 检测框）执行真实 `fastapi.testclient` 请求：

- `GET /health`：`200`，`{"database": true, "model": true}`。
- `POST /api/v1/detections`：`201`，`detection_count=1`。
- `GET /api/v1/detections`：`200`，`total=1`。

该冒烟没有构造真实 YOLO；真实模型与 Compose 场景的验证仍按计划留给 Task 5。
