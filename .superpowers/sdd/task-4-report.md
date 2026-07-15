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

## 审查修复追加记录

- P1：SQLite 默认关闭外键约束，直接 SQL 删除 `DetectionJob` 时会留下 `DetectionBox`。已为每个 SQLite 连接注册 `PRAGMA foreign_keys=ON`，并使用应用自身的真实 SQLite 引擎执行 SQL 父记录删除，验证子记录数为 0。
- P2：旧校验只检查图像可解码，因此 PNG 字节搭配 `image/jpeg` 会被接受。已将 Pillow 实际识别的 `JPEG`/`PNG` 格式映射为 MIME 类型并与声明值比较；不匹配返回 422，且不持久化任务。
- 已增加审查建议覆盖：超出限制的上传被 422 拒绝；成功响应返回的 `/outputs/...` 通过实际 GET 返回标注图字节。

### 审查修复验证

- 红灯：新增测试修复前为 9 passed, 2 failed：MIME 伪装获得 201，直接删除父记录后残留 1 条 box。
- 绿灯：` .venv312\\Scripts\\python.exe -m pytest tests/test_api.py -v`：11 passed。
- 全量：` .venv312\\Scripts\\python.exe -m pytest -v`：29 passed。
- 静态检查：` .venv312\\Scripts\\python.exe -m ruff check app tests`：All checks passed。

## 最终审查修复：路径隔离与最小公开面

- 历史响应模式与映射已移除 `source_path`，原始上传路径只保留在服务端持久化记录中。
- 静态服务只挂载 `outputs/annotated` 到 `/outputs/annotated`；`outputs/uploads` 仍用于推理输入，不再有 HTTP 公开路由。
- 回归测试先后验证历史 JSON 不包含 `source_path`、标注图 URL 仍为 200、尝试读取 `/outputs/uploads/<file>` 不是 200。
