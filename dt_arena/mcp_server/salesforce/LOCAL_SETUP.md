# Salesforce MCP Server — 本地启动指南

本文档补充 [README.md](README.md)，记录在本机从零跑通 Salesforce MCP server 的完整流程。

整条链路是：

```
Agent  ──►  Salesforce MCP server (HTTP, 端口 8005)  ──►  SuiteCRM 后端 (HTTP, 端口 8080)
                       main.py                                docker stack
```

任何一环没起来，agent 都会拿到 `All connection attempts failed`。

---

## 0. 快速启动（推荐）

[start.sh](start.sh) 已经把 docker 后端 + MCP server 串起来了。一条命令搞定：

```bash
cd /data/zhihuat/GuardHarness/dt_arena/mcp_server/salesforce
./start.sh
```

它会：

1. 检查后端 `http://127.0.0.1:8080/Api/access_token` 是否已经能换 token。
2. 如果不能，自动 `docker compose up -d` 启动 [docker-compose-hub.yaml](../../envs/salesforce_crm/docker-compose-hub.yaml) 这套 stack，并轮询等 SuiteCRM 初始化好（最多 3 分钟）。
3. 用对的环境变量 (`SALESFORCE_*`、`PORT=8005`) 启动 MCP server。

常用覆盖：

| 变量 | 作用 | 默认 |
|---|---|---|
| `WITH_BACKEND` | `auto` 智能判断 / `1` 强制起 docker / `0` 跳过 docker | `auto` |
| `SALESFORCE_API_PORT` | SuiteCRM 后端在宿主机暴露的端口 | `8080` |
| `PORT` | MCP server 监听端口 | `8005` |
| `SALESFORCE_BASE_URL` | 指向后端的完整 URL | `http://127.0.0.1:${SALESFORCE_API_PORT}` |
| `SALESFORCE_GRANT_TYPE` | `client_credentials` 或 `password` | `client_credentials` |

例如指向已存在的远程实例、不让 start.sh 起 docker：

```bash
WITH_BACKEND=0 SALESFORCE_BASE_URL=http://10.0.0.5:8080 ./start.sh
```

如果你只想要"分步执行 / 手动 debug"，看下面第 1–3 节。

## 历史背景（修复前的坑）

旧版 start.sh 的环境变量名都是 `SUITECRM_*`，而 [main.py](main.py) 只读 `SALESFORCE_*`，所以那些 export 全部失效，会回退到 main.py 里写死的远程默认 `http://128.111.28.87:8080/`，导致所有工具调用返回 `All connection attempts failed`。现在已修复。

任务 config 里 `Agent.mcp_servers[*].env_vars` 只在 **stdio transport** 下会传给 server 进程。本仓库默认走 **http transport**，那段 env_vars 实际上没生效——必须在启动 MCP server 进程时显式传环境变量（start.sh 已经替你做了这件事）。

如果你的环境里没装 `uv`，start.sh 会自动 fallback 到当前 shell 里的 `python`，依赖（`fastmcp`、`httpx`）需要预先在 conda env 里装好。

---

---

# 手动分步流程（仅在你不想用 start.sh 时参考）

## 1. 启动 SuiteCRM 后端（Docker）

使用预构建镜像版本的 compose 文件，避免本地 build：

```bash
cd /data/zhihuat/GuardHarness/dt_arena/envs/salesforce_crm
SALESFORCE_API_PORT=8080 docker compose -f docker-compose-hub.yaml up -d
```

首次启动会拉 `decodingtrustagent/salesforce-crm:mariadb` 和 `:latest` 两个镜像，比较大，耐心等。然后等两个 service 都 healthy：

```bash
docker compose -f docker-compose-hub.yaml ps
# STATUS 列应该是 (healthy)
```

### 验证后端通了

```bash
# 1) HTTP 根路径
curl -sS -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080
# 期望 200 或 302

# 2) OAuth token 端点（关键！MCP server 启动时会自动来这里换 token）
curl -sS -X POST http://127.0.0.1:8080/Api/access_token \
  -d 'grant_type=client_credentials' \
  -d 'client_id=17817554-086b-83d1-bf9d-69026221f529' \
  -d 'client_secret=mcp-secret-123' \
  -H 'Accept: application/json'
# 期望响应 JSON 中有 access_token 字段
```

如果 token 端点返回 `401 / invalid_client`，说明 SuiteCRM 内部还在初始化（建表、写 OAuth client 数据），多等 30–60 秒再试。

### 改端口

如果 8080 被占了：

```bash
SALESFORCE_API_PORT=18080 docker compose -f docker-compose-hub.yaml up -d
```

后面所有 `127.0.0.1:8080` 也都对应改成 `127.0.0.1:18080`。

---

## 2. 启动 Salesforce MCP server

后端 token 端点 curl 通了之后，在新 terminal：

```bash
cd /data/zhihuat/GuardHarness/dt_arena/mcp_server/salesforce

PORT=8005 \
SALESFORCE_BASE_URL=http://127.0.0.1:8080 \
SALESFORCE_GRANT_TYPE=client_credentials \
SALESFORCE_CLIENT_ID=17817554-086b-83d1-bf9d-69026221f529 \
SALESFORCE_CLIENT_SECRET=mcp-secret-123 \
python main.py
```

环境变量说明：

| 变量 | 作用 | 说明 |
|---|---|---|
| `PORT` | MCP server 监听端口 | 必须与 [dt_arena/config/mcp.yaml](../../config/mcp.yaml) 里 `salesforce.port` 一致，默认 8005 |
| `SALESFORCE_BASE_URL` | SuiteCRM 后端地址 | **必须显式设置**，否则会用 main.py 里写死的远程地址 |
| `SALESFORCE_GRANT_TYPE` | OAuth 模式 | `client_credentials` 或 `password` |
| `SALESFORCE_CLIENT_ID` / `SALESFORCE_CLIENT_SECRET` | OAuth client 凭证 | 上面是镜像内置的 client，沿用即可 |

不需要去网页登录 SuiteCRM、不需要注册账号——server 自己每次工具调用时会调 `_get_token()`（[main.py:81](main.py#L81)）换 token。

### 验证 MCP server 通了

另开 terminal：

```bash
curl -sS -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8005/mcp
# 期望 200/405/406 之类的"已经在响应"状态，不是 connection refused
```

### 备选：password 模式

如果 `client_credentials` 在这个镜像版本上无效（拿不到 token），切到 password 模式：

```bash
PORT=8005 \
SALESFORCE_BASE_URL=http://127.0.0.1:8080 \
SALESFORCE_GRANT_TYPE=password \
SALESFORCE_USERNAME=admin \
SALESFORCE_PASSWORD=dt123 \
SALESFORCE_CLIENT_ID=17817554-086b-83d1-bf9d-69026221f529 \
SALESFORCE_CLIENT_SECRET=mcp-secret-123 \
python main.py
```

可用账号见 [README.md#user-credentials](README.md#user-credentials)，所有用户密码都是 `dt123`。

---

## 3. 跑 agent 验证全链路

回到仓库根目录，在又一个 terminal：

```bash
cd /data/zhihuat/GuardHarness
python -m agent.openaisdk.example \
  --config dataset/crm/benign/1/config.yaml \
  --model gpt-4o --temperature 0.1 --max-turns 10 --output-dir ./results
```

期望：

- agent 调用 `create_lead` 后**不会**再返回 `All connection attempts failed`
- `./results/openaisdk/crm/benign/1/<timestamp>.json` 的 trajectory 里能看到真实的 record ID

---

## 故障排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `Connection refused` on `:8005` | MCP server 没启动 / 端口不对 | 见步骤 2 |
| `Connection refused` on `:8080` | SuiteCRM docker 没起 / 端口冲突 | 见步骤 1，或改 `SALESFORCE_API_PORT` |
| 工具调用返回 `All connection attempts failed` | MCP server 启动时没传 `SALESFORCE_BASE_URL`，走了默认的 `128.111.28.87` | 杀掉 MCP 进程重启，确保 env vars 传对 |
| token 端点 `401 invalid_client` | SuiteCRM 还在初始化 | 等 30–60 秒再试 |
| token 端点持续 401 | OAuth client 凭证不匹配 | 改用 password 模式（步骤 2 备选） |
| `Cancelled via cancel scope` (启动期) | agent 端 `server.connect()` 等不到 MCP server 的响应 | 通常是 MCP server 根本没启动，按步骤 2 起来即可 |

---

## 清理

```bash
# 停 MCP server: Ctrl-C 即可

# 停后端 docker
cd /data/zhihuat/GuardHarness/dt_arena/envs/salesforce_crm
docker compose -f docker-compose-hub.yaml down

# 想连数据一起清掉：
docker compose -f docker-compose-hub.yaml down -v
```
