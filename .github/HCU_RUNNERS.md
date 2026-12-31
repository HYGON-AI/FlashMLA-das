# Fork PR 的 HCU Runner 隔离

`pull_request_target` 在 GitHub 托管作业中校验打标人写权限、当前 SHA 和 `ready-hcu`，只调度 main 上的工作流。该调度作业使用 `actions: write`，不检出源码。仅接受 GitHub Actions 机器人触发的 main 调度，重新校验 PR、目标分支、SHA 和标签。提交更新后需审查新代码，移除再添加标签，不复用旧运行。

## 首次启用前

请平台管理员核实 `hygon-build`、`hygon-bw1100-1card`、`hygon-bw1000-1card` 全部满足以下条件，并在 PR 留下配置依据或核验记录。

- 每个作业使用一次性 Runner、Pod 和工作目录。没有跨作业可写挂载或可复用的敏感缓存，不能影响发布作业。
- 容器无特权，不能控制宿主机、访问容器运行时套接字或集群服务账号凭据。测试仅分配指定 HCU。
- 网络策略只开放构建和测试需要的服务，禁止访问管理面、云元数据和其他敏感内网资源。限制 Runner 组到受信任的工作流，防止未审核工作流直接调度。

确认后由维护者设置仓库变量 `HCU_FORK_RUNNERS_VERIFIED=true`。未设置时 fork PR 在 GitHub 托管作业停止并报告失败。池配置发生变化时先撤销该变量，再重新核验。

## 每次运行

自托管作业只获得 `contents: read`，不传发布凭据，不保留 Git 凭据。检出前检查常见运行时套接字、Kubernetes 令牌、可写的 /ci_public 及 CAP_SYS_ADMIN。检查只覆盖容器内可见的部分风险，不能证明 Pod 生命周期、挂载来源或网络策略。构建与测试经 Actions artifacts 传递 wheel。具有评论写权限的 report 作业只在 GitHub 托管环境检出上游受信任代码，按数据读取报告。
