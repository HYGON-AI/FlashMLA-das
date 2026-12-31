# Fork PR 的 HCU Runner 隔离

`pull_request_target` 在 GitHub 托管作业中校验打标人写权限、当前 SHA 和 `ready-hcu`，只调度 main 上的工作流。该调度作业使用 `actions: write`，不检出源码。仅接受 GitHub Actions 机器人触发的 main 调度，重新校验 PR、目标分支、SHA 和标签。提交更新后需审查新代码，移除再添加标签，不复用旧运行。

## 维护者本人的 fork

当上游具有写权限的维护者本人开 PR、使用本人所有的个人 fork 并亲自打标时，按维护者提交处理。工作流从 GitHub 拉取 PR 作者、fork 所有者、最近一次 ready-hcu 打标人并重新检查写权限。打标前必须审查当前 SHA 的全部变更，包括他人推入此 fork 的提交。该路径不设置全仓变量，也不代表平台已确认隔离。所有 PR 均执行下方容器检查。

## 其他 fork 首次启用前

请平台管理员核实 `hygon-build`、`hygon-bw1100-1card`、`hygon-bw1000-1card` 全部满足以下条件，并在 PR 留下配置依据或核验记录。

- 每个作业使用一次性 Runner、Pod 和工作目录。没有跨作业可写挂载或可复用的敏感缓存，不能影响发布作业。
- 容器无特权，不能控制宿主机、访问容器运行时套接字或集群服务账号凭据。测试仅分配指定 HCU。
- 网络策略只开放构建和测试需要的服务，禁止访问管理面、云元数据和其他敏感内网资源。限制 Runner 组到受信任的工作流，防止未审核工作流直接调度。

确认后由维护者设置仓库变量 `HCU_FORK_RUNNERS_VERIFIED=true`。未设置时其他 fork PR 在 GitHub 托管作业停止并报告失败。池配置发生变化时先撤销该变量，再重新核验。

## 每次运行

自托管作业只获得 `contents: read`，不传发布凭据，不保留 Git 凭据。工作流从可信提交加载检查脚本到 control，PR 代码单独检出到 source。检出前与执行前都检查运行时套接字、Kubernetes 令牌、CAP_SYS_ADMIN 和挂载信息。执行前还要核对本地 HEAD 与审核的 SHA。

- /ci_public 不存在、属于容器根文件系统或仅有只读挂载时，继续执行。
- /ci_public 或其子目录有可写挂载时，先在私有用户、挂载和 PID 命名空间中用只读空 tmpfs 隐藏该路径，再丢弃能力并执行脚本。不会写入共享卷或修改其权限。
- 如果内核或容器策略禁止创建命名空间，任务停止。请平台在这三个池的 ARC 作业 Pod 模板中移除 /ci_public 挂载，或将该挂载及其子挂载设为 readOnly。无需给容器增加特权。FlashMLA 用 Actions artifacts 传递 wheel。

容器检查无法证明 Pod 生命周期、挂载来源或网络策略。具有评论写权限的 report 作业只在 GitHub 托管环境检出上游受信任代码，按数据读取报告。
