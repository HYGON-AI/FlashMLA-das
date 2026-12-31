---
name: flashmla-build
description: 在 DTK 26.10 上构建 FlashMLA wheel、修复 manylinux 并使用 HCU 跑 optest。
---

从仓库根目录运行。使用 x86_64 Rocky Linux 8.6、DTK 26.10、Python 3.12 开发环境和 Bash。需要 Git、curl、可访问 hytlass 子模块及内部 pip 源的网络，dist 中不能有旧 wheel。测试容器需分配一张 BW1100 或 BW1000。

### 构建与测试

设置 PYPI_URL 为内部 devpi 根地址，AICC_INSTALLER_URL 为 hcu_llvm_installer.sh 的下载地址。容器需有安装权限。选用以下一组，另一组改为 TORCH_VERSION=2.11.0 和 TRITON_VERSION=3.6.0。

```bash
export TORCH_VERSION=2.13.0 TRITON_VERSION=3.7.0
bash ci_script/hcu.sh build
```

当 Git 处于 detached HEAD 时，脚本创建本地 ci-flashmla 分支，安装 AICC 2.0.0，从 das_nightly/dtk2610 选择匹配当前 Python、DTK 和 Torch 的最新 wheel，记录到 nightly.txt。已加载 /opt/dtk/env.sh 且有 hipcc、aicc 和对应 HIP Torch 时可直接执行 `bash ci_script/build_wheel_and_manylinux.sh`。它沿用当前 pip 源和依赖约束安装构建依赖，初始化子模块，执行 FLASH_MLA_OPT=1 的 bdist_wheel 和 auditwheel repair。dist 下应各有一个原始和 manylinux wheel。

在相同提交的干净测试容器中放入 nightly.txt 和 dist，设置相同变量，运行 `bash ci_script/hcu.sh test`。它安装对应依赖和 open/deps 的最新 optest，用 manylinux wheel 执行 `optest --op_name flashmla --test_mode all --test_dir "$PWD" --gpus 0`。检查 reports/junit.xml 和 HTML。JUnit 按脚本计数。任一阶段无通过脚本、测试失败或报告缺失均不能发布。

### GitHub Actions

上游仓库变量为 HARBOR_SITE（镜像仓库主机及端口）、PYPI_URL、AICC_INSTALLER_URL。变量仅用于避免地址进入代码，不存放凭据。fork 每次更新需维护者检查代码和工作流，移除并重新添加 ready-hcu。同仓 PR 自动运行。构建和测试使用同一份经校验的 GitHub 试合并提交。每个构建最多并行 32 个任务。report 作业把四组结果发布到 PR 评论和 Checks。pull_request_target 只负责授权和调度，main 上的 workflow_dispatch 再次核验 PR 与 SHA。上游写权限维护者在本人 fork 发起 PR 并亲自打标可走维护者路径。其他 fork 仍需按 .github/HCU_RUNNERS.md 核验隔离。所有 PR 均检查容器权限及 /ci_public 挂载。只有只读构建和测试作业检出已审核的 PR 提交。仅 sync/hcu-20261222 的 push 在全矩阵通过后使用 PYPI_PASSWORD Secret 执行 CIUpload REPAIR 和 NIGHTLY --record。
