# GB300 NVL72 整柜验收

仅面向一柜 18 台计算托盘。固定负载、逐设备取证。主控是第一台计算托盘。所有正式运行均使用同一份 18 台清单，包含主控本身。

| 范围 | 怎么测 |
|---|---|
| 36 颗 Grace，2,592 核 | 每颗做单核 FP64 FMA，随后每托盘 144 个核同时绑核计算并逐核验算，最后全核矩阵压测 |
| 36 路主存 | 每路本地和跨路 STREAM、双路满核 STREAM、80% 内存校验、EDAC 与内核错误差分 |
| 72 张 GPU | 按 UUID 逐卡记录 DCGM、GEMM、HBM、C2C，每托盘四卡并发 GEMM，整柜 HPL-MxP |
| NVLink 域 | 1,296 个链路端点、5,112 个有向 GPU 对、4/8/64/72 卡集合通信、NVSHMEM 和 NVLoom |
| 72 个 CX-8、18 张双口 BF3 | 每端口双向、四轨 RDMA 和双口 TCP 并发、GPU 绑定、链路和 FEC 差分 |
| 54 块 NVMe | D0/D1 各 3.84 TB、D2 为 1.92 TB。逐盘核对固件、Gen5 x4、SMART、挂载和 fio |
| 管理与机电 | 9 台 NVLink 交换托盘的 18 颗 ASIC、2 台带外交换机、18 张 DPU、电源模块、供液、回液、流量、压差与漏液 |
| 长稳与恢复 | 72 卡持续 FP8/BF16 GEMM 和带校验的 AllReduce，同时加压 CPU、主存和 54 块盘。满载连续 12 小时，授权重启后另做复验 |

## 现场执行

先看 [测试手册](docs/GB300测试手册.md)。在联网的 Ubuntu 24.04 准备机上制作离线包。需要 `apt-utils`、Ubuntu 签名密钥、Python 3、curl 或 wget，以及能访问 NGC 的 Docker、crane 或 skopeo。准备机可用 x86_64 或 ARM64。

```bash
bash run_gb300.sh --download --all-with-images
bash run_gb300.sh --check-bundle ./offline_bundle
```

校验涵盖固定版本源码、DCGM、ARM64 依赖解析以及三份镜像的标签、平台和层清单。各计算托盘先由交付方配好驱动、IMEX、DOCA、CUDA 13 开发工具和 Docker GPU 运行时。排空任务后在各托盘执行 `sudo bash offline_bundle/install_on_gb300.sh`。脚本会重启 DCGM。若已批准用 root 启动 DCGM 多机测试，**仅 T01** 的安装命令追加 `--dcgm-root`。同一版本的仓库须部署到各托盘相同绝对路径。

在 T01 配置现场清单。模板中的机柜编号、固件、盘位、网络、管理接口和仪表范围需按交付文件填写。实际配置文件已被 Git 忽略。请保留示例文件作为模板。

```bash
cp -n configs/hosts.txt.example configs/hosts.txt
cp -n configs/site.example.json configs/site.json
# 按手册填写两份文件，再执行以下命令
export SESSION_ID="$(date +%Y%m%d_%H%M%S)"
echo "$SESSION_ID"
bash run_gb300.sh --check --mode cluster
bash run_gb300.sh --full
```

预检查托盘、依赖和仪表。00 会实际启动 72 个 MPI 进程，检查 DCGM 多机通信，再跑一次 72 卡 torchrun AllReduce，按托盘清单和 UUID 核对设备。**重跑 00 后，旧基线下的模块成绩不再计入本轮验收。**

`--full` 依次执行 `00 01 02 05 06 07 08 03 04`。遇到未通过模块停止后续队列，问题处理后用同一会话编号继续。`--all-perf` 到 03 为止。`--run 05,06` 可单独复测 CPU 和内存。03 和 04 均要求本会话已有通过的 00 基线。**默认只读测盘，系统盘永不写测。** 功耗和长稳在获批的供电、冷却和维护窗口内执行。

程序不会重启设备。保留会话编号，在现场完成获批的重启后，重新打开同一部署目录并执行下列命令。

```bash
export SESSION_ID="<重启前记录的编号>"
bash run_gb300.sh 09
bash run_gb300.sh --pack "reports/session_$SESSION_ID"
```

## 结果

`reports/session_<编号>/` 下包含分模块日志包、`run_data.json`、`metrics.csv`、硬件清册、Excel、Markdown 和文本报告。先看总结报告中的 **硬件实测覆盖**，再对照逐项判定。只有十个模块证据齐全且通过，自动总评才可能为 `PASS`。人工验收项须另行核签。

- `--report` 重新汇总，`--pack` 同时生成归档和 SHA256。Excel 的未知测量留空。人工修改过的工作簿会原样保留，程序另存自动更新版。
- 排查集合通信和 HPL-MxP 时，请同时查看对应的 `.log` 和 `.log.stderr`。更新解析器后，`--report` 仍会沿用历史判定。需要更新验收结论时，请复测受影响的模块。
- `--unit-test` 在 Linux 运行离线回归，不依赖整柜。模拟回归只能验证测试逻辑。实际硬件结论必须来自目标机柜的原始数据。
- [站点模板](configs/site.example.json) · [理论值与复核线](configs/gb300_theoretical_specs.json) · [验收表模板](configs/gb300_acceptance_checklist_template.xlsx)
