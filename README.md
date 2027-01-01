# Underwater VLA Navigation

本项目研究 π0.5、U0 与移除 CAP 的 GR00T + DiT 在 Stonefish 水下充电站导航任务中的表现。14 组训练配置和 1 组作者权重对照共用 40 个固定初始场景。完整组名见 [实验配置索引](configs/groups.csv)。

## 快速检查

快速检查使用 Python 3.10 及以上版本，在仓库根目录运行。历史结果复算和图像增强各使用独立的 Python 3.11 及以上环境。以下检查仅使用标准库，涵盖 Python 语法、数据划分、场景文件哈希、桥接脚本、训练入口及 6 组续训计划。

```bash
python scripts/check.py
```

训练集与开发集分别取自 USIM 训练分区的 80 条和 20 条轨迹，另有测试分区的 30 条轨迹。闭环评估采用独立的 40 个仿真场景。每个场景的初始状态、场景描述和路径数组保存在 nav40/scenes，协议见 [protocol.json](nav40/protocol.json)。

## 上游代码

训练和仿真需要 Git 及上游代码。快速检查与历史结果复算可跳过此节。请按下载方式选择一种命令，在仓库根目录执行。

**Git 克隆**

```bash
git submodule update --init --recursive
```

**源码 ZIP**

```bash
python scripts/fetch_deps.py
chmod +x code/lab
```

脚本按 [版本清单](dependencies.lock.json) 获取三个仓库，再递归初始化子模块。已有相同版本的检出也会补齐嵌套依赖。若此前已用旧版脚本下载，可单独补齐仿真依赖并检查状态。

```bash
git -C third_party/u0env submodule update --init --recursive
git -C third_party/u0env submodule status --recursive
```

检查输出应包含 `Stonefish`、`ros_ws/src/stonefish_ros` 和 `tools/lerobot`。行首的 `-` 表示尚待初始化，`+` 表示当前提交与锁定版本有差异。源码 ZIP 解压后可能丢失执行权限，训练和评估均通过 `code/lab` 启动。

| 仓库 | 用途 | 固定版本 |
| --- | --- | --- |
| [u0-openpi](https://github.com/VincentGu2000/u0-openpi) | π0.5 相关实现与图像增强 | b1d85ef |
| [u0model](https://github.com/VincentGu2000/u0model) | GR00T、U0 与原生图像增强 | 1a9fe66 |
| [u0env](https://github.com/VincentGu2000/u0env) | Stonefish、ROS 与 BlueROV2 | 3f4b840 |

u0-openpi 使用实验版本。u0model 和 u0env 固定到可公开获取的兼容版本。实验时的 u0model 本地快照与公开版本在微调入口和项目配置上存在差异。u0env 本地版本涉及启动文件、路径跟踪和桥接改动。各评估目录保留实际使用的控制代码、ROS 桥接及启动模板，场景路径在运行时填入。第三方代码及资源遵循各上游项目的许可与使用要求。

## 训练环境与输入

仓库只分发代码与配置。模型文件、USIM 原始数据、仿真资产、环境镜像和历史日志需单独准备。建议在独立的 Linux 工作副本中操作。

- 使用 CUDA、PyTorch 2.5.1、torchvision 0.20.1、transformers 4.51.3。训练和 ROS 环境的软件清单见 [code/meta](code/meta)。根目录 requirements.txt 仅用于离线统计。
- 按上游说明编译 ROS Noetic、Stonefish、stonefish_ros 和 BlueROV2，准备所需机器人描述资源及图形显示。默认从仓库的 third_party 加载上游代码。Conda 通过 conda info --base 定位。
- 在独立的 Python 3.11 及以上环境安装 u0-openpi，通用增强使用 JAX 0.8.0 和 augmax 0.4.1 的 CPU 进程。启动 worker.sh 前激活该环境，或设置 NAV_PI_PYTHON。
- USIM 目录下应有 train 和 test。基础模型目录下放置 GR00T-N1.5-3B、pi05_base/params 以及从 code/meta 复制的两份 JSON 清单。将 paligemma_tokenizer.model 放入 code/land_v1。U0 原生增强读取作者模型目录下的 experiment_cfg/metadata.json，作者对照还需要完整模型。

### 路径设置

下表中的资源目录以仓库根目录为基准。外部资源可以保留在已有位置，通过环境变量指定绝对路径。将个人配置写在仓库根目录的 .env.local 中，每行使用 export 声明，运行前在各终端执行 source .env.local。Git 已忽略该文件。

| 环境变量 | 默认值 |
| --- | --- |
| NAV_USIM | datasets/usim |
| NAV_BASE | models/land |
| NAV_U0_FINAL | models/u0_final |
| NAV_U0_MODEL | third_party/u0model |
| NAV_U0_ENV | third_party/u0env |
| NAV_TRAIN_ENV、NAV_ROS_ENV | u0、ros_env |
| NAV_CONDA_SH | Conda 自动发现的初始化脚本 |
| NAV_ROS_SETUP | NAV_U0_ENV 下的 ros_ws/devel/setup.bash |
| NAV_PI_PYTHON | 当前终端的 python |

仓库迁移后请在新位置重新编译 ROS 工作空间，更新带有绝对路径的外部环境配置。各训练入口以 code/land_v1 为工作目录。建议为包含 ROS 或 Unix 套接字的任务选择简短路径。

## 训练入口

从根目录开始，随后在 code/land_v1 下运行各组脚本。以下命令准备输入并启动第一组训练。

```bash
export PATH="$PWD/code:$PATH"
cd code/land_v1
mkdir -p logs
lab u0 python export_pi.py
lab u0 python NAV-01/prepare_nav.py
bash NAV-01/run.sh
```

其余组使用配置索引的 source_id 作为目录名 G。π0.5 使用 `bash "$G/run.sh"`，U0 使用 `bash "$G/run.sh" --train`。先完成 NAV-01 和 nav-pi0.5-2，再按编号依次运行 nav-u0-01 至 nav-u0-06。U0 的检查脚本会读取前两组的配置和训练记录。π0.5 的续训依次运行 nav-pi0.5-03 至 nav-pi0.5-06。nav-u0-07 和 nav-u0-08 分别继承 nav-u0-06 和 nav-u0-03。续训脚本按原计划核对来源步数或权重摘要。重新训练产生新检查点时，需同步核对 plan.json 和 train.py 中的来源步数及权重校验条件，并另存新实验配置。

- 通用增强组 nav-pi0.5-2、nav-pi0.5-04、nav-pi0.5-06、nav-u0-02、nav-u0-04 在另一终端的同一工作目录运行 `bash "$G/worker.sh"`，等待 augment.sock 就绪。
- 原生增强组 nav-u0-06 依次运行 `lab u0 python nav-u0-06/cache.py` 和 `lab u0 python nav-u0-06/native_video.py`。
- 两组 U0 续训在首次启动前执行以下命令，复用原生增强缓存并建立检查点路径。

```bash
mkdir -p u15weights/{nav-u0-07,nav-u0-08}
echo u15 > u15weights/location.txt
ln -s ../nav-u0-06/rgb nav-u0-07/rgb
for G in nav-u0-07 nav-u0-08; do
  for W in best.pt last.pt; do
    ln -s "../u15weights/$G/$W" "$G/$W"
  done
done
```

## 闭环评估

训练完成并保留验证记录后，在仓库根目录依次执行。首批 10 组完成后，作者对照会复核第 19 场的场景一致性。最后两项分别评估 π0.5 和 U0 的 15 轮续训模型。每个评估目录的 live 子目录保存运行记录。

```bash
bash scripts/eval.sh nav40
bash scripts/eval.sh author40
bash scripts/eval.sh pi15eval
bash scripts/eval.sh u15eval
```

## 历史结果复算

复算需要单独提供 `Experiments.zip`。锁定的 NumPy 2.4.6 和 Matplotlib 3.11.0 均要求 Python ≥ 3.11。以下示例使用 Python 3.11 在 Linux 下创建独立环境，运行时请将示例路径替换为实际归档路径。脚本调用 analysis 中的统计和绘图代码，在当前目录生成 replay_ 开头的独立文件夹，核对 600 场记录和 105 组配对结果。请仅使用可信的实验归档。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py /path/to/Experiments.zip
```
