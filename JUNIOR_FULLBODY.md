# Junior 全身动作头

在服务器 `/data/WAM_Infra/OpenWAM` 使用。训练集和客户端收发的物理向量宽度为 42；Foundation 动作编码器、解码器与 proprio 仍使用 80 维。训练掩码启用 42 个输出槽。已有 30 维数据仍选用原来的 reader。

## 标签和客户端接口

下表的索引均从 0 开始，区间包括两个端点。腕、肘相对 `base_link`。腕姿态沿用 `*_arm_link7` 的旋转矩阵前两列，肘位置取 `*_arm_link4` 原点。

| 原始向量索引 | 模型槽位 | state，当前时刻 | action，接下来一步 |
|---|---|---|---|
| 0–8、9–14 | 0–8、10–15 | 左腕位置（m）、旋转 6D、左手 6 个关节（rad） | 相同物理量的下一帧目标 |
| 15–23、24–29 | 34–42、44–49 | 右腕位置、旋转、右手关节 | 同上 |
| 30–32、33–35 | 68–70、71–73 | 左肘、右肘 XYZ（m） | 下一帧左右肘 XYZ |
| 36、37 | 74、75 | `joint_motor` 升降（m）、`joint_qugan` 俯仰（rad） | 下一帧升降、俯仰 |
| 38–41 | 76–79 | `joint_wheel1…4` 当前轮角（rad，折回到 [-π, π)） | 各轮从当前到下一帧的转角增量（rad/步） |

每一步先对原始关节反馈做时间插值，然后做 FK。当前腕、手、肘和躯干使用 t 时刻，动作使用 t+1/fps 时刻，车轮动作是两个时刻的差。轮角先按原始时间序列解绕，要求相邻有效采样之间各轮转动小于半圈。默认 10 Hz，预测 32 步。车轮标签来自编码器；当前数据无独立的底盘平面里程计标签。

## 新采集的数据如何训练

在服务器上，把新的 Junior RGB H5 放在 `/data/WAM_Infra` 下。每段需要头部相机画面、带时间戳的双臂和手指关节反馈、升降、俯仰以及四个轮子的实测位置。H5 中已有任务指令时会优先使用，否则使用下面的 `--prompt`。

```bash
cd /data/WAM_Infra/OpenWAM
RAW=/data/WAM_Infra/data/collection/your_new_session
DATA=assets/junior_data/your_new_session_fullbody
./train_junior.sh prepare-fullbody "$RAW" "$DATA" --prompt "your task instruction"
```

把 `RAW` 换成新采集的目录，把 `DATA` 换成一个新的输出目录。该入口直接读取 H5 并生成 42 维训练集，转换用的中间文件会自动清理。它保留手臂静止、只有底盘移动的时段。请检查转换日志中保留的段数、帧数以及跳过的 H5。旧橙色袋子示范可用于检查流程；学习主动升降和底盘移动需要新示范实际包含这些动作。

如需复用以前转好的 30 维数据和它引用的原始 H5，可单独调用 `scripts/convert_junior_fullbody.py SOURCE_30D OUTPUT_42D`。这种方式沿用旧数据的时间范围。

脚本复用 `/data/WAM_Infra/tools/to_openwam/convert_collection.py` 里的 FK 和统计函数。它按 episode 元数据找到 H5，核对 URDF 哈希和每一帧原 30 维 state/action；输出新目录，保留视频、指令和训练/验证划分，按训练集分别计算 state/action 统计量。默认 URDF 在原转换器旁；用 `--help` 查看路径选项。旧数据目录无需修改。

## 检查动作头

```bash
cd /data/WAM_Infra/OpenWAM
DATA=assets/junior_data/your_new_session_fullbody
WEIGHTS=assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors
docker run --rm -u "$(id -u):$(id -g)" -e PYTHONPATH="$PWD" \
  -v "$PWD:$PWD:ro" -w "$PWD" --entrypoint python openwam:cu128 \
  scripts/check_junior_fullbody.py "$DATA" --weights "$WEIGHTS"
```

这个 CPU 检查使用真实训练样本，验证 42 个有效槽、训练和部署归一化、输出还原为 42 个物理量。提供 `--weights` 时，还会从 checkpoint 读取动作解码层，用测试隐藏特征和仓库的动作损失做反向传播，检查所有 42 行有梯度、其余行无梯度。该检查不保存权重。

## 启动微调

```bash
cd /data/WAM_Infra/OpenWAM
nvidia-smi
# 将 GPUS 换成当前可用的卡。下面是单卡示例。
GPUS=4 BATCH=1 EPOCHS=5 ./train_junior.sh assets/junior_data/your_new_session_fullbody
```

入口从数据宽度选择 `dataloader=junior_fullbody` 或 `dataloader=junior`，指定与 Foundation 匹配的 Wan2.2 骨干。可传 Hydra 参数，例如 `training.learning_rate=5e-5`。启动时会打印日志和输出目录。服务使用对应训练 checkpoint 的 `config.yaml` 和 `normalization_stats.npy` 自动选择物理量归一化和槽位映射。

## 接入机器人

新 checkpoint 的客户端发送上述 42 维 state，读取每步 42 维物理 action；归一化由 OpenWAM 服务完成。控制端需支持双腕主目标、左右肘位置辅助目标、升降/俯仰和车轮增量。旧 30 维 bridge 需要另行适配。给速度接口发车轮目标时按实际步长把每步增量换成 rad/s；若底盘接收机体速度，则需按 Junior 轮组的几何、半径和轮序转换。在这批橙色袋子示范里，肘部明显移动，升降、躯干与轮子基本静止；学习主动移动需要有相应动作的示范。

## 文件分工

| 文件 | 用途 |
|---|---|
| `configs/dataloader/junior_fullbody.yaml` | 42→80 槽位和全身统计块，继承 Junior 的视频与时间配置 |
| `openwam/dataloader/junior.py` | 新增全身 reader、字段顺序与布局校验；与 30 维 reader 共用归一化逻辑 |
| `openwam/dataloader/registry.py` | 把新 reader 注册成可用的 Hydra 数据类型 |
| `scripts/convert_junior_fullbody.py` | 由旧数据及原始 H5 构造新的 42 维数据集 |
| `scripts/check_junior_fullbody.py` | 检查真实数据、动作头梯度和部署端物理量 |
| `train_junior.sh` | 用 prepare-fullbody 转换原始 H5；传入数据集目录启动后台微调 |
| `JUNIOR_FULLBODY.md` | 本使用说明 |
