# AlphaSAGE Linux 部署

官方起点为 `517467a34909512a92d6e3139df54891957560de`。论文仓库为 `upstream`，项目自己的远程为 `origin`。挖掘使用 RGCN 编码器、GFlowNet 和官方快速开始的奖励参数。

## 环境

从 AlphaSAGE 仓库根目录在 Bash 中运行。使用 Linux x86_64、Python 3.11.14 和原版 `pdm.lock`。PDM 2.26.0 的 `locked` extra 固定安装器自己的依赖，避免与新版本的 HTTP 客户端不兼容。

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
uv python install 3.11.14 --no-bin
python="$(uv python find 3.11.14)"
pdm_local() { uv tool run --from 'pdm[locked]==2.26.0' --python "$python" pdm "$@"; }
pdm_local use -f "$python"
pdm_local lock --check
pdm_local sync --no-self
```

上游锁使用 PyTorch 2.4.0 CUDA 12.1、PyQLib 0.9.6、torchgfn 1.2.1 和 torch-geometric 2.6.1。下面命令应在能访问 NVIDIA 设备节点的服务器进程中运行。`CUDA_VISIBLE_DEVICES=0` 选物理卡 0，程序内用逻辑编号 0。

## 数据和短跑

两阶段都用 `Close[t+20] / Close[t] - 1`，因此读取 AlphaGen 的前复权 Tushare Qlib 快照。2018 年训练用 223 个特征日，2019 年验证用 224 个特征日。每段尾部剔除 20 个特征日，末条标签分别在 2018-12-28 和 2019-12-31 结束。自适应组合沿用上游 21 日滞后。短跑只输出验证结果。

```bash
export CUDA_VISIBLE_DEVICES=0
export ALPHASAGE_QLIB_DIR="$(realpath ../AlphaGen/data/tushare-csi300)"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/out/mpl"
for run in plan4smoke plan4smoke_repeat; do
  .venv/bin/python -u train_gfn.py --device cuda:0 --seed 0 --instrument csi300 \
    --train_start 2018-01-01 --train_end 2018-12-31 \
    --validation_start 2019-01-01 --validation_end 2019-12-31 \
    --pool_capacity 10 --log_freq 64 --update_freq 16 --n_episodes 64 \
    --encoder_type gnn --entropy_coef 0.01 --entropy_temperature 1.0 \
    --mask_dropout_prob 1.0 --ssl_weight 1.0 --nov_weight 0.3 \
    --weight_decay_type linear --final_weight_ratio 0.0 --output_dir "out/$run"
  .venv/bin/python -u run_adaptive_combination.py \
    --expressions_file "out/$run/pool_63.json" --instruments csi300 \
    --train_end_year 2018 --history_start 2018-01-01 --seed 0 --cuda 0 \
    --n_factors 3 --validation_only --output_dir "out/$run/adaptive"
done
```

训练输出优化器实际更新次数以及 `model_63.pt`、`pool_63.json`。组合读取由挖掘生成的本地公式池，输出 `predictions.pt` 和 `validation.json`，后者含 IC、Rank IC、有效日数和每天回归实际使用的因子数。若需要放宽阈值验证多因子路径，使用 `--threshold_ric=-1 --threshold_ricir=-1` 并指定独立输出目录。
