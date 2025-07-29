# AlphaZero 五子棋 AI

这是一个使用 AlphaZero 框架实现的五子棋 AI 项目。项目采用 CNN 神经网络和蒙特卡洛树搜索（MCTS）进行自我对弈训练。

## 项目结构

```
.
├── src/
│   ├── network/     # 神经网络模块
│   ├── mcts/        # 蒙特卡洛树搜索模块
│   ├── game/        # 游戏逻辑模块
│   ├── training/    # 训练模块
│   └── utils/       # 工具模块
├── main.py          # 主程序入口
├── requirements.txt # 项目依赖
└── README.md        # 项目说明
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练模型

```bash
python main.py --train
```

### 指定训练轮数

```bash
python main.py --train --episodes 2000
```

### 从已有模型继续训练

```bash
python main.py --train --model model.pth
```

## 运行自对弈展示

训练完成后，可以使用以下命令运行自对弈展示，观看AI与自己对弈：

```bash
python main.py --display
```

### 指定模型文件

```bash
python main.py --display --model model.pth
```

## 项目特点

1. 使用纯 numpy 实现游戏逻辑，便于 numba 加速
2. 基于 PyTorch 的 CNN 神经网络实现
3. 完整的 MCTS 实现，包含 UCB 选择和反向传播
4. 支持自我对弈数据收集和模型训练
5. 支持模型保存和加载