class Config:
    # 神经网络配置
    BOARD_SIZE = 15
    NUM_CHANNELS = 256
    NUM_LAYERS = 10
    
    # MCTS配置
    C_PUCT = 1.0
    N_PLAYOUT = 1000
    
    # 训练配置
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE = 4096
    
    # 优化器配置
    OPTIMIZER = "Adam"
    
    # 训练过程配置
    NUM_EPISODES = 2000
    SAVE_INTERVAL = 50
    
    # 自我对弈配置
    SELF_PLAY_EPISODES = 2000
    MCTS_PLAYOUT = 1000
    
    # 模型配置
    MODEL_DIR = "model"
    BEST_MODEL_PATH = "model/best_model.pth"
    FINAL_MODEL_PATH = "model/final_model.pth"