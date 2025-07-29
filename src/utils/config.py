class Config:
    # 神经网络配置
    BOARD_SIZE = 15
    NUM_CHANNELS = 256
    NUM_LAYERS = 10
    
    # MCTS配置
    C_PUCT = 1.0
    N_PLAYOUT = 1000
    
    # 训练配置
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE = 64
    
    # 自我对弈配置
    SELF_PLAY_EPISODES = 1000
    SAVE_INTERVAL = 100
    
    # 模型保存路径
    MODEL_PATH = "model/final_model.pth"