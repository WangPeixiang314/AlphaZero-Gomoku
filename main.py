import torch
import numpy as np
import argparse
import os

from src.game.gomoku import GomokuState
from src.network.cnn import GomokuNet
from src.training.train import Trainer
from src.utils.config import Config
from src.display.game_display import GomokuDisplay

def main():
    parser = argparse.ArgumentParser(description='Train Gomoku AI with AlphaZero')
    parser.add_argument('--train', action='store_true', help='Start training')
    parser.add_argument('--display', action='store_true', help='Run self-play display')
    parser.add_argument('--model', type=str, help='Path to model file')
    parser.add_argument('--episodes', type=int, default=Config.SELF_PLAY_EPISODES, help='Number of episodes to train')
    
    args = parser.parse_args()
    
    if args.train:
        # 初始化训练器
        trainer = Trainer(
            model_path=args.model,
            board_size=Config.BOARD_SIZE,
            num_channels=Config.NUM_CHANNELS,
            num_layers=Config.NUM_LAYERS
        )
        
        # 开始训练
        trainer.learn(n_episodes=args.episodes, save_interval=Config.SAVE_INTERVAL, model_path=Config.MODEL_PATH)
        
    elif args.display:
        # 运行自对弈展示
        display = GomokuDisplay(model_path=args.model or Config.MODEL_PATH)
        display.run_self_play(delay=0.5)  # 每步延迟0.5秒
        
    else:
        print("Usage: python main.py --train [--model MODEL_PATH] [--episodes EPISODES]")
        print("       python main.py --display [--model MODEL_PATH]")

if __name__ == "__main__":
    main()