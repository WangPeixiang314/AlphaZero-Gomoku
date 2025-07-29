import torch
import numpy as np
import argparse
import os

from src.game.gomoku import GomokuState
from src.network.cnn import GomokuNet
from src.training.train import Trainer
from src.utils.config import Config

def main():
    parser = argparse.ArgumentParser(description='Train Gomoku AI with AlphaZero')
    parser.add_argument('--train', action='store_true', help='Start training')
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
        
    else:
        print("Usage: python main.py --train [--model MODEL_PATH] [--episodes EPISODES]")

if __name__ == "__main__":
    main()