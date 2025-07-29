import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import pickle
import time

from src.network.cnn import GomokuNet
from src.training.self_play import SelfPlay
from src.utils.logger import Logger

class Trainer:
    def __init__(self, model_path=None, board_size=15, num_channels=256, num_layers=10):
        self.board_size = board_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 初始化日志器
        self.logger = Logger()
        
        # 创建model文件夹
        self.model_dir = "model"
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        
        # 初始化网络
        if model_path and os.path.exists(model_path):
            self.net = torch.load(model_path, map_location=self.device)
            self.logger.info(f"Loaded model from {model_path}")
        else:
            self.net = GomokuNet(board_size, num_channels, num_layers)
            self.logger.info("Initialized new model")
            
        self.net.to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(self.net.parameters(), lr=0.001, weight_decay=1e-4)
        
        # 最佳损失跟踪
        self.best_loss = float('inf')
        
    def policy_value_fn(self, state):
        """策略价值函数"""
        # 准备输入
        nn_input = torch.tensor(state.get_nn_input(), dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # 前向传播
        with torch.no_grad():
            policy, value = self.net(nn_input)
            
        # 转换为numpy
        policy = torch.exp(policy).cpu().numpy()[0]
        value = value.cpu().numpy()[0][0]
        
        # 过滤合法动作
        valid_moves = state.get_valid_moves()
        action_probs = []
        
        for move in valid_moves:
            action_probs.append((move, policy[move]))
            
        return action_probs, value
    
    def train_step(self, states, probs, rewards, batch_size=64):
        """训练一步"""
        # 转换为tensor
        states_array = np.array(states)
        probs_array = np.array(probs)
        rewards_array = np.array(rewards)
        
        states_tensor = torch.tensor(states_array, dtype=torch.float32).to(self.device)
        probs_tensor = torch.tensor(probs_array, dtype=torch.float32).to(self.device)
        rewards_tensor = torch.tensor(rewards_array, dtype=torch.float32).to(self.device)
        
        # 创建数据集
        dataset = TensorDataset(states_tensor, probs_tensor, rewards_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        total_loss = 0
        total_batches = 0
        
        for batch_states, batch_probs, batch_rewards in dataloader:
            # 前向传播
            pred_probs, pred_values = self.net(batch_states)
            
            # 计算损失
            policy_loss = -torch.sum(batch_probs * pred_probs) / batch_probs.size(0)
            value_loss = torch.mean((batch_rewards - pred_values.squeeze()) ** 2)
            loss = policy_loss + value_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            total_batches += 1
            
        return total_loss / total_batches
    
    def learn(self, n_episodes=1000, save_interval=50):
        """学习过程"""
        self_play = SelfPlay(self.policy_value_fn, n_playout=400)
        
        for i in range(n_episodes):
            episode_start_time = time.time()
            
            # 收集自我对弈数据
            collect_start_time = time.time()
            states, probs, rewards = self_play.collect_selfplay_data(n_episodes=1)
            collect_time = time.time() - collect_start_time
            
            # 训练
            train_start_time = time.time()
            loss = self.train_step(states, probs, rewards)
            train_time = time.time() - train_start_time
            
            episode_time = time.time() - episode_start_time
            
            # 记录训练信息
            self.logger.info(f"Episode {i+1}/{n_episodes}, Loss: {loss:.4f}, "
                           f"Collect time: {collect_time:.2f}s, Train time: {train_time:.2f}s, "
                           f"Total time: {episode_time:.2f}s")
            
            # 保存最优模型
            if loss < self.best_loss:
                self.best_loss = loss
                best_model_path = os.path.join(self.model_dir, "best_model.pth")
                torch.save(self.net, best_model_path)
                self.logger.info(f"Best model saved to {best_model_path} with loss {loss:.4f}")
            
            # 定期保存模型（每50代）
            if (i + 1) % save_interval == 0:
                model_path = os.path.join(self.model_dir, f"model_{i+1}.pth")
                torch.save(self.net, model_path)
                self.logger.info(f"Model saved to {model_path}")
                
        # 最终保存
        final_model_path = os.path.join(self.model_dir, "final_model.pth")
        torch.save(self.net, final_model_path)
        self.logger.info(f"Final model saved to {final_model_path}")