import numpy as np
import pickle
import os
import time
from collections import deque

from src.game.gomoku import GomokuState
from src.mcts.mcts import MCTS

class SelfPlay:
    def __init__(self, policy_value_fn, c_puct=1.0, n_playout=400, board_size=15):
        self.policy_value_fn = policy_value_fn
        self.c_puct = c_puct
        self.n_playout = n_playout
        self.board_size = board_size
        
    def execute_episode(self):
        """执行一局自我对弈"""
        states, mcts_probs, current_players = [], [], []
        state = GomokuState(self.board_size)
        mcts = MCTS(self.policy_value_fn, self.c_puct, self.n_playout)
        
        while True:
            # 获取动作概率
            move_probs, act_probs = mcts.get_move_probs(state)
            
            # 转换为完整棋盘大小的概率分布
            full_probs = np.zeros(self.board_size * self.board_size, dtype=np.float32)
            for i, move in enumerate(move_probs):
                full_probs[move] = act_probs[i]
            
            # 添加数据
            states.append(state.get_nn_input())
            mcts_probs.append(full_probs)
            current_players.append(state.get_current_player())
            
            # 选择动作
            action = np.random.choice(move_probs, p=0.75*act_probs + 
                                      0.25*np.random.dirichlet(0.3*np.ones(len(act_probs))))
            
            # 执行动作
            state.do_move(action)
            
            # 更新MCTS
            mcts.update_with_move(action)
            
            # 检查游戏结束
            end, winner = state.game_end()
            if end:
                # 计算奖励
                rewards = []
                for p in current_players:
                    if winner == 0:  # 平局
                        rewards.append(0)
                    elif p == winner:
                        rewards.append(1)
                    else:
                        rewards.append(-1)
                        
                return states, mcts_probs, rewards
                
    def collect_selfplay_data(self, n_episodes=1):
        """收集自我对弈数据"""
        states, probs, rewards = [], [], []
        
        for i in range(n_episodes):
            s, p, r = self.execute_episode()
            states.extend(s)
            probs.extend(p)
            rewards.extend(r)
            print(f"Episode {i+1}/{n_episodes} finished")
            
        return states, probs, rewards