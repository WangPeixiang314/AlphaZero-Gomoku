import os
import sys
import time

import numpy as np
import pygame
import torch

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.game.gomoku import GomokuState
from src.mcts.mcts import MCTS


class GomokuDisplay:
    def __init__(self, model_path="model.pth", board_size=15, cell_size=40):
        self.board_size = board_size
        self.cell_size = cell_size
        self.width = board_size * cell_size
        self.height = board_size * cell_size
        
        # 初始化pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Gomoku AI Self-Play Display")
        self.clock = pygame.time.Clock()
        
        # 颜色定义
        self.BLACK = (0, 0, 0)
        self.WHITE = (255, 255, 255)
        self.GRID_COLOR = (0, 0, 0)
        self.BOARD_COLOR = (220, 179, 92)
        
        # 加载模型
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if os.path.exists(model_path):
            # 为了解决PyTorch 2.6的安全机制问题，设置weights_only=False
            self.net = torch.load(model_path, map_location=self.device, weights_only=False)
            self.net.eval()
            print(f"Model loaded from {model_path}")
        else:
            print("Model file not found. Please train a model first.")
            sys.exit(1)
        
        # 初始化游戏状态
        self.state = GomokuState(board_size)
        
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
    
    def draw_board(self):
        """绘制棋盘"""
        # 绘制背景
        self.screen.fill(self.BOARD_COLOR)
        
        # 绘制网格线
        for i in range(self.board_size):
            # 垂直线
            pygame.draw.line(self.screen, self.GRID_COLOR, 
                           (i * self.cell_size, 0), 
                           (i * self.cell_size, self.height - 1), 1)
            # 水平线
            pygame.draw.line(self.screen, self.GRID_COLOR,
                           (0, i * self.cell_size),
                           (self.width - 1, i * self.cell_size), 1)
        
        # 绘制棋子
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.state.board[i, j] == 1:  # 黑子
                    pygame.draw.circle(self.screen, self.BLACK,
                                     (j * self.cell_size + self.cell_size // 2,
                                      i * self.cell_size + self.cell_size // 2),
                                     self.cell_size // 2 - 2)
                elif self.state.board[i, j] == -1:  # 白子
                    pygame.draw.circle(self.screen, self.WHITE,
                                     (j * self.cell_size + self.cell_size // 2,
                                      i * self.cell_size + self.cell_size // 2),
                                     self.cell_size // 2 - 2)
                    pygame.draw.circle(self.screen, self.BLACK,
                                     (j * self.cell_size + self.cell_size // 2,
                                      i * self.cell_size + self.cell_size // 2),
                                     self.cell_size // 2 - 2, 1)
        
        pygame.display.flip()
    
    def run_self_play(self, n_playout=400, delay=0.5):
        """运行自对弈展示"""
        mcts = MCTS(self.policy_value_fn, n_playout=n_playout)
        
        # 游戏主循环
        running = True
        game_over = False
        
        while running:
            # 处理事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            
            # 如果游戏未结束，继续下棋
            if not game_over:
                # 获取动作概率
                move_probs, act_probs = mcts.get_move_probs(self.state)
                
                # 选择动作
                if len(move_probs) > 0:
                    # 根据概率选择动作
                    action = np.random.choice(move_probs, p=act_probs)
                    
                    # 执行动作
                    self.state.do_move(action)
                    
                    # 更新MCTS
                    mcts.update_with_move(action)
                    
                    # 检查游戏结束
                    end, winner = self.state.game_end()
                    if end:
                        game_over = True
                        if winner == 0:
                            print("Game Over: Draw")
                        elif winner == 1:
                            print("Game Over: Black wins")
                        else:
                            print("Game Over: White wins")
                else:
                    # 没有合法动作，游戏结束
                    game_over = True
                    print("Game Over: No valid moves")
                
                # 绘制棋盘
                self.draw_board()
                
                # 延迟
                time.sleep(delay)
            
            # 控制帧率
            self.clock.tick(60)
        
        pygame.quit()


def main():
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = "model.pth"
    
    display = GomokuDisplay(model_path)
    display.run_self_play(delay=0.5)  # 每步延迟0.5秒


if __name__ == "__main__":
    main()