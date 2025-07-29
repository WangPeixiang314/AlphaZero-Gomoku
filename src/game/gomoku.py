import numpy as np
from src.helper.gomoku_nb import do_move_nb, game_end_nb, get_valid_moves_nb, get_nn_input_nb, get_symmetries_nb

class GomokuState:
    def __init__(self, board_size=15):
        self.board_size = board_size
        # 使用 numpy 数组存储棋盘状态
        # 0: 空位, 1: 黑子, -1: 白子
        self.board = np.zeros((board_size, board_size), dtype=np.int8)
        self.current_player = 1  # 1 为黑子，-1 为白子
        self.last_move = -1  # 上一步走子位置
        
    def copy(self):
        """深拷贝游戏状态"""
        new_state = GomokuState(self.board_size)
        new_state.board = np.copy(self.board)
        new_state.current_player = self.current_player
        new_state.last_move = self.last_move
        return new_state
        
    def do_move(self, move):
        """执行走子"""
        self.board, self.current_player, self.last_move = do_move_nb(
            self.board, self.current_player, self.last_move, move, self.board_size
        )
        
    def game_end(self):
        """检查游戏是否结束"""
        return game_end_nb(self.board, self.last_move, self.board_size)
    
    def get_valid_moves(self):
        """获取所有合法走子位置"""
        return get_valid_moves_nb(self.board, self.board_size)
    
    def get_current_player(self):
        """获取当前玩家"""
        return self.current_player
    
    def get_nn_input(self):
        """获取神经网络输入"""
        return get_nn_input_nb(self.board, self.current_player, self.board_size)
    
    def display(self):
        """显示棋盘"""
        print("  " + " ".join([f"{i:2d}" for i in range(self.board_size)]))
        for i in range(self.board_size):
            print(f"{i:2d}", end=" ")
            for j in range(self.board_size):
                if self.board[i, j] == 1:
                    print("●", end=" ")
                elif self.board[i, j] == -1:
                    print("○", end=" ")
                else:
                    print("+", end=" ")
            print()
        print()
        
    def get_symmetries(self, pi):
        """获取棋盘对称变换"""
        return get_symmetries_nb(self.board, pi, self.board_size)