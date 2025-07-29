import numpy as np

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
        if move < 0 or move >= self.board_size * self.board_size:
            raise ValueError("Invalid move position")
            
        row = move // self.board_size
        col = move % self.board_size
        
        if self.board[row, col] != 0:
            raise ValueError("Position already occupied")
            
        self.board[row, col] = self.current_player
        self.last_move = move
        self.current_player = -self.current_player
        
    def game_end(self):
        """检查游戏是否结束"""
        if self.last_move == -1:
            return False, 0
            
        row = self.last_move // self.board_size
        col = self.last_move % self.board_size
        color = self.board[row, col]
        
        # 检查四个方向是否有五子连珠
        directions = [
            (0, 1),   # 水平
            (1, 0),   # 垂直
            (1, 1),   # 对角线
            (1, -1)   # 反对角线
        ]
        
        for dx, dy in directions:
            count = 1  # 包含当前子
            
            # 正方向检查
            r, c = row + dx, col + dy
            while (0 <= r < self.board_size and 
                   0 <= c < self.board_size and 
                   self.board[r, c] == color):
                count += 1
                r += dx
                c += dy
                
            # 反方向检查
            r, c = row - dx, col - dy
            while (0 <= r < self.board_size and 
                   0 <= c < self.board_size and 
                self.board[r, c] == color):
                count += 1
                r -= dx
                c -= dy
                
            if count >= 5:
                return True, color
                
        # 检查是否平局
        if np.count_nonzero(self.board) == self.board_size * self.board_size:
            return True, 0  # 平局
            
        return False, 0
    
    def get_valid_moves(self):
        """获取所有合法走子位置"""
        valid_moves = []
        for i in range(self.board_size * self.board_size):
            row = i // self.board_size
            col = i % self.board_size
            if self.board[row, col] == 0:
                valid_moves.append(i)
        return valid_moves
    
    def get_current_player(self):
        """获取当前玩家"""
        return self.current_player
    
    def get_nn_input(self):
        """获取神经网络输入"""
        # 3个通道: 黑子位置, 白子位置, 当前玩家颜色
        nn_input = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)
        
        # 黑子位置 (1: 黑子, 0: 其他)
        nn_input[0] = (self.board == 1).astype(np.float32)
        
        # 白子位置 (1: 白子, 0: 其他)
        nn_input[1] = (self.board == -1).astype(np.float32)
        
        # 当前玩家颜色 (全1: 黑子, 全-1: 白子)
        nn_input[2] = np.full((self.board_size, self.board_size), 
                             self.current_player, dtype=np.float32)
        
        return nn_input
    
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
        # 旋转和翻转棋盘以获得更多的训练样本
        syms = []
        
        # 原始棋盘
        board = self.board
        
        for i in range(1, 5):
            # 旋转
            rotated_board = np.rot90(board, i)
            rotated_pi = np.rot90(pi.reshape(self.board_size, self.board_size), i).flatten()
            
            # 添加旋转后的状态
            new_state = GomokuState(self.board_size)
            new_state.board = rotated_board
            new_state.current_player = self.current_player
            syms.append((new_state, rotated_pi))
            
            # 翻转
            flipped_board = np.fliplr(rotated_board)
            flipped_pi = np.fliplr(rotated_pi.reshape(self.board_size, self.board_size)).flatten()
            
            # 添加翻转后的状态
            new_state = GomokuState(self.board_size)
            new_state.board = flipped_board
            new_state.current_player = self.current_player
            syms.append((new_state, flipped_pi))
            
        return syms