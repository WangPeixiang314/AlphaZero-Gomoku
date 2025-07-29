import numpy as np
from numba import njit

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def do_move_nb(board, current_player, last_move, move, board_size):
    """执行走子的加速版本"""
    if move < 0 or move >= board_size * board_size:
        raise ValueError("Invalid move position")
        
    row = move // board_size
    col = move % board_size
    
    if board[row, col] != 0:
        raise ValueError("Position already occupied")
        
    board[row, col] = current_player
    last_move = move
    current_player = -current_player
    return board, current_player, last_move

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def game_end_nb(board, last_move, board_size):
    """检查游戏是否结束的加速版本"""
    if last_move == -1:
        return False, 0
        
    row = last_move // board_size
    col = last_move % board_size
    color = board[row, col]
    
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
        while (0 <= r < board_size and 
               0 <= c < board_size and 
               board[r, c] == color):
            count += 1
            r += dx
            c += dy
            
        # 反方向检查
        r, c = row - dx, col - dy
        while (0 <= r < board_size and 
               0 <= c < board_size and 
               board[r, c] == color):
            count += 1
            r -= dx
            c -= dy
            
        if count >= 5:
            return True, color
            
    # 检查是否平局
    non_zero_count = 0
    for i in range(board_size):
        for j in range(board_size):
            if board[i, j] != 0:
                non_zero_count += 1
    
    if non_zero_count == board_size * board_size:
        return True, 0  # 平局
        
    return False, 0

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def get_valid_moves_nb(board, board_size):
    """获取所有合法走子位置的加速版本"""
    valid_moves = []
    for i in range(board_size * board_size):
        row = i // board_size
        col = i % board_size
        if board[row, col] == 0:
            valid_moves.append(i)
    return valid_moves

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def get_nn_input_nb(board, current_player, board_size):
    """获取神经网络输入的加速版本"""
    # 3个通道: 黑子位置, 白子位置, 当前玩家颜色
    nn_input = np.zeros((3, board_size, board_size), dtype=np.float32)
    
    # 黑子位置 (1: 黑子, 0: 其他)
    for i in range(board_size):
        for j in range(board_size):
            if board[i, j] == 1:
                nn_input[0, i, j] = 1.0
    
    # 白子位置 (1: 白子, 0: 其他)
    for i in range(board_size):
        for j in range(board_size):
            if board[i, j] == -1:
                nn_input[1, i, j] = 1.0
    
    # 当前玩家颜色 (全1: 黑子, 全-1: 白子)
    for i in range(board_size):
        for j in range(board_size):
            nn_input[2, i, j] = current_player
    
    return nn_input

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def get_symmetries_nb(board, pi, board_size):
    """获取棋盘对称变换的加速版本"""
    # 实现完整的棋盘对称变换
    # 包括旋转和翻转的组合
    
    # 初始化结果列表
    symmetries = []
    
    # 重塑pi为棋盘形状
    pi_board = pi.reshape((board_size, board_size))
    
    # 生成8种对称变换
    # 0度旋转
    symmetries.append((board, pi))
    
    # 0度旋转 + 翻转
    board_copy = board.copy()
    pi_copy = pi_board.copy()
    flipped_board = flip_board(board_copy, board_size)
    flipped_pi = flip_board(pi_copy, board_size)
    symmetries.append((flipped_board, flipped_pi.flatten()))
    
    # 90度旋转
    board_copy = board.copy()
    pi_copy = pi_board.copy()
    rotated_board_90 = rotate_board(board_copy, 1, board_size)
    pi_copy = pi_board.copy()
    rotated_pi_90 = rotate_board(pi_copy, 1, board_size)
    symmetries.append((rotated_board_90, rotated_pi_90.flatten()))
    
    # 90度旋转 + 翻转
    board_copy = rotated_board_90.copy()
    pi_copy = rotated_pi_90.copy()
    flipped_board_90 = flip_board(board_copy, board_size)
    flipped_pi_90 = flip_board(pi_copy, board_size)
    symmetries.append((flipped_board_90, flipped_pi_90.flatten()))
    
    # 180度旋转
    board_copy = board.copy()
    pi_copy = pi_board.copy()
    rotated_board_180 = rotate_board(board_copy, 2, board_size)
    pi_copy = pi_board.copy()
    rotated_pi_180 = rotate_board(pi_copy, 2, board_size)
    symmetries.append((rotated_board_180, rotated_pi_180.flatten()))
    
    # 180度旋转 + 翻转
    board_copy = rotated_board_180.copy()
    pi_copy = rotated_pi_180.copy()
    flipped_board_180 = flip_board(board_copy, board_size)
    flipped_pi_180 = flip_board(pi_copy, board_size)
    symmetries.append((flipped_board_180, flipped_pi_180.flatten()))
    
    # 270度旋转
    board_copy = board.copy()
    pi_copy = pi_board.copy()
    rotated_board_270 = rotate_board(board_copy, 3, board_size)
    pi_copy = pi_board.copy()
    rotated_pi_270 = rotate_board(pi_copy, 3, board_size)
    symmetries.append((rotated_board_270, rotated_pi_270.flatten()))
    
    # 270度旋转 + 翻转
    board_copy = rotated_board_270.copy()
    pi_copy = rotated_pi_270.copy()
    flipped_board_270 = flip_board(board_copy, board_size)
    flipped_pi_270 = flip_board(pi_copy, board_size)
    symmetries.append((flipped_board_270, flipped_pi_270.flatten()))
    
    return symmetries

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def rotate_board(board, times, board_size):
    """旋转棋盘"""
    # 实现棋盘旋转的numba兼容版本
    # 直接在原数组上进行操作，避免数据拷贝
    for _ in range(times):
        # 创建临时数组存储旋转结果
        temp = np.zeros((board_size, board_size), dtype=board.dtype)
        for i in range(board_size):
            for j in range(board_size):
                temp[i, j] = board[board_size-1-j, i]
        # 将旋转结果复制回原数组
        for i in range(board_size):
            for j in range(board_size):
                board[i, j] = temp[i, j]
    return board

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def flip_board(board, board_size):
    """翻转棋盘"""
    # 实现棋盘翻转的numba兼容版本
    # 直接在原数组上进行操作，避免数据拷贝
    for i in range(board_size):
        for j in range(board_size // 2):
            board[i, j], board[i, board_size-1-j] = board[i, board_size-1-j], board[i, j]
    return board