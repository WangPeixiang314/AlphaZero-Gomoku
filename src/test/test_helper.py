import unittest
import numpy as np
import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, project_root)

# 尝试多种导入方式
try:
    # 通过模块方式运行时的导入
    from src.helper.gomoku_nb import do_move_nb, game_end_nb, get_valid_moves_nb, get_nn_input_nb, get_symmetries_nb, rotate_board, flip_board
    from src.helper.mcts_nb import expanded_nb, value_nb, ucb_score_nb, select_nb, backup_nb, softmax_nb
except ImportError:
    # 直接运行时的导入
    sys.path.insert(0, os.path.join(project_root, '..'))
    from src.helper.gomoku_nb import do_move_nb, game_end_nb, get_valid_moves_nb, get_nn_input_nb, get_symmetries_nb, rotate_board, flip_board
    from src.helper.mcts_nb import expanded_nb, value_nb, ucb_score_nb, select_nb, backup_nb, softmax_nb

class TestHelperFunctions(unittest.TestCase):
    
    def test_do_move_nb(self):
        board = np.zeros((15, 15), dtype=np.int8)
        current_player = 1
        last_move = -1
        move = 7
        board_size = 15
        
        new_board, new_player, new_last_move = do_move_nb(board, current_player, last_move, move, board_size)
        self.assertEqual(new_board[0, 7], 1)
        self.assertEqual(new_player, -1)
        self.assertEqual(new_last_move, 7)
        
    def test_do_move_nb_invalid_position(self):
        board = np.zeros((15, 15), dtype=np.int8)
        current_player = 1
        last_move = -1
        move = -1  # 无效位置
        board_size = 15
        
        with self.assertRaises(ValueError):
            do_move_nb(board, current_player, last_move, move, board_size)
            
    def test_do_move_nb_occupied_position(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0] = 1  # 占据位置
        current_player = 1
        last_move = -1
        move = 0  # 已占据位置
        board_size = 15
        
        with self.assertRaises(ValueError):
            do_move_nb(board, current_player, last_move, move, board_size)
    
    def test_game_end_nb(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0:5] = 1  # 五子连珠
        last_move = 4
        board_size = 15
        
        is_end, winner = game_end_nb(board, last_move, board_size)
        self.assertTrue(is_end)
        self.assertEqual(winner, 1)
        
    def test_game_end_nb_vertical(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0:5, 0] = 1  # 垂直五子连珠
        last_move = 4*15
        board_size = 15
        
        is_end, winner = game_end_nb(board, last_move, board_size)
        self.assertTrue(is_end)
        self.assertEqual(winner, 1)
        
    def test_game_end_nb_diagonal(self):
        board = np.zeros((15, 15), dtype=np.int8)
        for i in range(5):
            board[i, i] = 1  # 对角线五子连珠
        last_move = 4*15+4
        board_size = 15
        
        is_end, winner = game_end_nb(board, last_move, board_size)
        self.assertTrue(is_end)
        self.assertEqual(winner, 1)
        
    def test_game_end_nb_draw(self):
        board = np.ones((3, 3), dtype=np.int8)
        board[0, 0] = -1
        board[1, 1] = -1
        board[2, 2] = -1
        # 填满棋盘但没有五子连珠
        board[0, 1] = 1
        board[0, 2] = -1
        board[1, 0] = -1
        board[1, 2] = 1
        board[2, 0] = 1
        board[2, 1] = -1
        last_move = 8
        board_size = 3
        
        is_end, winner = game_end_nb(board, last_move, board_size)
        self.assertTrue(is_end)
        self.assertEqual(winner, 0)  # 平局
    
    def test_get_valid_moves_nb(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0] = 1  # 占据一个位置
        board_size = 15
        
        valid_moves = get_valid_moves_nb(board, board_size)
        self.assertEqual(len(valid_moves), 15*15 - 1)
        self.assertNotIn(0, valid_moves)
        
    def test_get_valid_moves_nb_full(self):
        board = np.ones((3, 3), dtype=np.int8)  # 棋盘已满
        board_size = 3
        
        valid_moves = get_valid_moves_nb(board, board_size)
        self.assertEqual(len(valid_moves), 0)
    
    def test_get_nn_input_nb(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0] = 1   # 黑子
        board[0, 1] = -1  # 白子
        current_player = 1
        board_size = 15
        
        nn_input = get_nn_input_nb(board, current_player, board_size)
        self.assertEqual(nn_input.shape, (3, 15, 15))
        self.assertEqual(nn_input[0, 0, 0], 1.0)   # 黑子位置
        self.assertEqual(nn_input[1, 0, 1], 1.0)   # 白子位置
        self.assertEqual(nn_input[2, 0, 0], 1.0)   # 当前玩家颜色
        
    def test_get_nn_input_nb_white_player(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0] = 1   # 黑子
        board[0, 1] = -1  # 白子
        current_player = -1
        board_size = 15
        
        nn_input = get_nn_input_nb(board, current_player, board_size)
        self.assertEqual(nn_input.shape, (3, 15, 15))
        self.assertEqual(nn_input[0, 0, 0], 1.0)   # 黑子位置
        self.assertEqual(nn_input[1, 0, 1], 1.0)   # 白子位置
        self.assertEqual(nn_input[2, 0, 0], -1.0)  # 当前玩家颜色
    
    def test_get_symmetries_nb(self):
        board = np.zeros((3, 3), dtype=np.int8)
        board[0, 0] = 1
        pi = np.zeros(9, dtype=np.float32)
        pi[0] = 1.0
        board_size = 3
        
        symmetries = get_symmetries_nb(board, pi, board_size)
        self.assertEqual(len(symmetries), 8)  # 8种对称变换
        
    def test_rotate_board(self):
        board = np.zeros((3, 3), dtype=np.int8)
        board[0, 0] = 1
        board_size = 3
        
        # 90度旋转
        rotated = rotate_board(board.copy(), 1, board_size)
        self.assertEqual(rotated[0, 2], 1)
        
        # 180度旋转
        rotated = rotate_board(board.copy(), 2, board_size)
        self.assertEqual(rotated[2, 2], 1)
        
        # 270度旋转
        rotated = rotate_board(board.copy(), 3, board_size)
        self.assertEqual(rotated[2, 0], 1)
        
    def test_flip_board(self):
        board = np.zeros((3, 3), dtype=np.int8)
        board[0, 0] = 1
        board_size = 3
        
        flipped = flip_board(board.copy(), board_size)
        self.assertEqual(flipped[0, 2], 1)
    
    def test_expanded_nb(self):
        self.assertFalse(expanded_nb(0))
        self.assertTrue(expanded_nb(1))
    
    def test_value_nb(self):
        self.assertEqual(value_nb(0, 0), 0.0)
        self.assertEqual(value_nb(10, 5), 2.0)
    
    def test_ucb_score_nb(self):
        score = ucb_score_nb(1.0, 2, 10, 0.5, 1.0)
        self.assertGreater(score, 0)
        
    def test_ucb_score_nb_zero_visits(self):
        score = ucb_score_nb(0.0, 0, 10, 0.5, 1.0)
        self.assertGreater(score, 0)
    
    def test_select_nb(self):
        children_visit_counts = np.array([1, 2, 3])
        children_value_sums = np.array([1.0, 2.0, 3.0])
        children_priors = np.array([0.3, 0.3, 0.4])
        visit_count = 10
        c_puct = 1.0
        
        action, child = select_nb(children_visit_counts, children_value_sums, children_priors, visit_count, c_puct)
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, 3)
        
    def test_select_nb_empty(self):
        children_visit_counts = np.array([])
        children_value_sums = np.array([])
        children_priors = np.array([])
        visit_count = 10
        c_puct = 1.0
        
        action, child = select_nb(children_visit_counts, children_value_sums, children_priors, visit_count, c_puct)
        self.assertEqual(action, -1)
        self.assertEqual(child, -1)
    
    def test_backup_nb(self):
        visit_count, value_sum = backup_nb(5, 10.0, 2.0)
        self.assertEqual(visit_count, 6)
        self.assertEqual(value_sum, 12.0)
    
    def test_softmax_nb(self):
        x = np.array([1.0, 2.0, 3.0])
        result = softmax_nb(x)
        self.assertAlmostEqual(np.sum(result), 1.0)
        self.assertGreater(result[2], result[1])
        self.assertGreater(result[1], result[0])
        
    def test_softmax_nb_equal_values(self):
        x = np.array([1.0, 1.0, 1.0])
        result = softmax_nb(x)
        self.assertAlmostEqual(np.sum(result), 1.0)
        self.assertAlmostEqual(result[0], 1/3)
        self.assertAlmostEqual(result[1], 1/3)
        self.assertAlmostEqual(result[2], 1/3)

if __name__ == '__main__':
    unittest.main()