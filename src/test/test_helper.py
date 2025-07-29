import unittest
import numpy as np
from src.helper.gomoku_nb import do_move_nb, game_end_nb, get_valid_moves_nb, get_nn_input_nb, get_symmetries_nb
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
    
    def test_game_end_nb(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0:5] = 1  # 五子连珠
        last_move = 4
        board_size = 15
        
        is_end, winner = game_end_nb(board, last_move, board_size)
        self.assertTrue(is_end)
        self.assertEqual(winner, 1)
    
    def test_get_valid_moves_nb(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[0, 0] = 1  # 占据一个位置
        board_size = 15
        
        valid_moves = get_valid_moves_nb(board, board_size)
        self.assertEqual(len(valid_moves), 15*15 - 1)
        self.assertNotIn(0, valid_moves)
    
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
    
    def test_expanded_nb(self):
        self.assertFalse(expanded_nb(0))
        self.assertTrue(expanded_nb(1))
    
    def test_value_nb(self):
        self.assertEqual(value_nb(0, 0), 0.0)
        self.assertEqual(value_nb(10, 5), 2.0)
    
    def test_ucb_score_nb(self):
        score = ucb_score_nb(1.0, 2, 10, 0.5, 1.0)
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

if __name__ == '__main__':
    unittest.main()