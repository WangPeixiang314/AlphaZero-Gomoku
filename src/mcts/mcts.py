import math

import numpy as np
from src.helper.mcts_nb import expanded_nb, value_nb, ucb_score_nb, select_nb, backup_nb

class MCTSNode:
    def __init__(self, state, parent=None, prior=0.0):
        self.state = state  # 游戏状态
        self.parent = parent  # 父节点
        self.children = {}  # 子节点字典 {action: node}
        self.visit_count = 0  # 访问次数
        self.value_sum = 0.0  # 价值总和
        self.prior = prior  # 先验概率
        
    def expanded(self):
        """检查节点是否已扩展"""
        return expanded_nb(len(self.children))
    
    def value(self):
        """计算节点的平均价值"""
        return value_nb(self.value_sum, self.visit_count)
    
    def ucb_score(self, parent_visit_count, c_puct=1.0):
        """计算UCB分数"""
        return ucb_score_nb(self.value_sum, self.visit_count, parent_visit_count, self.prior, c_puct)
    
    def select(self, c_puct=1.0):
        """选择UCB分数最高的子节点"""
        # 准备数据用于numba加速函数
        children_visit_counts = []
        children_value_sums = []
        children_priors = []
        
        for action, child in self.children.items():
            children_visit_counts.append(child.visit_count)
            children_value_sums.append(child.value_sum)
            children_priors.append(child.prior)
        
        best_action, best_child = select_nb(
            np.array(children_visit_counts), 
            np.array(children_value_sums), 
            np.array(children_priors), 
            self.visit_count, 
            c_puct
        )
        
        # 将索引转换回实际的动作和子节点
        if best_action == -1:
            return -1, None
        
        actions = list(self.children.keys())
        return actions[best_action], list(self.children.values())[best_child]
    
    def expand(self, action_probs):
        """扩展节点"""
        for action, prob in action_probs:
            if action not in self.children:
                # 创建新状态
                new_state = self.state.copy()
                new_state.do_move(action)
                # 创建子节点
                self.children[action] = MCTSNode(new_state, self, prob)
    
    def backup(self, value):
        """反向传播"""
        self.visit_count, self.value_sum = backup_nb(self.visit_count, self.value_sum, value)
        
        if self.parent:
            # 价值反转传递
            self.parent.backup(-value)

class MCTS:
    def __init__(self, policy_value_fn, c_puct=1.0, n_playout=400):
        self.policy_value_fn = policy_value_fn  # 策略价值函数
        self.c_puct = c_puct  # 探索参数
        self.n_playout = n_playout  # 模拟次数
        self.root = MCTSNode(None)  # 根节点
        
    def _playout(self, state):
        """一次模拟"""
        node = self.root
        
        # 选择阶段
        while node.expanded():
            action, node = node.select(self.c_puct)
            state.do_move(action)
            
        # 扩展阶段
        action_probs, leaf_value = self.policy_value_fn(state)
        end, winner = state.game_end()
        
        if not end:
            node.expand(action_probs)
        else:
            # 游戏结束时直接使用真实结果
            if winner == -1:  # 平局
                leaf_value = 0.0
            else:
                leaf_value = 1.0 if winner == state.get_current_player() else -1.0
                
        # 反向传播阶段
        node.backup(-leaf_value)
        
    def get_move_probs(self, state, temp=1e-3):
        """获取动作概率"""
        # 重置根节点
        self.root = MCTSNode(state.copy())
        
        # 多次模拟
        for n in range(self.n_playout):
            state_copy = state.copy()
            self._playout(state_copy)
            
        # 计算动作概率
        act_visits = [(act, node.visit_count) for act, node in self.root.children.items()]
        if not act_visits:
            return [], []
        acts, visits = zip(*act_visits)
        act_probs = softmax(1.0/temp * np.log(np.array(visits) + 1e-10))
        
        return acts, act_probs
    
    def update_with_move(self, last_move):
        """根据实际走子更新根节点"""
        if last_move in self.root.children:
            self.root = self.root.children[last_move]
            self.root.parent = None
        else:
            self.root = MCTSNode(None)
            
from src.helper.mcts_nb import softmax_nb

def softmax(x):
    """Softmax函数"""
    return softmax_nb(x)