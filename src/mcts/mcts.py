import numpy as np
import math
import copy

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
        return len(self.children) > 0
    
    def value(self):
        """计算节点的平均价值"""
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count
    
    def ucb_score(self, parent_visit_count, c_puct=1.0):
        """计算UCB分数"""
        # Q值
        q_value = self.value()
        # U值
        u_value = c_puct * self.prior * math.sqrt(parent_visit_count) / (1 + self.visit_count)
        return q_value + u_value
    
    def select(self, c_puct=1.0):
        """选择UCB分数最高的子节点"""
        best_score = -float('inf')
        best_action = -1
        best_child = None
        
        for action, child in self.children.items():
            score = child.ucb_score(self.visit_count, c_puct)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
                
        return best_action, best_child
    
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
        self.visit_count += 1
        self.value_sum += value
        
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
            
def softmax(x):
    """Softmax函数"""
    probs = np.exp(x - np.max(x))
    probs /= np.sum(probs)
    return probs