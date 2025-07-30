import numpy as np
from numba import njit
import math

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def expanded_nb(children_len):
    """检查节点是否已扩展的加速版本"""
    return children_len > 0

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def value_nb(value_sum, visit_count):
    """计算节点的平均价值的加速版本"""
    if visit_count == 0:
        return 0.0
    return value_sum / visit_count

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def ucb_score_nb(value_sum, visit_count, parent_visit_count, prior, c_puct=1.0):
    """计算UCB分数的加速版本"""
    # Q值
    q_value = value_nb(value_sum, visit_count)
    # U值
    u_value = c_puct * prior * math.sqrt(parent_visit_count) / (1 + visit_count)
    return q_value + u_value

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def select_nb(children_visit_counts, children_value_sums, children_priors, visit_count, c_puct=1.0):
    """选择UCB分数最高的子节点的加速版本"""
    best_score = -np.inf
    best_action = -1
    best_child = -1
    
    for i in range(len(children_visit_counts)):
        score = ucb_score_nb(children_value_sums[i], children_visit_counts[i], 
                            visit_count, children_priors[i], c_puct)
        if score > best_score:
            best_score = score
            best_action = i
            best_child = i
            
    return best_action, best_child

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def backup_nb(visit_count, value_sum, value):
    """反向传播的加速版本"""
    visit_count += 1
    value_sum += value
    return visit_count, value_sum

@njit(fastmath=True, cache=True, inline='always', looplift=True, error_model='numpy')
def softmax_nb(x):
    """Softmax函数的加速版本"""
    # 找到最大值
    max_val = x[0]
    for i in range(1, len(x)):
        if x[i] > max_val:
            max_val = x[i]
    
    # 计算指数并同时求和，减少循环次数
    exp_x = np.zeros_like(x)
    sum_exp = 0.0
    for i in range(len(x)):
        exp_x[i] = math.exp(x[i] - max_val)
        sum_exp += exp_x[i]
    
    # 归一化
    if sum_exp > 0:
        for i in range(len(x)):
            exp_x[i] /= sum_exp
    
    return exp_x

# 以下函数由于涉及到复杂的对象操作和递归调用，不适合用numba加速
# _playout_nb, get_move_probs_nb, update_with_move_nb
# 这些函数的加速需要更复杂的实现，可能需要重构代码结构