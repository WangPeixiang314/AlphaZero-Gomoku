import numpy as np
from numba import njit

@njit(fastmath=True, cache=True)
def calculate_rewards_nb(current_players, winner):
    """使用Numba优化的奖励计算函数"""
    rewards = np.zeros(len(current_players), dtype=np.float32)
    for i in range(len(current_players)):
        p = current_players[i]
        if winner == 0:  # 平局
            rewards[i] = 0
        elif p == winner:
            rewards[i] = 1
        else:
            rewards[i] = -1
    return rewards

@njit(fastmath=True, cache=True)
def extend_data_nb(states, probs, rewards, new_states, new_probs, new_rewards):
    """使用Numba优化的数据扩展函数"""
    # 计算新数组的大小
    total_states = len(states) + len(new_states)
    total_probs = len(probs) + len(new_probs)
    total_rewards = len(rewards) + len(new_rewards)
    
    # 创建新的数组
    extended_states = [states[i] for i in range(len(states))] + [new_states[i] for i in range(len(new_states))]
    extended_probs = [probs[i] for i in range(len(probs))] + [new_probs[i] for i in range(len(new_probs))]
    extended_rewards = [rewards[i] for i in range(len(rewards))] + [new_rewards[i] for i in range(len(new_rewards))]
    
    return extended_states, extended_probs, extended_rewards