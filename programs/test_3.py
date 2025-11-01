import numpy as np
import random

# States: 0-5 (5 is the goal)
states = [0, 1, 2, 3, 4, 5]
actions = [0, 1]  # 0 = left, 1 = right

def next_state(state, action):
    if action == 1 and state < 5:
        return state + 1
    elif action == 0 and state > 0:
        return state - 1
    else:
        return state

def reward(state):
    return 10 if state == 5 else -1

Q = np.zeros((len(states), len(actions)))
alpha = 0.1     # learning rate
gamma = 0.6     # discount factor
epsilon = 0.1   # exploration rate

for episode in range(1000):
    state = 0
    done = False
    while not done:
        if random.uniform(0, 1) < epsilon:
            action = random.choice(actions)
        else:
            action = np.argmax(Q[state])
        next_s = next_state(state, action)
        r = reward(next_s)
        old_value = Q[state, action]
        next_max = np.max(Q[next_s])
        new_value = old_value + alpha * (r + gamma * next_max - old_value)
        Q[state, action] = new_value
        state = next_s
        if state == 5:
            done = True

print(Q)  # Learned Q-table
