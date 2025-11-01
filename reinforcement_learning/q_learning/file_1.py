import random

# Maze environment setup
grid_size = 3
states = [(i, j) for i in range(grid_size) for j in range(grid_size)]
actions = ['up', 'down', 'left', 'right']
goal_state = (2, 2)

# Initialize Q-table with zeros
q_table = {state: {action: 0.0 for action in actions} for state in states}

# Parameters
alpha = 0.1  # Learning rate
gamma = 0.9  # Discount factor
epsilon = 0.1  # Exploration rate
episodes = 100


# Function to get next state and reward
def get_next_state_and_reward(state, action):
    i, j = state
    if action == 'up':
        next_state = (i - 1, j) if i > 0 else state
    elif action == 'down':
        next_state = (i + 1, j) if i < grid_size - 1 else state
    elif action == 'left':
        next_state = (i, j - 1) if j > 0 else state
    elif action == 'right':
        next_state = (i, j + 1) if j < grid_size - 1 else state

    # Reward calculation
    if next_state == goal_state:
        reward = 100
    elif next_state == state:  # Hit a wall or boundary
        reward = -5
    else:
        reward = -1
    return next_state, reward


# Epsilon-greedy action selection
def choose_action(state):
    if random.uniform(0, 1) < epsilon:
        return random.choice(actions)  # Explore
    else:
        q_values = q_table[state]
        max_q = max(q_values.values())
        return random.choice([action for action, q in q_values.items() if q == max_q])  # Exploit


# Q-Learning Algorithm
for episode in range(episodes):
    state = (0, 0)  # Start at (0,0)
    while state != goal_state:
        # Choose action
        action = choose_action(state)
        # Get next state and reward
        next_state, reward = get_next_state_and_reward(state, action)
        # Update Q-value
        q_table[state][action] = q_table[state][action] + alpha * (
                reward + gamma * max(q_table[next_state].values()) - q_table[state][action]
        )
        # Move to next state
        state = next_state

# Print final Q-table (rounded for readability)
print("Final Q-Table:")
for state in q_table:
    print(f"State {state}: { {k: round(v, 2) for k, v in q_table[state].items()} }")

# Test the learned policy
state = (0, 0)
path = [state]
while state != goal_state:
    action = max(q_table[state], key=q_table[state].get)
    state, _ = get_next_state_and_reward(state, action)
    path.append(state)
print("\nLearned Path to Goal:", path)
