import numpy as np
import random


class QLearningMaze:
    def __init__(self, grid_size=3, goal_state=(2, 2), alpha=0.1, gamma=0.9, epsilon=0.1, episodes=100):
        self.grid_size = grid_size
        self.states = [(i, j) for i in range(grid_size) for j in range(grid_size)]
        self.actions = ['up', 'down', 'left', 'right']
        self.goal_state = goal_state
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.episodes = episodes
        # Initialize Q-table with zeros
        self.q_table = {state: {action: 0.0 for action in self.actions} for state in self.states}

    def get_next_state_and_reward(self, state, action):
        i, j = state

        if action == 'up':
            next_state = (i - 1, j) if i > 0 else state
        elif action == 'down':
            next_state = (i + 1, j) if i < self.grid_size - 1 else state
        elif action == 'left':
            next_state = (i, j - 1) if j > 0 else state
        elif action == 'right':
            next_state = (i, j + 1) if j < self.grid_size - 1 else state

        # Reward calculation
        if next_state == self.goal_state:
            reward = 100
        elif next_state == state:  # Hit a wall or boundary
            reward = -5
        else:
            reward = -1
        return next_state, reward

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.choice(self.actions)  # Explore
        else:
            q_values = self.q_table[state]
            max_q = max(q_values.values())
            return random.choice([action for action, q in q_values.items() if q == max_q])  # Exploit

    def train(self):
        for episode in range(self.episodes):
            state = (0, 0)  # Start at (0,0)
            while state != self.goal_state:
                action = self.choose_action(state)
                next_state, reward = self.get_next_state_and_reward(state, action)
                self.q_table[state][action] = self.q_table[state][action] + self.alpha * (
                        reward + self.gamma * max(self.q_table[next_state].values()) - self.q_table[state][action]
                )
                state = next_state

    def get_learned_path(self):
        state = (0, 0)
        path = [state]
        while state != self.goal_state:
            action = max(self.q_table[state], key=self.q_table[state].get)
            state, _ = self.get_next_state_and_reward(state, action)
            path.append(state)
        return path

    def print_q_table(self):
        print("Final Q-Table:")
        for state in self.q_table:
            print(f"State {state}: { {k: round(v, 2) for k, v in self.q_table[state].items()} }")


if __name__ == "__main__":
    # Create Q-Learning maze instance
    maze = QLearningMaze(grid_size=3, goal_state=(2, 2), alpha=0.1, gamma=0.9, epsilon=0.1, episodes=100)
    # Train the agent
    maze.train()
    # Print Q-table
    maze.print_q_table()
    # Print learned path
    print("\nLearned Path to Goal:", maze.get_learned_path())
