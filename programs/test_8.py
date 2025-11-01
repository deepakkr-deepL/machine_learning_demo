import random

actions = ['up', 'down', 'left', 'right']
for i in range(10):
    print(random.uniform(0, 1), ' - ', random.choice(actions))
