states = [(i, j) for i in range(3) for j in range(3)]
actions = ['up', 'down', 'left', 'right']

q_table = {state: {action: 0.0 for action in actions} for state in states}
print(q_table)


def get_value():
    values = []
    for i in range(3):
        for j in range(3):
            values.append((i, j))
    return values


#print(get_value())
