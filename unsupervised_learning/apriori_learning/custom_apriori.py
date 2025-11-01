from itertools import combinations


def apriori(transactions, min_support, min_confidence):
    items = set()
    for trans in transactions:
        for item in trans:
            items.add(item)

    items = sorted(list(items))

    frequent_itemsets = []
    itemset_counts = {}

    for item in items:
        count = sum(1 for trans in transactions if item in trans)
        support = count / len(transactions)
        if support >= min_support:
            frequent_itemsets.append({item})
            itemset_counts[frozenset({item})] = count

    k = 2
    while True:
        candidates = set()
        prev_itemsets = [f for f in frequent_itemsets if len(f) == k - 1]
        for i, itemset1 in enumerate(prev_itemsets):
            for itemset2 in prev_itemsets[i + 1:]:
                union = itemset1.union(itemset2)
                if len(union) == k:
                    candidates.add(frozenset(union))

        new_frequent = []
        for candidate in candidates:
            count = sum(1 for trans in transactions if candidate.issubset(trans))
            support = count / len(transactions)
            if support >= min_support:
                new_frequent.append(set(candidate))
                itemset_counts[candidate] = count

        if not new_frequent:
            break
        frequent_itemsets.extend(new_frequent)
        k += 1

    rules = []
    for itemset in frequent_itemsets:
        if len(itemset) > 1:
            for i in range(1, len(itemset)):
                for antecedent in combinations(itemset, i):
                    antecedent = set(antecedent)
                    consequent = itemset - antecedent
                    support_itemset = itemset_counts[frozenset(itemset)] / len(transactions)
                    support_antecedent = itemset_counts[frozenset(antecedent)] / len(transactions)
                    confidence = support_itemset / support_antecedent
                    if confidence >= min_confidence:
                        rules.append((antecedent, consequent, confidence, support_itemset))

    return frequent_itemsets, rules


# for items which are not included and in either case if multiple options
def predict_items(new_transaction, rules):
    predictions = []
    new_transaction_set = set(new_transaction)
    for antecedent, consequent, confidence, support in rules:
        if antecedent.issubset(new_transaction_set):
            # Only include predictions for items not already in the transaction
            if not consequent.issubset(new_transaction_set):
                predictions.append((consequent, confidence, support))
    return predictions


# for  items which are not included and in all case if multiple options
# def predict_items(new_transaction, rules):
#     predictions = []
#     new_transaction_set = set(new_transaction)
#     for antecedent, consequent, confidence, support in rules:
#         # Exact match for antecedent
#         if antecedent == new_transaction_set:
#             predictions.append((consequent, confidence, support))
#     return predictions


# for already included items also
# def predict_items(new_transaction, rules):
#     predictions = []
#     for antecedent, consequent, confidence, support in rules:
#         if antecedent.issubset(new_transaction):
#             predictions.append((consequent, confidence, support))
#     return predictions


# Example usage
transactions = [
    {'Bread', 'Milk', 'Butter'},
    {'Bread', 'Butter'},
    {'Milk', 'Butter'},
    {'Bread', 'Milk'},
    {'Bread', 'Milk', 'Butter', 'Egg'}
]

min_support = 0.4
min_confidence = 0.6

# Train Apriori
frequent_itemsets, rules = apriori(transactions, min_support, min_confidence)

# Print frequent itemsets and rules
print("Frequent Itemsets:")
for itemset in frequent_itemsets:
    print(f"{itemset}: Support = {sum(1 for t in transactions if itemset.issubset(t)) / len(transactions):.2f}")

print("\nAssociation Rules:")
for antecedent, consequent, confidence, support in rules:
    print(f"{antecedent} → {consequent}: Confidence = {confidence:.2f}, Support = {support:.2f}")

# Predict for new transaction
new_transaction = {'Bread', 'Milk'}
predictions = predict_items(new_transaction, rules)

print("\nPredictions for new transaction", new_transaction, ":")
for consequent, confidence, support in predictions:
    print(f"Predict: {consequent}, Confidence = {confidence:.2f}, Support = {support:.2f}")
