import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Dataset
transactions = [
    ['Bread', 'Milk', 'Butter'],
    ['Bread', 'Butter'],
    ['Milk', 'Butter'],
    ['Bread', 'Milk'],
    ['Bread', 'Milk', 'Butter', 'Egg']
]


# Step 1: Convert transactions to one-hot encoded format
def create_one_hot_df(transactions):
    # Get all unique items
    unique_items = sorted(set(item for trans in transactions for item in trans))

    # Create empty DataFrame with items as columns
    one_hot = pd.DataFrame(0, index=range(len(transactions)), columns=unique_items)

    # Fill the DataFrame
    for i, trans in enumerate(transactions):
        for item in trans:
            one_hot.loc[i, item] = 1

    return one_hot


# Create one-hot encoded DataFrame
one_hot_df = create_one_hot_df(transactions)
print("One-Hot Encoded DataFrame:")
print(one_hot_df)

# Step 2: Apply Apriori algorithm
min_support = 0.4
frequent_itemsets = apriori(one_hot_df, min_support=min_support, use_colnames=True)

# Step 3: Generate association rules
min_confidence = 0.6
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)

# Print frequent itemsets
print("\nFrequent Itemsets:")
print(frequent_itemsets)

# Print association rules
print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence']])


# Step 4: Predict for new transactions
def predict_items(new_transaction, rules):
    predictions = []
    new_transaction_set = set(new_transaction)
    for _, rule in rules.iterrows():
        if set(rule['antecedents']).issubset(new_transaction_set):
            predictions.append({
                'consequent': rule['consequents'],
                'confidence': rule['confidence'],
                'support': rule['support']
            })
    return predictions


# New transactions for prediction
new_transactions = [
    ['Bread'],  # Transaction 1
    ['Milk', 'Butter']  # Transaction 2
]

# Predict for each new transaction
for i, trans in enumerate(new_transactions):
    predictions = predict_items(trans, rules)
    print(f"\nPredictions for new transaction {i + 1}: {trans}")
    if predictions:
        for pred in predictions:
            print(
                f"Predict: {pred['consequent']}, Confidence = {pred['confidence']:.2f}, Support = {pred['support']:.2f}")
    else:
        print("No predictions available.")