import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Load cleaned dataset
df = pd.read_csv("res/train_clean.csv")

# Separate features and target
y = df["OutcomeType"]
X = df.drop(columns="OutcomeType")

print("Feature shape:", X.shape)
print("Outcome counts:")
print(y.value_counts())

# Split data using the same settings as baseline.py
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Separate numerical and categorical features
num_cols = ["age_days", "is_dog", "has_name", "is_mix", "multi_color"]

cat_cols = ["sex", "fixed", "breed_main", "color_main"]

# Prepare numerical features
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

# Prepare categorical features
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))
])

# Combine preprocessing
pre = ColumnTransformer([
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols)
])

# Cross-validation settings
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro"
}

experiment_results = []

# Test different tree depths
for depth in [5, 10, 20]:

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=depth,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipe = Pipeline([
        ("pre", pre),
        ("model", model)
    ])

    # Train and evaluate the model
    results = cross_validate(
        pipe, X_train, y_train, cv=cv, scoring=scoring
    )

    
    print("Max depth:", depth)
    print("Accuracy:", results["test_accuracy"].mean())
    print("Balanced accuracy:", results["test_balanced_accuracy"].mean())
    print("Macro F1:", results["test_f1_macro"].mean())
    print()

        
    experiment_results.append({
        "model": "Random Forest",
        "n_estimators": 100,
        "max_depth": depth,
        "class_weight": "balanced",
        "accuracy": results["test_accuracy"].mean(),
        "balanced_accuracy": results["test_balanced_accuracy"].mean(),
        "f1_macro": results["test_f1_macro"].mean()
    })

# Save experiment results
df_results = pd.DataFrame(experiment_results)
df_results.to_csv("res/random_forest_results.csv", index=False)

print("Experiment results saved!")