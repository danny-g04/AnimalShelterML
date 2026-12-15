import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Load the cleaned data
df = pd.read_csv("res/train_clean.csv")

y = df["OutcomeType"]  # What we use to predict
X = df.drop(columns="OutcomeType") # What we waant to use to predict

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42 
)

# Separate numerical and categorical features
num_cols = ["age_days", "is_dog", "has_name", "is_mix", "multi_color"]
cat_cols = ["sex", "fixed", "breed_main", "color_main"]

# Preprocess numerical features
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

# Preprocess categorical features
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))
])

# creates the preprocessing pipeline for both numerical and categorical features (Numeric and categorical)
pre = ColumnTransformer([ 
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols)
])

# Set up 5-fold cross-validation and evaluation metrics
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = ["accuracy", "balanced_accuracy", "f1_macro"] # define the scoring metrics to evaluate the model's performance

experiment_results = [] # store results for each model and depth

# Test three different tree depths
for depth in [5, 10, 20]:

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=depth,
        class_weight="balanced",
        random_state=42
    )

    pipe = Pipeline([
        ("pre", pre),
        ("model", model)
    ])

    results = cross_validate(
        pipe, X_train, y_train, cv=cv, scoring=scoring
    )

    experiment_results.append({
        "model": "Random Forest",
        "n_estimators": 100,
        "max_depth": depth,
        "class_weight": "balanced",
        "accuracy": results["test_accuracy"].mean(),
        "balanced_accuracy": results["test_balanced_accuracy"].mean(),
        "f1_macro": results["test_f1_macro"].mean()
    })

# Display and save results
df_results = pd.DataFrame(experiment_results)
print(df_results)

df_results.to_csv("res/random_forest_results.csv", index=False)