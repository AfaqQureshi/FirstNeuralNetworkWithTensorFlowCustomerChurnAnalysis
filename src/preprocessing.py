from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# -------------------------------
# Clean Data
# -------------------------------
def clean_data(df):
    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove missing values
    df = df.dropna()

    return df


# -------------------------------
# Encode Categorical Features
# -------------------------------
def encode_feature(df):

    # Find categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    # Encode every categorical column
    for column in categorical_columns:
        label_encoder = LabelEncoder()
        df[column] = label_encoder.fit_transform(df[column])

    return df


# -------------------------------
# Scale Features
# -------------------------------
def scale_feature(df):

    # Features (all columns except last)
    X = df.iloc[:, :-1]

    # Target (last column)
    y = df.iloc[:, -1]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y


# -------------------------------
# Split Data
# -------------------------------
def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test