import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

# Load the dataset
file_path = r'C:\Users\Akshay\Desktop\hotel_booking.csv'
data = pd.read_csv(file_path)

# Selecting relevant features and target
target = 'is_canceled'
features = data.drop(columns=[target, 'reservation_status', 'reservation_status_date', 'name', 'email', 'phone-number', 'credit_card'])

# Encoding categorical features and handling missing values
categorical_cols = features.select_dtypes(include=['object']).columns
numerical_cols = features.select_dtypes(include=['number']).columns

# Apply label encoding to categorical columns
encoder = LabelEncoder()
for col in categorical_cols:
    features[col] = features[col].astype(str).fillna('Unknown')
    features[col] = encoder.fit_transform(features[col])

# Impute missing values in numerical columns
imputer = SimpleImputer(strategy='mean')
features[numerical_cols] = imputer.fit_transform(features[numerical_cols])

# Splitting the dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(features, data[target], test_size=0.3, random_state=42)

# Training the Random Forest model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Extracting feature importances
feature_importances = pd.Series(rf_model.feature_importances_, index=features.columns).sort_values(ascending=False)

# Displaying the top 10 important features
print("Top 10 important features:\n", feature_importances.head(10))
