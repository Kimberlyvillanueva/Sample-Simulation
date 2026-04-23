# Sample data (like email/task status descriptions)
texts = [
    "Project is delayed and missing deadlines",
    "Meeting at 3pm today",
    "System is completely down and critical issue",
    "Minor issues but still working on progress",
    "Task completed successfully and on track",
    "Everything is going smoothly with no issues"
]

# RYG labels instead of spam/ham
labels = [
    "Red",     # off track / critical issue
    "Yellow",  # neutral / scheduled activity
    "Red",     # critical issue
    "Yellow",  # at risk / minor issues
    "Green",   # on track
    "Green"    # good performance
]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.3, random_state=42
)

# Create pipeline (vectorizer + Naive Bayes model)
model = make_pipeline(CountVectorizer(), MultinomialNB())

# Train model
model.fit(X_train, y_train)

# Test prediction
print(model.predict(["System is not working and causing delays"]))  # Red
print(model.predict(["Progress is okay but slightly behind schedule"]))  # Yellow
print(model.predict(["Everything is running smoothly"]))  # Green
