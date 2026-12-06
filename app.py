# Student ID: 13890380
# Student name: TRAN TUAN LINH
from pathlib import Path  # Locate the CSV relative to this program.
import numpy as np  # Check finite values and handle class labels.
import pandas as pd  # Read and summarize tabular data.
import matplotlib.pyplot as plt  # Draw evaluation figures.
import streamlit as st  # Build the interactive web application.
from sklearn.model_selection import train_test_split  # Create stratified training and test sets.
from sklearn.pipeline import make_pipeline  # Keep preprocessing inside the training pipeline.
from sklearn.preprocessing import StandardScaler  # Standardize inputs for logistic regression.
from sklearn.linear_model import LogisticRegression  # Provide a linear classification baseline.
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier  # Provide two nonlinear classifiers.
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay  # Evaluate predictions.
FEATURES = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']  # Define the eleven input variables.
@st.cache_data  # Avoid repeatedly loading and checking the same data.
def load_data():  # Read the supplied white-wine dataset.
    raw = pd.read_csv(Path(__file__).with_name('winequality-white.csv'), sep=';')  # Use the dataset's semicolon delimiter.
    data = raw[FEATURES + ['quality']].apply(pd.to_numeric, errors='raise')  # Enforce the expected numeric schema.
    if not np.isfinite(data.to_numpy()).all():  # Reject missing or infinite observations.
        raise ValueError('The dataset contains missing or nonfinite values.')  # Explain why training cannot proceed.
    if not data['quality'].between(0, 10).all() or not (data['quality'] % 1 == 0).all():  # Validate the original integer quality labels.
        raise ValueError('Quality must be an integer between 0 and 10.')  # Reject invalid target values.
    data['quality'] = data['quality'].astype(int)  # Preserve quality scores as multiclass labels.
    return data.drop_duplicates().reset_index(drop=True), len(raw), int(raw.duplicated().sum())  # Remove identical records before splitting to reduce leakage.
@st.cache_resource  # Reuse trained models when only prediction inputs change.
def train_models(data, test_size, seed):  # Fit three fixed models on the same split.
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data['quality'], test_size=test_size, random_state=seed, stratify=data['quality'])  # Preserve class proportions.
    models = {'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', random_state=seed)), 'Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=seed, n_jobs=-1), 'Extra Trees': ExtraTreesClassifier(n_estimators=300, class_weight='balanced', random_state=seed, n_jobs=-1)}  # Specify reproducible baselines without test-set tuning.
    rows, predictions = [], {}  # Collect evaluation tables and held-out predictions.
    for name, model in models.items():  # Train each classifier independently.
        model.fit(X_train, y_train)  # Learn only from the training observations.
        pred = model.predict(X_test)  # Evaluate on unseen held-out observations.
        predictions[name] = pred  # Keep predictions for class-specific diagnostics.
        rows.append({'Model': name, 'Accuracy': accuracy_score(y_test, pred), 'Precision macro': precision_score(y_test, pred, average='macro', zero_division=0), 'Recall macro': recall_score(y_test, pred, average='macro', zero_division=0), 'F1 macro': f1_score(y_test, pred, average='macro', zero_division=0), 'F1 weighted': f1_score(y_test, pred, average='weighted', zero_division=0)})  # Report both rare-class-sensitive and frequency-weighted scores.
    return models, pd.DataFrame(rows).set_index('Model'), predictions, X_train, X_test, y_train, y_test  # Return all objects needed for the app.
def main():  # Assemble the application.
    st.set_page_config(page_title='White Wine Quality Classifier', page_icon='🍇', layout='wide')  # Configure the browser page.
    st.title('White Wine Quality Classifier')  # Display the assignment topic.
    st.caption('Predict the sensory quality score using eleven chemical measurements. Quality scores are classes, not wine varieties.')  # Clarify what the target means.
    try:  # Handle unreadable datasets with a useful message.
        data, original_rows, duplicates = load_data()  # Load and validate local input data.
    except (OSError, ValueError, KeyError) as error:  # Catch missing files and malformed columns.
        st.error(f'Cannot load winequality-white.csv: {error}')  # Explain how loading failed.
        st.stop()  # Stop before training with invalid data.
    st.sidebar.header('Evaluation settings')  # Group controls in the sidebar.
    test_size = st.sidebar.slider('Test set (%)', 20, 30, 20, 5) / 100  # Let the user inspect two held-out proportions.
    seed = int(st.sidebar.number_input('Random seed', min_value=0, max_value=100000, value=42))  # Make the split reproducible.
    st.sidebar.info('Changing these settings retrains all models. Repeated inspection of the test set is exploratory, not independent validation.')  # Explain the limits of interactive evaluation.
    with st.spinner('Training three classifiers...'):  # Show progress during initial training.
        models, scores, predictions, X_train, X_test, y_train, y_test = train_models(data, test_size, seed)  # Share the same split across models.
    overview, evaluation, prediction = st.tabs(['Dataset', 'Model evaluation', 'Predict quality'])  # Separate data exploration, evaluation and prediction.
    with overview:  # Render the dataset overview.
        st.write(f'Original: {original_rows:,} rows | Duplicate rows removed: {duplicates:,} | Unique rows: {len(data):,}')  # Document the preprocessing counts.
        st.write(f'Training: {len(X_train):,} rows | Test: {len(X_test):,} rows | Missing values: {int(data.isna().sum().sum())}')  # Show the actual split sizes and completeness.
        st.dataframe(data.head(20), width='stretch')  # Show representative observations.
        st.subheader('Quality class distribution')  # Label the imbalance chart.
        st.bar_chart(data['quality'].value_counts().sort_index())  # Plot the number of wines per score.
        st.dataframe(data.describe().T, width='stretch')  # Display descriptive statistics and feature ranges.
        st.warning('Rare scores have few examples. Read macro F1 and per-class recall alongside accuracy. Removing duplicates does not guarantee that different rows represent independent wines.')  # Describe important evaluation limitations.
    with evaluation:  # Render model comparisons and diagnostics.
        st.dataframe(scores.style.format('{:.4f}'), width='stretch')  # Display all three models without selecting a winner on the test set.
        st.bar_chart(scores[['Accuracy', 'F1 macro', 'F1 weighted']])  # Compare complementary performance measures.
        selected = st.selectbox('Inspect model', list(models), index=1)  # Default to the prespecified random forest baseline.
        labels = sorted(data['quality'].unique())  # Use a consistent order for every class.
        report = classification_report(y_test, predictions[selected], labels=labels, output_dict=True, zero_division=0)  # Calculate per-class precision, recall and F1.
        st.dataframe(pd.DataFrame(report).T, width='stretch')  # Expose class support and minority-class failures.
        fig, ax = plt.subplots(figsize=(8, 5))  # Allocate enough space for the confusion matrix.
        ConfusionMatrixDisplay.from_predictions(y_test, predictions[selected], labels=labels, ax=ax, cmap='Blues', colorbar=False)  # Plot true versus predicted quality scores.
        ax.set_title(selected + ' — held-out test set')  # Identify the evaluated model and split.
        st.pyplot(fig)  # Display the evaluation figure.
        plt.close(fig)  # Release figure resources after rendering.
        st.download_button('Download evaluation CSV', scores.to_csv().encode('utf-8'), 'model_metrics.csv', 'text/csv')  # Allow saving current evaluation results.
    with prediction:  # Render the manual prediction form.
        chosen = st.selectbox('Prediction model', list(models), index=1)  # Allow inference with any of the three models.
        with st.form('wine_measurements'):  # Batch input edits until the user submits.
            columns = st.columns(3)  # Arrange eleven measurements in a compact grid.
            values = {}  # Collect one numeric value for each feature.
            for i, feature in enumerate(FEATURES):  # Build consistently ordered numeric inputs.
                values[feature] = columns[i % 3].number_input(feature, min_value=float(data[feature].min()), max_value=float(data[feature].max()), value=float(data[feature].median()), format='%.5f')  # Limit entries to the observed feature range.
            submitted = st.form_submit_button('Predict quality')  # Request inference explicitly.
        if submitted:  # Run inference only after form submission.
            sample = pd.DataFrame([values], columns=FEATURES)  # Keep the input schema identical to training.
            model = models[chosen]  # Retrieve the selected fitted model.
            result = int(model.predict(sample)[0])  # Predict the original sensory quality class.
            st.success(f'Predicted quality: {result} / 10')  # Show a readable prediction.
            probabilities = pd.DataFrame({'Quality': model.classes_.astype(str), 'Model probability': model.predict_proba(sample)[0]}).set_index('Quality')  # Associate probabilities with the correct class labels.
            st.bar_chart(probabilities)  # Display the full predicted class distribution.
            st.caption('Probabilities are model estimates and have not been calibrated. Valid input ranges do not guarantee a realistic chemical combination.')  # Avoid overstating confidence.
if __name__ == '__main__':  # Run the app only when executed as its entry point.
    main()  # Start Streamlit page construction.
