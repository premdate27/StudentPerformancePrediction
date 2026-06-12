
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.set_page_config(layout='wide')

st.title('Student Performance Prediction')

# Load the dataset
@st.cache_data
def load_data():
    df = pd.read_csv('student_performance_dataset.csv')
    return df

df = load_data()

st.header('1. Data Overview')
st.write('First 5 rows of the dataset:')
st.dataframe(df.head())

st.write('Dataset Information:')
# Redirect info() to a string buffer to display in Streamlit
import io
buffer = io.StringIO()
df.info(buf=buffer)
s = buffer.getvalue()
st.text(s)

st.write('Descriptive Statistics:')
st.dataframe(df.describe())

st.header('2. Exploratory Data Analysis (EDA)')

st.subheader('Distribution of Final Marks')
fig1, ax1 = plt.subplots(figsize=(8, 5))
sns.histplot(df['Final_Marks'], bins=20, kde=True, ax=ax1)
ax1.set_title('Distribution of Final Marks')
st.pyplot(fig1)

st.subheader('Feature Relationships with Final Marks')

def plot_scatterplot(x_col, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x=x_col, y='Final_Marks', data=df, ax=ax)
    ax.set_title(title)
    st.pyplot(fig)

plot_scatterplot('Attendance', 'Attendance vs Final Marks')
plot_scatterplot('Study_Hours', 'Study Hours vs Final Marks')
plot_scatterplot('Previous_Score', 'Previous Score vs Final Marks')

st.subheader('Correlation Matrix')
fig2, ax2 = plt.subplots(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', ax=ax2)
ax2.set_title('Correlation Matrix')
st.pyplot(fig2)

st.subheader('Box Plot of Features')
fig3, ax3 = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, ax=ax3)
plt.xticks(rotation=45)
ax3.set_title('Box Plot of Numerical Features')
st.pyplot(fig3)

st.header('3. Machine Learning Model: Linear Regression')

# Prepare data for modeling
X = df.drop('Final_Marks', axis=1)
y = df['Final_Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

st.subheader('Model Evaluation (on test set)')
y_pred = model.predict(X_test)
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.write(f"Mean Squared Error: {mse:.2f}")
st.write(f"R-squared: {r2:.2f}")

st.header('4. Predict Student Final Marks')

st.sidebar.header('Input Student Data')

def user_input_features():
    attendance = st.sidebar.slider('Attendance', 50, 100, 75)
    study_hours = st.sidebar.slider('Study_Hours', 0.5, 6.0, 3.0)
    previous_score = st.sidebar.slider('Previous_Score', 40, 100, 70)
    assignments = st.sidebar.slider('Assignments', 3, 10, 7)
    participation = st.sidebar.slider('Participation', 1, 10, 6)

    data = {
        'Attendance': attendance,
        'Study_Hours': study_hours,
        'Previous_Score': previous_score,
        'Assignments': assignments,
        'Participation': participation
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

st.subheader('User Input Features')
st.dataframe(input_df)

# Predict
prediction = model.predict(input_df)

st.subheader('Predicted Final Marks')
st.write(f'{prediction[0]:.2f}')

st.markdown("""
### Deployment Instructions for Streamlit Cloud:
1.  **Save these files:** Download `requirements.txt` and `app.py` from your Colab environment.
2.  **Create a GitHub Repository:** Push these two files, along with your `student_performance_dataset.csv` file, to a new GitHub repository.
3.  **Deploy on Streamlit Cloud:**
    *   Go to [Streamlit Cloud](https://share.streamlit.io/).
    *   Sign in with your GitHub account.
    *   Click 'New app'.
    *   Select your repository, the branch, and set the main file path to `app.py`.
    *   Click 'Deploy!'
""")
