import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from typing import Literal

InfoType = Literal["info", "missing", "describe", "unique"]

def information(df:pd.DataFrame, *args:InfoType):
    """Shows information about a df based on args.
    Args:
        `df (pd.DataFrame)`: The DataFrame to show information about.
        `*args (InfoType)`: The information to show. Can be "info", "missing", "describe", "unique".
    """
    allowed = {"info", "missing", "describe", "unique"}
    for arg in args:
        if arg not in allowed:
            raise ValueError(f"Argument '{arg}' is not supported. Choose from {allowed}")

    if "info" in args:
        print("--- Dataset Info ---")
        print(df.info())
    if "missing" in args:
        print("\n--- Missing Values ---")
        print(df.isnull().sum())
    if "describe" in args:
        print("\n--- Descriptive Statistics ---")
        display(df.describe())
    if "unique" in args:
        print("\n--- Unique Values ---")
        for column in df.columns:
            print(f"{column}: {df[column].nunique()}")

def correlation(df:pd.DataFrame):
    """Creates correlation heatmap for a dataframe.
    Args:
        `df (pd.DataFrame)`: The DataFrame to create a correlation heatmap for.
    """
    numeric_df = df.select_dtypes(include=['number'])
    correlation_matrix = numeric_df.corr()

    plt.figure(figsize=(16, 10))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool)) # Mask the upper triangle for clarity

    sns.heatmap(
        correlation_matrix, 
        mask=mask, 
        annot=True, 
        fmt=".2f", 
        cmap='coolwarm', 
        linewidths=0.5
    )

    plt.show()

if __name__ == "__main__":
    df: pd.DataFrame = pd.read_csv("student-dataset/dataset.csv")
    
    df.rename(columns={"Nacionality": "Nationality"},inplace=True)

    categorical_columns = [
        "Marital status", 
        "Application mode", 
        "Course",
        "Previous qualification",
        "Nationality",
        "Mother's qualification",
        "Mother's occupation",
        "Father's qualification",
        "Father's occupation",
        "Daytime/evening attendance",
        "Gender",
        "Target"
    ]

    boolean_columns = [
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Scholarship holder",
        "International"
    ]

    for col in categorical_columns:
        df[col] = df[col].astype("str")
    
    for col in boolean_columns:
        df[col] = df[col].astype("bool")
    
    # information(df, "info")
    # correlation(df)

    completed_df = df[df["Target"] != "Enrolled"]

    information(completed_df, "info")