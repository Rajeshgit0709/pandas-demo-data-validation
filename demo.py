"""pandas demo for data manipulation and validation

Run this script with: python demo.py
"""
from functools import partial
import pandas as pd


def load_data(path):
    print(f"Loading data from {path}")
    df = pd.read_csv(path)
    return df


def safe_convert_types(df: pd.DataFrame) -> pd.DataFrame:
    # Convert score to numeric safely
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    # Convert signup_date to datetime safely
    df['signup_date'] = pd.to_datetime(df['signup_date'], errors='coerce')
    return df


def fill_missing_country(df: pd.DataFrame) -> pd.DataFrame:
    # Use apply with a function to set default country when missing
    def default_country(x):
        return x if pd.notna(x) and x != '' else 'Unknown'

    df['country'] = df['country'].apply(default_country)
    return df


def filter_by_score_threshold(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return rows where score >= threshold (assumes score numeric)"""
    return df[df['score'] >= threshold]


def report(df: pd.DataFrame, label: str = ''):
    print('\n' + '=' * 40)
    if label:
        print(label)
    print('Shape:', df.shape)
    print('dtypes:\n', df.dtypes)
    print('\nNull counts:\n', df.isnull().sum())
    print('=' * 40 + '\n')
    return df


def main():
    data_path = 'data/users.csv'

    # 1) Load
    df = load_data(data_path)

    # 2) Define a Series with custom index
    ages = pd.Series([29, 35, None, 42], index=['Alice', 'Bob', 'Charlie', 'Dana'])
    print('Custom Series with custom index:\n', ages)

    # 3) Ensure DataFrame has specified columns (user_id, name, age, signup_date, score, country, active)
    print('\nInitial DataFrame head:')
    print(df.head())

    # 4) Inspect
    print('\nDataFrame dtypes:\n', df.dtypes)
    print('\nDataFrame describe (numeric):')
    print(df.describe())
    print('\nDataFrame tail:')
    print(df.tail())

    # 5) Slicing by row position and column name
    print('\nSlice rows 2..5 by position:')
    print(df.iloc[2:6])

    print('\nSlice columns name and score:')
    print(df[['name', 'score']].head())

    # 6) Boolean flags array slicing (select active users)
    flags = df['active'] == True
    print('\nBoolean flags (active users):')
    print(flags.value_counts(dropna=False))
    print(df[flags])

    # 7) Slice by data range: filter ages between 25 and 40
    # First coerce age to numeric safely
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    age_filtered = df[(df['age'] >= 25) & (df['age'] <= 40)]
    print('\nUsers aged between 25 and 40:')
    print(age_filtered[['name', 'age']])

    # 8) duplicated, nunique, drop_duplicates demonstration
    print('\nNumber of unique (nunique) user_ids:', df['user_id'].nunique())
    print('Number of unique names:', df['name'].nunique())
    print('Any duplicated rows?', df.duplicated().any())
    print('\nRows duplicated:')
    print(df[df.duplicated(keep=False)])

    df_no_dup = df.drop_duplicates()
    print('\nAfter drop_duplicates shape:', df_no_dup.shape)

    # 9) pd.to_numeric and pd.to_datetime already used above; show conversions
    df = df.pipe(safe_convert_types)
    print('\nAfter safe conversions dtypes:\n', df.dtypes)

    # 10) Set default values for missing country using apply
    df = df.pipe(fill_missing_country)
    print('\nAfter filling missing country:\n', df['country'].value_counts(dropna=False))

    # 11) Use .pipe() in a pipeline to convert types and print a report
    df = (
        df
        .pipe(safe_convert_types)
        .pipe(fill_missing_country)
        .pipe(lambda d: report(d, label='Pipeline report (after conversions and fill)'))
    )

    # 12) Use .pipe() with partial to apply a thresholded function
    threshold = 75.0
    filter_partial = partial(filter_by_score_threshold, threshold=threshold)
    print(f"\nApplying partial filter pipeline with score threshold = {threshold}")
    high_scores = df.pipe(filter_partial)
    print('\nHigh scoring users:')
    print(high_scores[['name', 'score']])

    # Final small summary
    print('\nFinal dtypes and null counts:')
    print(df.dtypes)
    print('\nNulls:\n', df.isnull().sum())


if __name__ == '__main__':
    main()
