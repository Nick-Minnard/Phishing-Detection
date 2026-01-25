# Data Analysis / Machine Learning Library

# Reference Lines:
# colors = plt.cm.jet(np.linspace(0, 1, len(['cname1', 'colname2'])))
# cudf library to utilize gpus


# Functions:
# ----------
# adj_r2_score
# bin_categorical
# bin_numeric
# bin_numeric_equally
# cast_data_types
# categorical_univariate
# comprehensive_heatmap
# convert_null_placeholder
# data_overview
# display_cm
# display_cm_grid
# display_metrics
# display_model_comparison
# drop_duplicate_rows
# run_eda_suite
# labeled_countplot
# labeled_countplot_grid
# model_performance_regression
# null_concentration
# nulls_by_column
# scale_numeric
# stacked_barplot
# stacked_barplot_grid
# unique_values
# unique_value_counts


# Libraries
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler


def adj_r2_score(predictors, targets, predictions):
    """
    Returns the adjusted r^2 metric for a model
    
    model: regressor
    predictors: independent variables
    target: dependent variable
    """
    
    r2 = r2_score(targets, predictions)
    n, k = predictors.shape[0], predictors.shape[1]
    return 1 - ((1 - r2) * (n - 1) / (n - k - 1))


def bin_categorical(df, column, new_column, bins, del_original=True):
    """
    Returns a dataframe with the specified column binned into a new column. Bins are setup via a dictionary parameter 'bins' 
    
    df: pandas dataframe
    column: the column that's being binned
    new_column: the name of the new column
    bins: a dictionary of the desired bins
      ex: bins={'bin1':['field1', 'field 2'], 'bin2':['field3','field4','field5']}
    del_original: rather or not to delete the original field (default True)
    """
    
    def bin_func(row):
        for i in range(len(bins)):
            if row[column] in bins[list(bins)[i]]:
                return list(bins)[i]

    df[new_column] = df.apply(lambda row: bin_func(row), axis=1)
    if del_original:
        df = df.drop(column, axis=1)
    return df
            

def bin_numeric(df, bins, quantile_cutoffs=False, del_originals=True):
    """
    
    df: pandas dataframe
    bins: a dictionary of the desired bins, cutoffs are exclusive
      ex: bins={'young':20, 'middle_aged':65, 'old':999}
    quantile_cutoffs: rather or not to treat bin cutoffs as percentages
      ex: bins={'young':0.33, 'middle_aged':0.33, 'old':0.34}
    del_originals: rather or not to delete the original field (default True)
    """
    
    pass


def bin_numeric_equally(df, bin_names=[]):
    """
    
    df: pandas dataframe
    bin_names: used to determine number of bins
    """
    
    pass


def cast_data_types(df, columns=[], target_type='str'):
    """
    Returns a dataframe with the specified data type conversions
    
    df: pandas dataframe
    columns: names of columns to be casted
    target_type: the data type columns will be converted to (default 'string')
    """
    
    for c in columns:
        df[c] = df[c].astype(target_type)
    return df


def comprehensive_heatmap(df, figsize=(15, 7), vmin=-1, vmax=1):
    """
    Displays a seaborn heatmap of all fields in a dataframe, not just numeric fields
    
    df: pandas dataframe
    figsize: matplotlib figure size (default (15, 7))
    vmin: lower bound of heatmap (default -1)
    vmax: upper bound of heatmap (default 1)
    """

    plt.figure(figsize=(20, 10))

    # Using the factorize function, we can use a version of the dataframe in which all categorical fields are encoded as numeric fields
    sns.heatmap(data=df.apply(lambda row : pd.factorize(row)[0]).corr(), vmin=vmin, vmax=vmax, annot=True, cmap='Spectral')
    plt.show()

    
def convert_null_placeholder(df, to_replace='?'):
    """
    Returns a dataframe with target placeholder occurences converted to nulls
    
    df: pandas dataframe
    to_replace: the value to be replaced with nulls (default '?')
    """
    
    return df.replace(to_replace=to_replace, value=np.nan)
    

def data_overview(df, sample_size=10, np_seed=0):
    """
    Provides a general representation of the given dataframe
    
    df: pandas dataframe
    sample_size: row count for head and sample calls (default 10)
    """
    
    np.random.seed(np_seed)
    
    # Providing dataframe dimensions and sample rows
    print(f'\nDataframe dimensions: {df.shape[0]} rows, {df.shape[1]} columns')
    print('\nDataframe head and sample:')
    display(df.head(sample_size))
    display(df.sample(sample_size))
    
    # Statistical description
    print('\nDataframe description:')
    display(df.describe().T)
    
    # Displaying data types and null info
    print('\nDataframe Info:')
    print(df.info())
    
    # Retrieving the null counts for each column
    temp_df = df.drop([col for col in df.columns if df[col].isnull().sum() == 0], axis=1)
    print('\nNull Counts:')
    print(temp_df.isnull().sum().sort_values(ascending=False))
    
    
def display_cm(model, x, y, class_labels = ['0', '1']):
    """
    Displays a confusion matrix for a given model

    model: sklearn classifier model
    x: predictors
    y: labels
    class_labels: Class label names, [0, 1]
    """
    
    # Make predictions
    y_pred = model.predict(x)
    cm = confusion_matrix(y, y_pred)
    
    # Display confusion matrix
    plt.figure(figsize=(6, 4))
    cmap = LinearSegmentedColormap.from_list('custom_palette', [(0.6, 0.75, 0.9), (0.6, 0.9, 0.8)])
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=['Predicted ' + l for l in class_labels], yticklabels=['Actual ' + l for l in class_labels])
    
    
def display_cm_grid(models, x, y, n_rows, n_cols, class_labels=['0', '1']):
    """
    Displays confusion matrices for multiple models in a grid layout.

    models: list of sklearn classifier models
    x: predictors
    y: labels
    n_rows: number of rows in the grid
    n_cols: number of columns in the grid
    class_labels: class label names, default is ['0', '1']
    """
    
    total_models = len(models)
    plt.figure(figsize=(5 * n_cols, 4 * n_rows))

    # Loop through each model and display its confusion matrix
    for i, model in enumerate(models, 1):
        y_pred = model.predict(x)
        cm = confusion_matrix(y, y_pred)

        # Add a subplot for the current model
        plt.subplot(n_rows, n_cols, i)
        cmap = LinearSegmentedColormap.from_list('custom_palette', [(0.6, 0.75, 0.9), (0.6, 0.9, 0.8)])
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=['Predicted ' + l for l in class_labels], yticklabels=['Actual ' + l for l in class_labels])
        
        # Retrieve the title
        title = type(model).__name__
        if title == 'Pipeline':
            pipeline_keys_list = list(model.named_steps.keys())
            title = pipeline_keys_list[1]
        plt.title(f'{title}')

    # Adjust layout to prevent overlapping
    plt.tight_layout()
    plt.show()
    
    
def display_metrics(model, x_train, y_train, x_test, y_test, receive=False):
    """
    Displays four training and testing metrics for a given model
    
    model: sklearn classifier model
    receieve: when True, the dataframe is returned not displayed
    """
    
    # Ensure 1D targets for sklearn metrics
    y_train_vec = y_train.values.ravel() if isinstance(y_train, pd.DataFrame) else np.ravel(y_train)
    y_test_vec = y_test.values.ravel() if isinstance(y_test, pd.DataFrame) else np.ravel(y_test)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    
    train_acc = accuracy_score(y_train_vec, train_pred)
    test_acc = accuracy_score(y_test_vec, test_pred)
    
    train_f1 = f1_score(y_train_vec, train_pred)
    test_f1 = f1_score(y_test_vec, test_pred)
    
    train_recall = recall_score(y_train_vec, train_pred)
    test_recall = recall_score(y_test_vec, test_pred)
    
    train_precision = precision_score(y_train_vec, train_pred)
    test_precision = precision_score(y_test_vec, test_pred)
    
    overfit = (train_acc - test_acc) * 100
    
    perf_df = pd.DataFrame({
        'Model': [type(model).__name__],
        'Train Acc': [train_acc],
        'Test Acc': [test_acc],
        'Train F1': [train_f1],
        'Test F1': [test_f1],
        'Train Recall': [train_recall],
        'Test Recall': [test_recall],
        'Train Precision': [train_precision],
        'Test Precision': [test_precision],
        'Overfit (ACC)': [overfit]
    })
    
    if receive:
        return perf_df

    display(perf_df)
    
    
def display_model_comparison(models, x_train, y_train, x_test, y_test, model_names, sort_metric='Test Acc'):
    """
    Displays a dataframe of the performance metrics for each model given
    
    models: a list of sklearn models
    [data partitions]
    model_names: a list of model names that corresponds to the models list
    sort_metric: the metric to be emphasized in the sorting of the dataframe
    """
    
    perf_df = pd.concat([display_metrics(model, x_train, y_train, x_test, y_test, receive=True) for model in models], axis=0, ignore_index=True)

    # Apply provided names if lengths match, else fall back to type names
    if isinstance(model_names, (list, tuple)) and len(model_names) == len(models):
        perf_df['Model'] = list(model_names)
    else:
        perf_df['Model'] = [type(m).__name__ for m in models]

    # Sort by metric if present
    sort_col = sort_metric if sort_metric in perf_df.columns else 'Test Acc'
    display(perf_df.sort_values(sort_col, ascending=False))
    
    
def drop_duplicate_rows(df):
    """
    Returns dataframe with all duplicates removed
    
    df: pandas dataframe
    """
    
    initial_row_count = len(df)
    df.drop_duplicates(inplace=True)
    final_row_count = len(df)
    
    # Calculate the number of duplicate rows dropped
    num_dropped = initial_row_count - final_row_count
    
    print(f"Found and dropped {num_dropped} duplicate rows.")
    return df


def labeled_countplot(df, feature, perc=False, n=None, ax=None):
    """
    Barplot with percentage at the top

    df: dataframe
    feature: dataframe column
    perc: whether to display percentages instead of count (default is False)
    n: displays the top n category levels (default is None, i.e., display all levels)
    ax: matplotlib Axes to draw the plot onto. If not provided, uses the current Axes.
    """
    
    # length of the column
    total = len(df[feature])
    
    ax = sns.countplot(
        data=df,
        x=feature,
        palette="Paired",
        order=df[feature].value_counts().index[:n].sort_values(),
        ax=ax
    )
    
    ax.tick_params(axis='x', rotation=65, labelsize=12)
    
    for p in ax.patches:
        if perc:
            # percentage of each class of the category
            label = "{:.1f}%".format(100 * p.get_height() / total)
        else:
            # count of each level of the category
            label = p.get_height()

        # label location
        x = p.get_x() + p.get_width() / 2
        y = p.get_height()

        ax.annotate(
            label,
            (x, y),
            ha="center",
            va="center",
            size=12,
            xytext=(0, 5),
            textcoords="offset points",
        )

        
def labeled_countplot_grid(df, features=[], perc=False, plots_per_row=3):
    """
    Displays a grid of count plots, one for each feature
    
    df: pandas dataframe
    feature: dataframe column
    perc: whether to display percentages instead of count (default False)
    """

    # number of plots & row count
    total_plots = len(features)
    rows = (total_plots - 1) // plots_per_row + 1

    fig, axes = plt.subplots(rows, plots_per_row, figsize=(15, 5 * rows), sharey=True)
    axes = axes.flatten()

    for i, c in enumerate(features):
        labeled_countplot(df, c, perc=perc, ax=axes[i])

    # if there are unused axes, hide them
    for i in range(total_plots, rows * plots_per_row):
        axes[i].axis('off')

    plt.tight_layout(h_pad=0)
    plt.show()


def model_performance_regression(model, predictors, targets):
    """
    Returns a dataframe of different metrics on a regression model's performance

    model: regressor
    predictors: independent variables
    target: dependent variable
    """

    # predicting using the independent variables
    predictions = model.predict(predictors)

    r2 = r2_score(targets, predictions)
    adjr2 = adj_r2_score(predictors, targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mae = mean_absolute_error(targets, predictions)
    mape = np.mean(np.abs(targets - predictions) / targets) * 100

    # creating a dataframe of metrics
    model_performance = [{
        "R2": r2,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "ADJR2": adjr2,
        "MAPE": mape   
    }]
    
    perf_df = pd.DataFrame(model_performance)

    return perf_df
    
    
def null_concentration(df, limit=5):
    """
    Provides the concentration of nulls in a dataframe
    
    df: pandas dataframe
    limit: the concentration of nulls you want to "check up" to (default 5)
    """
    
    print('Null concentration:')
    print(f'{df.shape[0]:8} total rows')
    print(f'{df.isnull().sum().sum():8} total null values')
    for val in range(limit):
        print(f'{df[df.isnull().sum(axis=1) > val].index.size:8} rows with {val + 1:2} or more nulls')
        
        
def nulls_by_column(df):
    """
    Provides the null count for each column
    
    df: pandas dataframe
    """
    
    temp_df = df.drop([col for col in df.columns if df[col].isnull().sum() == 0], axis=1)
    print('\nNull Counts:')
    print(temp_df.isnull().sum().sort_values(ascending=False))


def scale_numeric(df, columns=[], method='minmax'):
    """
    Returns a dataframe with the target columns scaled on a specified method
    
    df: pandas dataframe
    columns: columns to be scaled
    method: the transformation to be performed (default 'minmax')
    """
    
    scaler = MinMaxScaler() if method == 'minmax' else StandardScaler()
    for c in columns:
        df[[c]] = scaler.fit_transform(df[[c]])
    return df


def stacked_barplot(data, predictor, target, ax):
    """
    Print the category counts and plot a stacked bar chart

    data: dataframe
    predictor: independent variable
    target: target variable
    ax: Matplotlib axis object to draw the plot on
    """
    
    count = data[predictor].nunique()
    sorter = data[target].value_counts().index[-1]
    tab1 = pd.crosstab(data[predictor], data[target], margins=True).sort_values(
        by=sorter, ascending=False
    )
    tab = pd.crosstab(data[predictor], data[target], normalize="index").sort_values(
        by=sorter, ascending=False
    )
    tab.plot(kind="bar", stacked=True, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, fontsize=10)
    ax.legend(loc="lower left", frameon=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(f"{predictor} vs {target}")
        
        
def stacked_barplot_grid(df, predictors, target, n_rows, n_cols, figsize=(15, 4)):
    """
    Displays a grid of stacked barplots
    
    df: pandas dataframe
    predictors: list of columns to be compared against the target column
    target: name of target column, must be boolean
    """
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    for i, param in enumerate(predictors):
        ax = axes[i]
        stacked_barplot(df, param, target, ax)
    plt.tight_layout()
    plt.show()
        

def unique_values(df, include_numeric=True, exclude=[]):
    """
    Provides the unique values in each field of a dataframe
    
    df: pandas dataframe
    include_numeric: rather or not to include numeric fields from the dataframe (default True)
    exclude: columns names to exclude
    """
    
    for c in df.columns:
        if not include_numeric and c in df.select_dtypes(include=np.number).columns:
            continue
        if c in exclude:
            continue
        print(f'{c}:\n{df[c].unique()}\n')
        
        
def unique_value_counts(df):
    """
    Provides the number of unique values in each field of a dataframe
    
    df: pandas dataframe
    """
    
    for c in df.columns:
        print(f'{c}: {df[c].nunique()}')
        