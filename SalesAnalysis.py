import pandas as pd # Tools needed to manipulate and analyze the data 
import numpy as np # A library for numerical operations like arrays and mathematical functions. We will not use it too much here, but its useful for future calculations 
import seaborn as sns # A statistical data visualization library whihc is built ontop of matplotlib. It makes creating plots easier
import matplotlib.pyplot as plt # Basic plotting library 

from sklearn.preprocessing import MinMaxScaler 

''' imports MinMaxScaler from scikit-learn which is a machine learning library. Its a scaler which 
transforms numerical data to a range between 0 to 1, which is useful for normalizing features. '''



# Loading the dataset given: 

df = pd.read_csv(r'C:\Users\valen\OneDrive\Desktop\AusApparalSales4thQrt2020.csv')

'''This will read the CSV file into a pandas dataframe name df. The r before the string tells 
python to treat it as a raw string so it correctly handles the backslashes in the file path. '''

# Displaying the first few rows of the dataset:

print(df.head()) #prints the first 5 rows from the data frame to the console so you can get the intial look at the data structure



# Checking for missing values:

print(df.isna().sum()) 

'''This prints the number of missing values in each column of the data frame df. 
df.isna() returns a data frame of the same shape with True when the values are missing and with False when otherwise. 
.sum() counts the True values of each column (since True is treates as a 1). This helps us understand where 
the data might be incomplete and or require cleaning or filling. '''

# Checking for incorrect data types:

print(df.dtypes) #prints the data type of each column in the data frame 

# Converting 'Sales' column to numeric, if not already:

df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce')

'''This will converts the 'Sales' column to numeric values, either int or a float. 
        The errors='coerce' tells us if any value cant be converted it will become NaN. This 
        ensures that the 'Sales' column is ready for mathematical operations, like finding its sums or averages. '''

# Checking if 'Unit' column exists. If yes then convert it to a numeric column. If not then skip:

if 'Unit' in df.columns: # checking if the column exists 
    df['Unit'] = pd.to_numeric(df['Unit'], errors='coerce') # if it does then convert to numeric 
else:
    print("No 'Unit' column found. Skipping Unit processing.")



# Filling in missing values with the mean of the respective columns: 

df['Sales'] = df['Sales'].fillna(df['Sales'].mean()) #Replaces any missing values in the 'Sales' Column with the mean of that column 

'''This is how we are going to handle any missing numerical data in order to avoid any errors in our calculations later on. 
And so we assign it back to df['Sales'] instead of using inplace=True in order to avoid the warning about chained 
assignments that pandas gives. '''

if 'Unit' in df.columns:
    df['Unit'] = df['Unit'].fillna(df['Unit'].mean()) # similar to what we did with 'Sales'

# Normalizing the data using Min-Max normalization:

scaler = MinMaxScaler()
'''This creates an instance of the MinMaxScalar from sklearn.preprocessing. This scaler will normalize 
numerical data to a 0-1 range. Normalization helps us compare columns or run machine learning algorithms that peform
better when features are scaled. '''

cols_to_normalize = ['Sales'] # initilizes the list of columns we plan on normalizing starting with 'Sales' 

if 'Unit' in df.columns: 
    cols_to_normalize.append('Unit')



normalized_data = scaler.fit_transform(df[cols_to_normalize]) 

'''df[cols_to_normalize] creates a subset data frame with just the columns we want to normalize.
The scaler.fit_transform() calculates the minimum and maximum values of each column and applies 
the formula x(normalized) = (x - min)/(max - min)
This makes it so every value is scaled between the min value of 0 and the max value of 1. 
The result is a NumPy array and is no longer a data frame. '''

normalized_df = pd.DataFrame(normalized_data, columns=cols_to_normalize) 

'''This converts the normalized NumPy array back into a pandas data frame and giving it the same 
column names it came from. This creates a readable data frame with normalized values. '''

print(normalized_df.head()) # prints the 5 rows of the normalized data 



# GroupBy analysis:
 
grouped_data = df.groupby('State').agg({'Sales': 'sum'}) 

'''Groups the data with the 'State' column. The .agg({'Sales':'sum'}) calculates the total sales for each state. 
This will give a row per state which will show the sum of those sales. '''

if 'Unit' in df.columns:
    grouped_data['Unit'] = df.groupby('State')['Unit'].sum()

grouped_data = grouped_data.reset_index() # 'State' column become the index which will convert it back into a regular column. 
print(grouped_data.head())

# Descriptive statistic:

print(df[['Sales'] + (['Unit'] if 'Unit' in df.columns else [])].describe()) 

'''.describe() provides a summary for a numeric column. 
The expression ['Sales'] + (['Unit'] if 'Unit' in df.columns else []) dynamically inclues the 'Unit' only
if it exists. This is similar to how we did it before. The output itself will tells us what the average sale value, 
the range of unit values, and if there are any big outliers. '''



# Identifying the group with the highest and lowest sales: 

highest_sales_group = df.loc[df['Sales'].idxmax()]

'''df['Sales'].idmax() finds the index of the row with the highest sales.
df.loc[] returns the entire row at that index. So highest_sales_group holds the full record for the 
best peforming sale.  '''

lowest_sales_group = df.loc[df['Sales'].idxmin()] # same idea but this time we are looking at the lowest sales 
print("Highest sales group:\n", highest_sales_group)
print("Lowest sales group:\n", lowest_sales_group)

# Converting the 'Date' column to date time: 

df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

'''This will ensure that the 'Date' column is in the proper date time format. 
errors='coerce' means that any invalid dates will be set as NaT (not a time). This will prevent any crashes. 
This will be very important part of the code especially for when were resampling. '''



# Generating weekly, monthly, and quarterly reports: 

weekly_report = df.resample('W', on='Date').sum().reset_index()

''' 'W' resamples weekly and ends on sunday. on='Date' tells pandas which column will use the time 
index. .sum() aggregates all the numeric columns within each week. 
reset_index() makes the date a regular column again and not the index. '''

monthly_report = df.resample('ME', on='Date').sum().reset_index()  # 'ME' for month end
quarterly_report = df.resample('QE', on='Date').sum().reset_index()  # 'QE' for quarter end

print("Weekly report:\n", weekly_report.head())
print("Monthly report:\n", monthly_report.head())
print("Quarterly report:\n", quarterly_report.head())



# Data visualization

plt.figure(figsize=(12, 6)) # creating a figure with a width of 12 inches and 6 inches in height
sns.barplot(x='State', y='Sales', data=grouped_data) # using Seaborn to create a bar plot 
plt.title('State-wise Sales Analysis') 
plt.xlabel('State')
plt.ylabel('Sales')
plt.xticks(rotation=45) #rotates the state names on the x-axis by 45 degrees. This will help us read the graph more clearly since there are many values. 
plt.show()



if 'Unit' in df.columns: #checking if 'Unit' column exists again to avoid crashing 
    plt.figure(figsize=(12, 6))
    sns.barplot(x='State', y='Unit', data=grouped_data) # Height = total units sold as calculate in the grouped_data earlier
    plt.title('State-wise Units Sold Analysis')
    plt.xlabel('State')
    plt.ylabel('Units Sold')
    plt.xticks(rotation=45)
    plt.show()



plt.figure(figsize=(12, 6))
sns.lineplot(x='Date', y='Sales', data=df)
plt.title('Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.xticks(rotation=45)
plt.show()



plt.figure(figsize=(12, 6))
sns.boxplot(x='State', y='Sales', data=df)
plt.title('Box Plot of Sales by State')
plt.xlabel('State')
plt.ylabel('Sales')
plt.xticks(rotation=45)
plt.show()



plt.figure(figsize=(12, 6))
sns.displot(df['Sales'], kde=True)
plt.title('Distribution of Sales')
plt.xlabel('Sales')
plt.ylabel('Density')
plt.show()



# Saving the report as a Jupyter Notebook:

import nbformat as nbf # importing the nbformat module as nbf as this will let us create and manipulate Jupyter Notebook
nb = nbf.v4.new_notebook() # creates a new empty Jupyter notebook object using version 4 format for .ipynb files. 

nb.cells = [ # the following will a new code block or cell in the notebook for our program
    nbf.v4.new_code_cell("# Load the dataset\nimport pandas as pd\nimport numpy as np\nimport seaborn as sns\nimport matplotlib.pyplot as plt\nfrom sklearn.preprocessing import MinMaxScaler\ndf = pd.read_csv(r'C:\\Users\\valen\\OneDrive\\Desktop\\AusApparalSales4thQrt2020.csv')\ndf.head()"),
    nbf.v4.new_code_cell("# Check for missing values\ndf.isna().sum()"),
    nbf.v4.new_code_cell("# Check for incorrect data types\ndf.dtypes"),
    nbf.v4.new_code_cell("# Convert 'Sales' and 'Unit' columns to numeric, if they are not already\ndf['Sales'] = pd.to_numeric(df['Sales'], errors='coerce')\nif 'Unit' in df.columns:\n    df['Unit'] = pd.to_numeric(df['Unit'], errors='coerce')"),
    nbf.v4.new_code_cell("# Fill missing values with the mean of the respective columns\ndf['Sales'] = df['Sales'].fillna(df['Sales'].mean())\nif 'Unit' in df.columns:\n    df['Unit'] = df['Unit'].fillna(df['Unit'].mean())"),
    nbf.v4.new_code_cell("# Normalize the data using Min-Max normalization\nscaler = MinMaxScaler()\ncols_to_normalize = ['Sales']\nif 'Unit' in df.columns:\n    cols_to_normalize.append('Unit')\nnormalized_data = scaler.fit_transform(df[cols_to_normalize])\nnormalized_df = pd.DataFrame(normalized_data, columns=cols_to_normalize)\nnormalized_df.head()"),
    nbf.v4.new_code_cell("# GroupBy analysis\ngrouped_data = df.groupby('State').agg({'Sales': 'sum'})\nif 'Unit' in df.columns:\n    grouped_data['Unit'] = df.groupby('State')['Unit'].sum()\ngrouped_data = grouped_data.reset_index()\ngrouped_data.head()"),
    nbf.v4.new_code_cell("# Descriptive statistics\ndf[['Sales'] + (['Unit'] if 'Unit' in df.columns else [])].describe()"),
    nbf.v4.new_code_cell("# Identify the group with the highest and lowest sales\nhighest_sales_group = df.loc[df['Sales'].idxmax()]\nlowest_sales_group = df.loc[df['Sales'].idxmin()]\nhighest_sales_group, lowest_sales_group"),
    nbf.v4.new_code_cell("# Convert 'Date' column to datetime if not already\ndf['Date'] = pd.to_datetime(df['Date'], errors='coerce')"),
    nbf.v4.new_code_cell("# Generate weekly, monthly, and quarterly reports\nweekly_report = df.resample('W', on='Date').sum().reset_index()\nmonthly_report = df.resample('ME', on='Date').sum().reset_index()\nquarterly_report = df.resample('QE', on='Date').sum().reset_index()\nweekly_report.head(), monthly_report.head(), quarterly_report.head()"),
    nbf.v4.new_code_cell("# Data visualization\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nplt.figure(figsize=(12, 6))\nsns.barplot(x='State', y='Sales', data=grouped_data)\nplt.title('State-wise Sales Analysis')\nplt.xlabel('State')\nplt.ylabel('Sales')\nplt.xticks(rotation=45)\nplt.show()"),
    nbf.v4.new_code_cell("if 'Unit' in df.columns:\n    plt.figure(figsize=(12, 6))\n    sns.barplot(x='State', y='Unit', data=grouped_data)\n    plt.title('State-wise Units Sold Analysis')\n    plt.xlabel('State')\n    plt.ylabel('Units Sold')\n    plt.xticks(rotation=45)\n    plt.show()"),
    nbf.v4.new_code_cell("plt.figure(figsize=(12, 6))\nsns.lineplot(x='Date', y='Sales', data=df)\nplt.title('Sales Over Time')\nplt.xlabel('Date')\nplt.ylabel('Sales')\nplt.xticks(rotation=45)\nplt.show()"),
    nbf.v4.new_code_cell("plt.figure(figsize=(12, 6))\nsns.boxplot(x='State', y='Sales', data=df)\nplt.title('Box Plot of Sales by State')\nplt.xlabel('State')\nplt.ylabel('Sales')\nplt.xticks(rotation=45)\nplt.show()"),
    nbf.v4.new_code_cell("plt.figure(figsize=(12, 6))\nsns.displot(df['Sales'], kde=True)\nplt.title('Distribution of Sales')\nplt.xlabel('Sales')\nplt.ylabel('Density')\nplt.show()"),
    nbf.v4.new_code_cell("# Recommendations\n\"\"\"\n1. Data Normalization: Min-Max normalization was applied to the 'Sales' (and 'Unit' if present) columns to scale data between 0 and 1.\n2. GroupBy Analysis: Aggregated sales and units by state to identify top-performing regions.\n3. Descriptive Statistics: Showed trends, central tendency, and outliers.\n4. Data Visualization: Used Seaborn for clear, informative plots.\n5. Sales Trends: Bar plots and line plots highlighted state-wise performance and sales over time.\n6. Distribution and Boxplots: Helped identify variability and skewness.\n\"\"\"")
]

with open('Sales_Analysis_Report.ipynb', 'w') as f: #opens a file called 'Sales_Analysis_Report.ipynb' in write mode. 
    nbf.write(nb, f) # This will write the notebook object into the file in .ipynb format. 

print("Sales Analysis Report has been generated and saved as 'Sales_Analysis_Report.ipynb'.")
