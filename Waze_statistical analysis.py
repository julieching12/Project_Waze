"""
The goal of the project: to develop a machine learning to predict user churn.

At this stage, the leadership team requests a new deliverable be added to the initial project scope - a statistical
analysis of ride data based on device type, i.e. to analyze the relationship between mean amount of rides and device
type which drivers use to interact with Waze application.

To be specific, leadership wants to know if there is a statistically significant difference in mean amount of rides
between iPhone® users and Android™ users.

Based on this requirement, a two-sample t-test is suitable for this statistical analysis. Below is the steps of
conducting such hypothesis testing.
"""

# Import any relevant packages or libraries
import pandas as pd
from scipy import stats

# Load dataset into dataframe
df = pd.read_csv('waze_dataset.csv')

# For analysis convenience, turn device label into an integer; creating a new variable is ideal in order not to over-
# write origianl data.
# 1. Create `map_dictionary`
map_dictionary = {'iPhone': 1, 'Android': 2}

# 2. Create new `device_type` column and map the new column to the dictionary, then show the top data
df['device_type'] = df['device'].map(map_dictionary)
df['device_type'].head(10)

# Computer descriptive statistics to have a quick overview on mean rides for each groups
df.groupby('device_type')['drives'].mean()
# output: device_type
# 1    67.859078
# 2    66.231838
# Name: drives, dtype: float64

# Set Hypothesis test
# 1. State the null hypothesis and the alternative hypothesis
# H0: There is no difference in average number of drives between drivers who use iPhone and drivers who use Androids.
# Ha: There is a difference in average number of drives between drivers who use iPhone and drivers who use Androids.

# 2. Choose a significance level
# 5%

# 3. Find the p-value
# Isolate the `drives` column for iPhone users.
iphone_drives = df[df['device_type'] == 1]['drives']
# Isolate the `drives` column for Android users.
android_drives = df[df['device_type'] == 2]['drives']
# Perform the t-test
stats.ttest_ind(a=iphone_drives, b=android_drives, equal_var=False)
# output: Ttest_indResult(statistic=1.4635232068852353, pvalue=0.1433519726802059)

# 4. Reject or fail to reject the null hypothesis
"""The p-value is larger than the chosen significance level, we fail to reject the null hypothesis and conclude that
there is not a statistically significant difference in the average number of drives between drivers who use iPhones
and drivers who use Androids."""

# 5. Business Insight and recommendations
"""
The key business insight is that drivers who use iPhone and drivers who use Android devices have similar average number 
of drives. Potentical possible next step is to explore more on what other factors might influence the number of drives, 
and we can run additional hypothesis tests to find out more user behavior. Did any other factors cause churn, such as 
changes on user interface for Waze app, etc.
"""
