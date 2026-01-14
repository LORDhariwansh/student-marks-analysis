import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('data/students.csv')

# Check columns
print(df.columns)

# Clean data
df.drop_duplicates(inplace=True)

# Correct column names
marks_columns = ['math', 'science', 'english']

df[marks_columns] = df[marks_columns].astype(np.int16)

# Feature engineering
df['total_marks'] = df[marks_columns].sum(axis=1)
df['average_marks'] = df['total_marks'] / len(marks_columns)

# Grade logic
def grade_student(avg):
    if avg >= 90:
        return 'A'
    elif avg >= 75:
        return 'B'
    elif avg >= 60:
        return 'C'
    elif avg >= 45:
        return 'D'
    else:
        return 'F'

df['grade'] = df['average_marks'].apply(grade_student)

# Top students
print(df.sort_values(by='average_marks', ascending=False).head(3))

# Weak students
print(df[df['average_marks'] < 50])

# Subject averages
print(df[marks_columns].mean())

# NumPy usage
marks_array = df[marks_columns].values
print(np.mean(marks_array, axis=0))
print(np.max(marks_array, axis=1))

# Attendance label
df['attendance_status'] = np.where(df['attendance'] < 75, "low", "satisfactory")

# Grade distribution
print(df.groupby('grade').size())

# Attendance vs performance
print(
    df.groupby(
        pd.cut(df['attendance'], bins=[0,50,75,100], labels=['low','medium','high'])
    )['average_marks'].mean()
)

# Visualization
df.groupby('name')['average_marks'].mean().plot(kind='bar')
plt.ylabel('Average Marks')
plt.title('Average Marks by Student')
plt.show()

plt.scatter(df['attendance'], df['average_marks'])
plt.xlabel('Attendance %')
plt.ylabel('Average Marks')
plt.title('Attendance vs Performance')
plt.show()

# Risk level
df['risk_level'] = np.where(
    (df['attendance'] < 60) & (df['average_marks'] < 50), 'High',
    np.where((df['attendance'] < 75) | (df['average_marks'] < 60), 'Medium', 'Low')
)

# Export
df.to_csv("reports/final_report.csv", index=False)
