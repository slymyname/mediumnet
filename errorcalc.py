import pandas as pd
import numpy as np
import os
import math
import matplotlib.pyplot as plt
df= pd.read_csv('final_temperatures_fom.csv')
df1= pd.read_csv('final_temperatures_gnn.csv')
df_error = pd.DataFrame(columns=['Node_no','Error'])
df_error['Error'] = abs(df['temperature'] - df1['temperature'])
df_error['Node_no'] = df['node_number']
df_error.to_csv('error.csv', index=False)
print(df_error)
plt.figure(figsize=(10,6))
plt.plot(df_error['Node_no'], df_error['Error'], marker='o', linestyle='-', color='b')
plt.show()