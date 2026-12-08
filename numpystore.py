import numpy as np
import pandas as pd
import csv

matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])

# Build a clean multiline string with actual newline characters
rows = ['[' + ', '.join(map(str, row)) + ']' for row in matrix]
matrix_str = '[\n ' + ',\n '.join(rows) + '\n]'

# Wrap in DataFrame
df = pd.DataFrame({'matrix': [matrix_str]})

# Save to CSV – quoting is essential here
df.to_csv('matrix_multiline.csv', index=False, quoting=csv.QUOTE_ALL, line_terminator='\n')
