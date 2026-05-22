import pandas as pd
import numpy as np

#1. Roaddeath
roaddeathtable = pd.read_csv("fatalities_data_2010.csv")


statedict = {'HIGH':2,"MEDIUM":1,"LOW":0}

count = [[0 for _ in range(3)] for _ in range(3)]


print(roaddeathtable)
#Add column to categorise data the following bands
#70-95- Low
#95-110 - Medium
#110+ - High

def categorise(death_count):
    if death_count <= 96:
        return "LOW"
    elif death_count <= 106:
        return "MEDIUM"
    else:
        return "HIGH"

roaddeathtable['State'] = roaddeathtable['Total Fatality'].apply(categorise)

#Add column to identify state transition - "Concatenate row n and row n"

roaddeathtable['Previous'] = roaddeathtable['State'].shift(1)

roaddeathtable['Concat']  = roaddeathtable['Previous']+roaddeathtable['State']




#Count # of transitions from each - store in a 3*3 array
print(roaddeathtable)
print(roaddeathtable.shape)

print(count)
for i in range(1,roaddeathtable.shape[0]):
    x,y = statedict[roaddeathtable['Previous'][i]],statedict[roaddeathtable['State'][i]]
    count[x][y]+=1
    pass

print(count)
prob = np.array([[count[i][j]/sum(count[i]) for j in range(3)] for i in range(3)])
print(prob)

probabilities = pd.DataFrame(prob,columns = ["Low","Medium","High"])

eigenvalues, eigenvectors = np.linalg.eig(probabilities.T)

# Find the index of the eigenvalue closest to 1
idx = np.argmin(np.abs(eigenvalues - 1.0))

# Extract the corresponding eigenvector and take the real part
stationary = eigenvectors[:, idx].real

# Normalize the vector so that its components sum to 1 (probabilities)
stationary = stationary / np.sum(stationary)

print("\n--- Stationary Distribution (\u03c0) ---")
print(stationary)


result = stationary @ prob
print(f"The value after multiplying is {result}")
probabilities.to_csv("Mortality_pr.csv",index =False)

