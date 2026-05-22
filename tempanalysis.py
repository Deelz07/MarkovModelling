import pandas as pd
import numpy as np

#2. Max temp
temptable = pd.read_csv("monthlytemp_normalised.csv")


tempdict = {'WARM':2,"NORMAL":1,"COLD":0}

count_temp = [[0 for _ in range(3)] for _ in range(3)]


print(temptable)
#Add column to categorise data the following bands
#70-110 - Low
#110 - 150 - Medium
#150+ - High

def categorise_temp(temp):
    if temp <= 17.3:
        return "COLD"
    elif temp <= 23:
        return "NORMAL"
    else:
        return "WARM"

temptable['State'] = temptable['Mean_max'].apply(categorise_temp)

#Add column to identify state transition - "Concatenate row n and row n"

temptable['Previous'] = temptable['State'].shift(1)

temptable['Concat']  = temptable['Previous']+temptable['State']

temptable.to_csv("Temperaturetransitions.csv")




#Count # of transitions from each - store in a 3*3 array
print(temptable)
print(temptable.shape)

print(count_temp)
for i in range(1,temptable.shape[0]):
    x,y = tempdict[temptable['Previous'][i]],tempdict[temptable['State'][i]]
    count_temp[x][y]+=1
    pass

print(count_temp)
prob_temp = np.array([[count_temp[i][j]/sum(count_temp[i]) for j in range(3)] for i in range(3)])
print(prob_temp)


probabilities = pd.DataFrame(prob_temp,columns = ["Low","Medium","High"])

eigenvalues, eigenvectors = np.linalg.eig(probabilities.T)

# Find the index of the eigenvalue closest to 1
idx = np.argmin(np.abs(eigenvalues - 1.0))

# Extract the corresponding eigenvector and take the real part
stationary = eigenvectors[:, idx].real

# Normalize the vector so that its components sum to 1 (probabilities)
stationary = stationary / np.sum(stationary)

print("\n--- Stationary Distribution (\u03c0) ---")
print(stationary)


result = stationary @ prob_temp
print(f"The value after multiplying is {result}")
probabilities.to_csv("temp_pr.csv",index = False)


#Section 2 - Normalised values
def categorise_normtemp(temp):
    if temp <= -0.57:
        return "COLD"
    elif temp <= 0.48:
        return "NORMAL"
    else:
        return "WARM"
    

    
temptable['State'] = temptable['Normalised'].apply(categorise_normtemp)

#Add column to identify state transition - "Concatenate row n and row n"

temptable['Previous'] = temptable['State'].shift(1)

temptable['Concat']  = temptable['Previous']+temptable['State']


