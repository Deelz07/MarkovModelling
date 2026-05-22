import pandas as pd
import numpy as np

roaddeath = pd.read_csv("mortality_pr.csv")

temp = pd.read_csv("temp_pr.csv")

# roaddeath = roaddeath.drop(columns=['Unnamed'])
# temp = temp.drop(columns=['Unnamed'])

print(roaddeath)
print(temp)

#Convert to numpy arrays
roaddeath_array = roaddeath.to_numpy()
temp_array = temp.to_numpy()



print(roaddeath_array)
print(temp_array)

#Apply kronecker product
kron_result = np.kron(temp_array,roaddeath_array)

print("\nKronecker Product Shape:", kron_result.shape)
print(kron_result)


kron_df = pd.DataFrame(kron_result,columns = ["CL","CM","CH","NL","NM","NH","WL","WM","WH"])

print(kron_df)

kron_df.to_csv("independantjoint.csv",index = False)


# np.savetxt("independantjoint.csv",kron_result,delimiter = ",",fmt="%.4f")