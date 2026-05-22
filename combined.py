import pandas as pd
roaddeathtable = pd.read_csv("fatalities_data_2010.csv")
temptable = pd.read_csv("monthlytemp_2010.csv")

temptable = temptable.drop(columns = ['Year','Month'])

mergedtable = pd.concat([roaddeathtable,temptable],axis = 1)

# finalmerged = mergedtable.drop(columns=['Year', 'column_B', 'column_C'])

print(mergedtable)


statedict = {'COLDHIGH':2,"COLDMEDIUM":1,"COLDLOW":0,
             'NORMALHIGH':5,"NORMALMEDIUM":4,"NORMALLOW":3,
             'WARMHIGH':8,"WARMMEDIUM":7,"WARMLOW":6}

count = [[0 for _ in range(9)] for _ in range(9)]


# print(temptable)
# #Add column to categorise data the following bands
# #70-110 - Low
# #110 - 150 - Medium
# #150+ - High

def categorise_temp(temp):
    if temp <= 17.3:
        return "COLD"
    elif temp <= 23:
        return "NORMAL"
    else:
        return "WARM"

def categorise_death(death_count):
    if death_count <= 96:
        return "LOW"
    elif death_count <= 106:
        return "MEDIUM"
    else:
        return "HIGH"

mergedtable['Tempstate'] = mergedtable['Mean_max'].apply(categorise_temp)
mergedtable['Deathstate'] = mergedtable['Total Fatality'].apply(categorise_death)

mergedtable['State'] = mergedtable['Tempstate'] +mergedtable['Deathstate']



# #Add column to identify state transition - "Concatenate row n and row n"

mergedtable['Previous'] = mergedtable['State'].shift(1)

mergedtable['Concat']  = mergedtable['Previous']+mergedtable['State']

mergedtable.to_csv()


print(mergedtable)

# #Count # of transitions from each - store in a 3*3 array
print(mergedtable)
print(mergedtable.shape)

print(count)
for i in range(1,temptable.shape[0]):
    x,y = statedict[mergedtable['Previous'][i]],statedict[mergedtable['State'][i]]
    count[x][y]+=1
    pass

print(count)
prob = [[count[i][j]/sum(count[i]) for j in range(9)] for i in range(9)]
print(prob)

res = 0
for i in range(9):
    res += sum(count[i])
    print(sum(count[i]))

print(res)


probabilities = pd.DataFrame(prob,columns = ["CL","CM","CH","NL","NM","NH","WL","WM","WH"])

probabilities.to_csv("combined_true.csv",index = False)

# print(sum(sum(count[i]) for _ in range(9)))



