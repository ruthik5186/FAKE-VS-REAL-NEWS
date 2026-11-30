import pandas as pd
import numpy as np
df=pd.read_csv('C:\\Users\\itsme\\Desktop\\team-7\\players.csv')
df['Player']=df['Player'].str.capitalize()
print('Total number of records:-',len(df['Player']))
df.to_csv('C:\\Users\\itsme\\Desktop\\team-7\\players.csv')
print('------------------------')
values,count=np.unique(df['Player'],return_counts=True)
print('Records of each player:-\n')
records={}
for i,j in zip(values,count):
    print(i,':',j)
    records[i]=j
print('------------------------')
runs=np.array(df['Runs'])
print('Total number of runs by all players:-',sum(runs))
print('Average number of runs:-',runs.mean())
print('------------------------')
print('Highest runs scored by:-\n')
print(df.loc[df['Runs'].idxmax()])
print('------------------------')
player=values.copy()
run=[]
for i in player:
    run.append(df.loc[df['Player']==i]['Runs'].sum())
import matplotlib.pyplot as plt
plt.pie(run,labels=player)
plt.show()
