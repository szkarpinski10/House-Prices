# %%
import pandas as pd 
import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
from IPython.display import display

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# %%
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.hist(train['SalePrice'],bins=50,edgecolor='black')
plt.title('rozklad cen przed log')
plt.xlabel('cena')
plt.ylabel('liczba domow')
plt.show()
# %%
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.hist(np.log1p(train['SalePrice']),bins=50,edgecolor='black')
plt.title('rozklad cen po log')
plt.xlabel('cena')
plt.ylabel('liczba domow')
plt.show()

# %%
target=np.log1p(train['SalePrice'].values)
all_data=pd.concat([train.drop("SalePrice",axis=1),test],ignore_index=True)
display(all_data)

# %%
all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
all_data['TotalBath'] = (all_data['FullBath'] + 0.5 * all_data['HalfBath'] +
                          all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath'])
all_data['Age'] = all_data['YrSold'] - all_data['YearBuilt']
all_data['RemodelAge'] = all_data['YrSold'] - all_data['YearRemodAdd']
all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + all_data['EnclosedPorch'] + 
                             all_data['3SsnPorch'] + all_data['ScreenPorch'])
all_data['HasPool'] = (all_data['PoolArea'] > 0).astype(int)
all_data['HasGarage'] = (all_data['GarageArea'] > 0).astype(int)
all_data['HasBsmt'] = (all_data['TotalBsmtSF'] > 0).astype(int)
display(all_data)


null_pct = all_data.isnull().sum() / len(all_data)
cols_to_drop = null_pct[null_pct > 0.8].index
all_data = all_data.drop(cols_to_drop, axis=1)
num_cols = all_data.select_dtypes(include=['int64', 'float64']).columns
cat_cols = all_data.select_dtypes(include=['object']).columns
preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), num_cols),
    ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), cat_cols)
])





# %%
