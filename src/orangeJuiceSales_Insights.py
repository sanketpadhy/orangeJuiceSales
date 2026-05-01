
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# !pip install https://github.com/pandas-profiling/pandas-profiling/archive/master.zip
from pandas_profiling import ProfileReport
# !pip install statsmodels==0.10.0
import statsmodels.api as sm
import seaborn as sns


# In[3]:


df_orange = pd.read_csv('Orange_Juice.csv')
del df_orange['OR']
df_orange_raw = pd.read_csv('Orange_Juice.csv')


# In[4]:


# GENERATION OF PANDAS PROFILE REPORT FOR EXPLORATORY DATA ANALYSIS

# !jupyter notebook --NotebookApp.iopub_data_rate_limit=1.0e10
profile = ProfileReport(df_orange, title='Orange Case Study - Profiling Report', explorative=True)
profile.to_file("Orange_Profile_Report.html")


# In[5]:


df_orange['revenue']=df_orange['basepricepergal']*df_orange['ojvol']


# In[6]:


# Correlation Graph Calculation
plt.rcParams["figure.figsize"] = (12,8)
corr = df_orange.corr()
sns.heatmap(corr, xticklabels=corr.columns, yticklabels=corr.columns, annot=True, cmap=sns.diverging_palette(220, 20, as_cmap=True))
plt.show()


# In[6]:


df_orange['yr_wk']=df_orange['yr']*100+df_orange['Wk']
df_orange.sort_values(by=['yr_wk'], inplace=True)
df_orange.reset_index(drop=True, inplace=True)
df_orange.set_index(df_orange['yr_wk'])
df_orange.head()


# In[7]:


sns.pairplot(df_orange)
plt.show()


# In[8]:


#Trend and Seasonal Components
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
decomposition = seasonal_decompose(df_orange['ojvol'], period=52)
decomposition.plot()


# In[10]:


# Variable Importance Calculation using Random Forest Regressor
# Setting X and y variables
X = df_orange.loc[:, df_orange.columns != 'ojvol']
y = df_orange['ojvol']
# Building Random Forest model
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error as mae
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=0)
model = RandomForestRegressor(random_state=1)
model.fit(X_train, y_train)
pred = model.predict(X_test)
# Visualizing Feature Importance
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
feat_importances.nlargest(25).plot(kind='barh',figsize=(10,10))
plt.show()


# In[13]:


# TIME vs SALES CURVE

colors = (0.2,0.6,0.3)
area = np.pi*20
plt.rcParams["figure.figsize"] = (10,5)
plt.scatter(df_orange['yr_wk'], df_orange['ojvol'],s=area, c=colors, alpha=0.5)
plt.title('Orange: Year-Week vs Sales')
plt.xlabel('Year_Week')
plt.ylabel('Sales')
plt.show()


# In[14]:


import statsmodels.api as sm

print(sm.tsa.stattools.grangercausalitytests(df_orange[['ojvol','basepricepergal']].dropna(),12)) # Causality find with first lag of basepricepergal

print(sm.tsa.stattools.grangercausalitytests(df_orange[['ojvol','temp']].dropna(),12))


# In[24]:


# New attributes created based on Granger Causality results
df_orange['temp_shift']=df_orange['temp'].shift(1)
df_orange['bp_shift']=df_orange['basepricepergal'].shift(1)
#Mean imputation of first value
df_orange.iloc[0,15]=48.7    
df_orange.iloc[0,16]=5.9


# In[16]:


# df_orange.loc[df_orange['brand2tv'] > 0.5, 'brand2tv_d'] = 0.5 
# df_orange.loc[df_orange['brand2tv'] <=0.5 , 'brand2tv_d'] = df_orange['brand2tv']


# In[17]:


# df_orange.loc[df_orange['own_brand_tv_grp'] == 0.0, 'grp'] = 0.01
# df_orange.loc[df_orange['own_brand_tv_grp'] !=0.0 , 'grp'] = df_orange['own_brand_tv_grp']
# df_orange['tvspend']=df_orange['brand2tv']+df_orange['brand1tv']
# df_orange['cpp']=df_orange['tvspend']/df_orange['grp']
# df_orange['cpp2tv']=df_orange['brand2tv']/df_orange['grp']


# In[25]:


# Create Training and Test dataset

df_train = df_orange[:156]
df_test = df_orange[156:]


# In[26]:


df_train.head(10)


# In[35]:


# OLS Regression

from statsmodels.regression import linear_model as smr


x = ['const','temp','bp_shift','basepricepergal','gasprice','brand1tv','top3pctbvap']    # Adj. R Sq 0.887
#Insignificant Variables - gasprice & brand1tv

x = ['const','temp_shift6','bp_shift','basepricepergal','top3pctbvap']    # Adj. R Sq 0.888
#Multicollinearity exists. Variable to be removed - basepricepergal

x = ['const','temp','bp_shift','top3pctbvap']    # Adj. R Sq 0.851
#Multicollinearity exists. Variable to be removed - top3pctbvap

x = ['const','temp','bp_shift']    # Adj. R Sq 0.843
#Normality of residuals effected owing to outlier data. Remove outlier and re-run OLS. # Adj. R Sq 0.889

df_train['const']=1
model_ols=smr.OLS(endog=df_train['ojvol'],exog=df_train[x])
results_ols=model_ols.fit()
print(results_ols.summary())

# basepricepergal, temp, brand2tv and nywkind are observed to be significant variables


# In[36]:


print(results_ols.params)


# In[37]:


#Normality Assumption
def calculate_residuals(model, features, label):

    predictions = model.predict(features)
    df_results = pd.DataFrame({'Actual': label, 'Predicted': predictions})
    df_results['Residuals'] = abs(df_results['Actual']) - abs(df_results['Predicted'])
    
    return df_results

def linear_assumption(model, features, label):

    print('Assumption 1: Linear Relationship between the Target and the Feature', '\n')
        
    print('Checking with a scatter plot of actual vs. predicted.',
           'Predictions should follow the diagonal line.')
    
    # Calculating residuals for the plot
    df_results = calculate_residuals(model, features, label)
    
    # Plotting the actual vs predicted values
    sns.lmplot(x='Actual', y='Predicted', data=df_results, fit_reg=False, size=7)
        
    # Plotting the diagonal line
    line_coords = np.arange(df_results.min().min(), df_results.max().max())
    plt.plot(line_coords, line_coords,  # X and y points
             color='darkorange', linestyle='--')
    plt.title('Actual vs. Predicted')
    plt.show()


# In[38]:


linear_assumption(results_ols, df_train[x], df_train['ojvol'])


# In[39]:


# Multicollinearity Test

from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_data = pd.DataFrame()
vif_data["feature"] = x
  
# calculating VIF for each feature
vif_data["VIF"] = [variance_inflation_factor(df_train.values, i)
                          for i in range(len(x))]
  
print(vif_data)


# In[40]:


def normal_errors_assumption(model, features, label, p_value_thresh=0.05):

    from statsmodels.stats.diagnostic import normal_ad
    print('Assumption 2: The error terms are normally distributed', '\n')
    
    # Calculating residuals for the Anderson-Darling test
    df_results = calculate_residuals(model, features, label)
    
    print('Using the Anderson-Darling test for normal distribution')

    # Performing the test on the residuals
    p_value = normal_ad(df_results['Residuals'])[1]
    print('p-value from the test - below 0.05 generally means non-normal:', p_value)
    
    # Reporting the normality of the residuals
    if p_value < p_value_thresh:
        print('Residuals are not normally distributed')
    else:
        print('Residuals are normally distributed')
    
    # Plotting the residuals distribution
    plt.subplots(figsize=(12, 6))
    plt.title('Distribution of Residuals')
    sns.distplot(df_results['Residuals'])
    plt.show()
    
    print()
    if p_value > p_value_thresh:
        print('Assumption satisfied')
    else:
        print('Assumption not satisfied')
        print()
        print('Confidence intervals will likely be affected')
        print('Try performing nonlinear transformations on variables')


# In[41]:


normal_errors_assumption(results_ols,df_train[x], df_train['ojvol'])


# In[34]:


#Remove Outliers and re-run OLS Regression
df_train['pred'] = results_ols.predict(df_train[x])
df_train['pred_diff']=df_train['ojvol']-df_train['pred']
df_train = df_train.drop(df_train[abs(df_train['pred_diff'])>300000].index)


# In[42]:


df_test['const']=1
df_test['pred'] = results_ols.predict(df_test[x])


# In[43]:


df_test.head(30)


# In[44]:


#Calculation of accuracy metrics for OLS

df_test['pred_diff']=df_test['ojvol']-df_test['pred']
df_test['pred_diff_sq']=df_test['pred_diff']*df_test['pred_diff']
print("MSE: ",df_test['pred_diff_sq'].mean())
mse = df_test['pred_diff_sq'].mean()
rmse = np.sqrt(mse)
print("RMSE: ",rmse)


# In[45]:



# Creating Line Graph
from matplotlib.pyplot import figure
figure(num=None, figsize=(15, 6), dpi=80, facecolor='w', edgecolor='k')
y1 = df_test['ojvol']
y2 = df_test['pred']
plt.plot(df_test['Wk'],y1, label = 'Actual')
plt.plot(df_test['Wk'],y2, label = 'Predicted')
plt.legend()
plt.show()


# In[46]:


# Time Series Prediction - ARIMA and SARIMAX


# In[47]:


# ADF Test
df_train = pd.DataFrame(df_orange_raw.ojvol[:156])
from statsmodels.tsa.stattools import adfuller
adftest = adfuller(df_train.ojvol)
adfoutput = pd.Series(adftest[0:4], index=['Test Statistic','p-value','#Lags Used','Number of Observations Used'])
for key, value in adftest[4].items():
    adfoutput['Critical Value (%s)'%key] = value
print(adfoutput)

# p-value is less than 0.05 indicating the series is non-stationary


# In[48]:


from statsmodels.tsa.arima_model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy.optimize import brute
import warnings


# In[49]:


fig = plt.figure(figsize=(12,8))
ax1 = fig.add_subplot(211)
fig = sm.graphics.tsa.plot_acf(df_train.ojvol.diff().diff().dropna(), lags=40, ax=ax1)
ax2 = fig.add_subplot(212)
fig = sm.graphics.tsa.plot_pacf(df_train.ojvol.diff().diff().dropna(), lags=40, ax=ax2)
plt.show()


# In[50]:


#Function definition for grid search of ARIMA and SARIMA 

def find_best_pdq_ARIMA(
        endog,
        grid,
        huge=float('inf'),
        measure=lambda x: x.aic,
        **kwa
        ):

    def fail(e):
        print(e)
        return huge 

    def objfunc(order):
        with warnings.catch_warnings():
            try:
                res = ARIMA(endog, order, **kwa).fit()
                r = measure(res)
            except BaseException as e:
                r = fail(e)
            except Warning as e:
                r = fail(e)
            if not np.isfinite(r):
                r = huge
            print((tuple(order), r))
            return r

    return tuple(map(int, brute(objfunc, grid, finish=None)))


def reTuple(paramsFull):
    paramsFull = list(map(int, paramsFull))
    param = paramsFull[:3]
    param_seasonal = paramsFull[3:]
    return ( tuple(param), tuple(param_seasonal) )


def find_best_pars_SARIMAX(
        endog,
        grid,
        seasonal_grid,
        huge=float('inf'),
        measure=lambda x: x.aic,
        **kwa
        ):

    def fail(e):
        print(e)
        return huge

    def objfunc(paramsFull):
        parTup = reTuple(paramsFull)
        param, param_seasonal = parTup

        with warnings.catch_warnings():
            try:
                res = SARIMAX(
                            endog,
                            order=param,
                            seasonal_order=param_seasonal,
                            **kwa
                            ).fit()
                r = measure(res)
            except BaseException as e:
                r = fail(e)
            except Warning as e:
                r = fail(e)
            if not np.isfinite(r):
                r = huge
            print( ( parTup, r) )
            return r

    fullGrid = tuple(list(grid) + list(seasonal_grid))
    return reTuple(map(int,
                       brute(objfunc, fullGrid, finish=None)))


# In[52]:



# New attributes created based on Granger Causality results
df_orange_raw['temp_shift']=df_orange_raw['temp'].shift(1)
df_orange_raw['bp_shift']=df_orange_raw['basepricepergal'].shift(1)
#Mean imputation of first value
df_orange_raw.iloc[0,14]=48.7    
df_orange_raw.iloc[0,15]=5.9

df_train = df_orange_raw[:156]
df_test = df_orange_raw[156:]
df_train.head()


# In[53]:


grid = (slice(0, 2+1), slice(0, 2+1), slice(0, 2+1))
best_order = find_best_pdq_ARIMA(df_train.ojvol, grid)
print("Best Order is: ",best_order)


# In[54]:


grid  = (slice(0, 0+1), slice(0, 2+1), slice(2, 2+1))
sgrid = (slice(0, 1+1), slice(0, 0+1), slice(0, 1+1), slice(52, 52+1))
best_order = find_best_pars_SARIMAX(df_train.ojvol.dropna().values,
                                    grid, sgrid,
                                    enforce_stationarity=False,
                                    enforce_invertibility=False)
print("SARIMAX Best Order is: ",best_order)


# In[57]:


#SARIMAX model fitting
my_order = (0, 2, 2) #ma.L2 coeff is not significant
my_order = (0, 2, 1)
my_seasonal_order = (0, 0, 1, 52) #ma.S.L52 is not significant
my_seasonal_order = (0, 0, 0, 52)
# define model
model = SARIMAX(df_train.ojvol, order=my_order, seasonal_order=my_seasonal_order, exog=df_train[['temp','bp_shift']])
res=model.fit(disp=False)
print(res.summary())


# In[58]:


yhat = res.forecast(40, exog = df_test[['temp','bp_shift']])


# In[59]:


#Calculation of accuracy metrics for OLS
df_test['pred']=yhat.values
df_test['pred_diff']=df_test['ojvol']-df_test['pred']
df_test['pred_diff_sq']=df_test['pred_diff']*df_test['pred_diff']
print("MSE: ",df_test['pred_diff_sq'].mean())
mse = df_test['pred_diff_sq'].mean()
rmse = np.sqrt(mse)
print("RMSE: ",rmse)


# In[60]:



# Creating Line Graph
from matplotlib.pyplot import figure
figure(num=None, figsize=(15, 6), dpi=80, facecolor='w', edgecolor='k')
y1 = df_test['ojvol']
y2 = df_test['pred']
plt.plot(y1, label = 'Actual')
plt.plot(y2, label = 'Predicted')
plt.legend()
plt.show()


# In[63]:


#t-test
df_ttest1 = df_orange


df_ttest2 = pd.DataFrame(df_orange.drop(df_orange[(df_orange['xmaswkind']==0) & (df_orange['easterwkind']==0) & (df_orange['nywkind']==0)].index))


# In[64]:


from scipy.stats import ttest_ind

ttest_ind(df_ttest1.ojvol, df_ttest2.ojvol)

