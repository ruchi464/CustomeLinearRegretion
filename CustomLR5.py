# Custom Linear Regression from Scratch #
#----USING BATCH,STOCHASTIC AND MINI-BATCH GRADIENT DESCENT----#
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.preprocessing import normalize
data = np.genfromtxt("data/home.txt", delimiter=',')
# print(data.shape)             ## (47, 3)


# print(X)
# print(X.shape)          ## (47, 2)
# print(y)
# print(y.shape)          ## (47, 1)

#X.shape         ## (47, 2)
#y.shape         ## (47, 1) 
#X.shape[0]    ## 47
#X.shape[1]    ## 2

# min_max_scaler=preprocessing.MinMaxScaler()
# scaled_X=min_max_scaler.fit_transform(X)
# print(scaled_X.shape)                 ##(47, 2)
# scaled_y=min_max_scaler.fit_transform(y)
# print(scaled_y.shape)                 ##(47, 1)
  
data= normalize(data,axis=0)
# print(data[:5])
# print(data.shape)         
#               ##(47, 3)
X= data[:,[0,1]]      ## Features
y=data[:,[2]]  
## HYPER PARAMETER #

##batch gradient descent##
learning_rate=0.09
max_itr=500

##stochastic gradient descent##
s_learning_rate=0.06
s_max_itr=500

##mini-batch gradient descent##
mb_lerning_rate=0.09
mb_max_itr=1
batch_size=16




# temp_X=(np.ones(data.shape[1])) 
# print(temp_X)                   ## [1. 1. 1.]
# print(temp_X.shape)             ## (3,)

temp_X=np.ones([X.shape[0],X.shape[1]+1])
# print(temp_X.shape)               ## (47, 2)
# print(temp_X[:5])                 
'''
[[1. 1. 1.]
 [1. 1. 1.]
 [1. 1. 1.]
 [1. 1. 1.]
 [1. 1. 1.]]
'''
# temp_X = np.ones((X1.shape[0], 3))
# temp_X[:, 1:2] = X1
# temp_X[:, 2:3] = X2
# print(temp_X[:5])

temp_X[:,1:]=X
# print(temp_X[:5])

theta=np.zeros((X.shape[1]+1,1))
s_theta=np.zeros((X.shape[1]+1,1)) ##3*1
mb_theta=np.zeros((X.shape[1]+1,1))
# print(theta)
# print(theta.shape)                ## (3, 1)
# print(temp_X.shape)            ## (47, 3)

#so we can do multiplication now 47*3 cross 3*1 ==>47*1
# print(np.matmul(temp_X,theta))  ## shows 47 zeros
# print(np.matmul(temp_X,theta).shape)  ## (47, 1)

##HYPOTHESIS
def h(theta,X):
    temp_X=np.ones((X.shape[0],X.shape[1]+1))
    temp_X[:,1:]=X
    return np.matmul(temp_X,theta)#return mat is 47*1(derrived y_hat)


def loss(X,y,theta):
    y_hat=h(theta,X)
    return np.average(np.square(y-y_hat))

def gradient(theta,X,y):
    temp_X=np.ones((X.shape[0],X.shape[1]+1))
    temp_X[:,1:]=X
    d_theta=np.average((h(theta,X)-y)*temp_X,axis=0)
    # print("d_theta: ",d_theta)
    # print(d_theta.shape)
    d_theta= d_theta.reshape(d_theta.shape[0],1)
    # print(d_theta.shape)
    return d_theta #reshaping to 3*1

               #----batch gradient descent----#

print("\n ----Batch Gradient Descent---- \n")
def gradient_descent(theta, X, y, learning_rate, max_itr,gap):
    cost=np.zeros(max_itr)

    for i in range(max_itr):
        d_theta = gradient(theta, X, y)
        theta = theta - learning_rate * d_theta
        # print(theta)
        cost[i] = loss(X, y, theta)
        # if i % gap == 0:
        #    print(f"Iteration {i}: Loss = {loss(X, y, theta)}")
    return theta,cost


# theta,cost=gradient_descent(theta,X,y,learning_rate,max_itr,100)
# print("final theta [Batch Gradient]:",theta)
# print("final cost:",cost)

                 #----stochastic gradient descent----#
print("\n ----Stochastic Gradient Descent---- \n")
def stochastic_gradient_descent(theta, X, y, learning_rate, max_itr,gap):
  cost=np.zeros(max_itr)
  for i in range(max_itr):
      for j in range(X.shape[0]): #x.shap[0]= 47
          d_theta=gradient(theta,X[j,:].reshape(1,X.shape[1]),y[j,:].reshape(1,1)) 
        #   print(y[j,:].reshape(1,y.shape[1]).shape)  ## (1, 1)
          theta=theta-learning_rate*d_theta
      cost[i]=loss(X,y,theta)
    #   if i % gap == 0:
        #   print(f"Iteration {i}: Loss = {loss(X, y, theta)}") 
  return theta,cost

# s_theta,s_cost=stochastic_gradient_descent(s_theta,X,y,s_learning_rate,s_max_itr,1)
# print("final theta [Stochastic gradient]:",s_theta)
# # print("final cost from SGD:",s_cost)
                  #----mini batch gradient descent----#
print("----Mini batch gradient descent----")
def mb_gradient_decesnt(theta,X,y,lerning_rate,max_itr,gap):
    cost=np.zeros(max_itr)
    
    return
    
mb_theta,mb_cost=mb_gradient_decesnt(mb_theta,X,y,mb_lerning_rate,mb_max_itr,100)

# #plotting cost vs iterations
# fig,ax=plt.subplots()
# ax.plot(np.arange(max_itr),cost,"r")
# ax.plot(np.arange(s_max_itr),s_cost,"b")
# ax.legend(loc='upper right',
#           labels=['batch gradient descent','stochastic gradient decent'])
# ax.set_xlabel("Iterations")
# ax.set_ylabel("Cost")#loss
# ax.set_title("Error vs Tranning approach")
# plt.show()







