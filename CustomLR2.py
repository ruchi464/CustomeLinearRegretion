import numpy as np 
import matplotlib.pyplot as plt 
# Load features
X = np.array([8,10,11,14,5])
# # Load labels
y = np.array([4,2,21,31,23])

learning_rate=0.00008
max_ltr = 1000 #hyper parameter
def gradient(X,y,m,b):
    y_hat=h(X,m,b)
    # print(y_hat)
    dm=np.average((y_hat-y)*X)#xy plane we find m
    db=np.average(y_hat-y)#using b for this
    # print("dm=",dm)
    # print("db=",db)

    return dm,db


def h(X,m,b):
    # print("m=",m)
    # print("b=",b)
    return m*X+b

def loss(X,y,m,b):
    y_hat=h(X,m,b)
    return np.average(np.square(y-y_hat))

def greadient_descent(X,y,lerning_rate,max_Itr):
    m=0
    b=0
    for i in range(max_Itr):
        dm,db=gradient(X,y,m,b)
        m-=lerning_rate*dm
        b-=lerning_rate*db
        # print("m=",m)
        # print("b=",b)
        loss_value=loss(X,y,m,b)
        # print("LOSS=",loss_value)
    return m,b

     
m,b=greadient_descent(X,y,learning_rate,max_ltr)
print("slope(m) =",m)
print("intersect=",b)