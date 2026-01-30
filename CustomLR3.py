#----PLOATING DATA(PRIDECTED) USING  MATPLOATLIB----#

import numpy as np
import matplotlib.pyplot as plt

# df = pd.read_csv("data\data.csv" , header  = None)
# # print(df.shape)

# column = df.iloc[:,0]
# print(column)
# print(column.shape)


# data = np.genfromtxt("Data//data.csv", delimiter=",")
# #print(data.shape) ##(100, 2)

# X= data[:, [0]] ##Features
# #print(X.shape)  ##(100, 1) ==> 2D list

# y= data[:, 1]   ##Labels
# #print(y.shape)  ##(100,) ==> 1D list

X = np.array([8,10,11,14,5])
# # Load labels
y = np.array([4,2,21,31,23])

plt.scatter(X,y , color = "black")
plt.xlabel("Hours",color = "red")
plt.ylabel("Marks", color = "cyan")
plt.title("expected marks vs hours of studing",fontsize=25,color="red")
plt.show()

learning_rate=0.00008
max_ltr = 1000#hyper parameter
##training model
##hypothesis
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
    losses =[]
    for i in range(max_Itr):
        dm,db=gradient(X,y,m,b)
        m-=lerning_rate*dm
        b-=lerning_rate*db
        # print("m=",m)
        # print("b=",b)
        loss_value=loss(X,y,m,b)
        # print("LOSS=",loss_value)
        losses.append(loss_value)
    return m,b,losses

     
m,b,losses=greadient_descent(X,y,learning_rate,max_ltr)
print("slope(m) =",m)
print("intersect=",b)

plt.plot(losses)
plt.title("LOSS")
plt.xlabel("Number of itteration",fontsize=14)
plt.ylabel("loss value",fontsize=14)
plt.show()