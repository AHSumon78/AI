import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

x = np.linspace(-20,20,1000)
y = 5*x**3-10*x**2-20*x +10

x = (x-x.min())/(x.max()-x.min())
x= 2*x -1;
y = (y-y.min())/(y.max()-y.min())
y =2*y -1
x =x.reshape(-1,1)
xtrain,xtest,ytrain,ytest = train_test_split(x,y,test_size = 0.05,random_state =42)
xtrain,xval,ytrain,yval = train_test_split(xtrain,ytrain,test_size = 0.05,random_state =42)

model = Sequential()
model.add(Dense(32,activation = 'relu',input_shape = (1,)))
model.add(Dense(64,activation ='relu'))
model.add(Dense(128,activation ='relu'))
model.add(Dense(1))

model.compile(optimizer ='Adam',loss='mse',metrics=['accuracy'])
model.summary()

history = model.fit(xtrain,ytrain,epochs=2,validation_data =(xval,yval))

predict = model.predict(xtest)

plt.scatter(xtest,ytest)
plt.scatter(xtest,predict)
plt.legend(['true','predict'])
plt.show()

