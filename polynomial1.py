import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt



x = np.linspace(-20,20,1000)
y = 7*x**4 - 4*x**3 -x + 6

#normalization

x = (x-x.min())/(x.max()-x.min())
x = 2*x-1
y = (y-y.min())/(y.max()-y.min())
y = 2*y-1

x = x.reshape(-1,1)
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.1,random_state = 42)
x_train,x_val,y_train,y_val = train_test_split(x_train,y_train,test_size = 0.1,random_state = 42)

model = Sequential()
model.add(Dense(32,activation ='relu',input_shape = (1,)))
model.add(Dense(64,activation = 'relu'))
model.add(Dense(128,activation = 'relu'))
model.add(Dense(1))

model.compile(optimizer = 'Adam',loss='mse', metrics=['mae'])
model.summary()

history =model.fit(x_train,y_train,epochs = 30,validation_data = (x_val,y_val))

test_lost,test_mae = model.evaluate(x_test,y_test)

print(test_mae)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['train','valitadion'])
plt.show()


