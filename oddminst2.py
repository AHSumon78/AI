import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Dense,Flatten
from tensorflow.keras.optimizers import Adagrad
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.datasets import mnist


(xTrain,yTrain),(xTest,yTest) = mnist.load_data()

odd = [1,3,5,7,9]

trainFilter = np.isin(yTrain,odd)
testFilter = np.isin(yTest,odd)

xTrain,yTrain = xTrain[trainFilter],yTrain[trainFilter]
xTest,yTest = xTest[testFilter],yTest[testFilter]

map_label = {1:0,3:1,5:2,7:3,9:4}


yTrain = np.array([map_label[x] for x in yTrain])
yTest = np.array([map_label[x] for x in yTest])

xTrain = xTrain/255.0
xTest = xTest/255.0

xTrain = xTrain.reshape(-1,28,28,1)
xTest = xTest.reshape(-1,28,28,1)

model = Sequential()

model.add(Conv2D(32,(3,3),activation ='relu',input_shape=(28,28,1)))
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(64,(3,3),activation ='relu'))
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(128,(3,3),activation ='relu'))
model.add(Flatten())
model.add(Dense(64,activation ='relu'))
model.add(Dense(5,activation = 'softmax'))

model.compile(optimizer = Adagrad(0.003),loss = 'sparse_categorical_crossentropy',metrics=['accuracy'])
model.summary()
checkpoint = ModelCheckpoint("best_model2.h5",monitor = 'val_accuracy',save_best_only =True)

history = model.fit(xTrain,yTrain,epochs =10,batch_size =32,validation_split = 0.15,callbacks =[checkpoint])

model.layers[0].trainable =False
model.layers[2].trainable =False
model.layers[4].trainable =False

model.compile(optimizer = Adagrad(0.003),loss = 'sparse_categorical_crossentropy',metrics=['accuracy'])
history = model.fit(xTrain,yTrain,epochs =10,batch_size =32,validation_split = 0.15,callbacks =[checkpoint])

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.legend(['train','validation'])
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title("validation vs train")
plt.show()






