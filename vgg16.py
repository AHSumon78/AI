import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten,Dense
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Resizing

(x_train,y_train),(x_test,y_test) = cifar10.load_data()

x_train = x_train[:1200]/255.0
x_test = x_test[:200]/255.0
y_train =y_train[:1200]
y_test = y_test[:200]


classes = ['Airoplane','Automotive','Bird','Cat','Deer','Dog','Frog','Horse','Ship','Truck']

base_model = VGG16(
weights ='imagenet',
include_top = False,
input_shape = (224,224,3)
)

base_model.trainable =False
model =Sequential()
model.add(Resizing(224,224))
model.add(base_model)
model.add(Flatten())
model.add(Dense(256,activation = 'relu'))
model.add(Dense(10,activation = 'softmax'))

model.compile(optimizer=Adam(),loss='sparse_categorical_crossentropy',metrics=['accuracy'])

history1 =model.fit(x_train,y_train,epochs=5,validation_data =(x_test,y_test))

model.trainable = True

for layer in base_model.layers[:-5]:
	layer.trainable =False
model.compile(optimizer=Adam(1e-5),loss='sparse_categorical_crossentropy',metrics=['accuracy'])

history2 = model.fit(x_train,y_train,epochs=10,validation_data =(x_test,y_test))

plt.plot(history1.history['val_accuracy'])
plt.plot(history2.history['val_accuracy'])
plt.legend(['before','after'])
plt.show()




