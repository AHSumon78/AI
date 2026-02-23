import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Dense,Flatten
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_model():
	model = Sequential()
	model.add(Conv2D(32,(3,3),activation = 'relu' ,input_shape=(28,28,1)))
	model.add(MaxPooling2D(pool_size=(3,3),strides=(1,1)))
	model.add(Conv2D(64,(3,3),activation = 'relu' ))
	model.add(MaxPooling2D(pool_size=(3,3),strides=(1,1)))
	model.add(Flatten())
	model.add(Dense(64,activation = 'relu'))
	model.add(Dense(10,activation ='softmax'))
	
	model.compile(optimizer = 'Adam',loss ='sparse_categorical_crossentropy',metrics = ['accuracy'])
	return model

(x_train,y_train),(x_test,y_test) = mnist.load_data();
x_train = x_train.reshape(-1,28,28,1)
x_test = x_test.reshape(-1,28,28,1)

x_train = x_train/255.0
x_test = x_test/255.0



model1 = create_model()
history1 = model1.fit(x_train,y_train,epochs=5,validation_data = (x_test,y_test))

datagen = ImageDataGenerator(rotation_range =10,width_shift_range = 0.1,height_shift_range =0.1)
datagen.fit(x_train)

model2 = create_model()

history2 = model2.fit(datagen.flow(x_train,y_train,batch_size=32),epochs =5,validation_data =(x_test,y_test))

plt.plot(history1.history['val_accuracy'])
plt.plot(history2.history['val_accuracy'])
plt.legend(['original','augmented'])
plt.xlabel('Epoch')
plt.ylabel('Val_accuracy')
plt.grid(True)
plt.show()




