import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Dense,Flatten
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adagrad



(x_train,y_train),(x_test,y_test) = mnist.load_data()

odd =[1,3,5,7,9]
train_filter = np.isin(y_train,odd)
test_filter = np.isin(y_test,odd)

x_train,y_train = x_train[train_filter],y_train[train_filter]
x_test,y_test =x_test[test_filter],y_test[test_filter]

map_level ={1:0,3:1,5:2,7:3,9:4}

y_train = np.array([map_level[i] for i in y_train])
y_test =  np.array([map_level[i] for i in y_test])
x_train = x_train/255.0
x_test = x_test/255.0

x_train =x_train.reshape(-1,28,28,1)

x_test =x_test.reshape(-1,28,28,1)


model = Sequential()
model.add(Conv2D(32,(3,3),activation = 'relu',input_shape =(28,28,1)))
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(64,(3,3),activation = 'relu'))
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(128,(3,3),activation = 'relu'))
model.add(Flatten())
model.add(Dense(64,activation ='relu'))
model.add(Dense(5,activation = 'softmax'))

model.compile(optimizer=Adagrad(0.003),loss =
'sparse_categorical_crossentropy',metrics= ['accuracy'])

checkpoint = ModelCheckpoint(
"best_model.h5",
monitor ='val_loss',
save_best_only =True
)

history = model.fit(x_train,y_train,epochs =10,batch_size =32,validation_split = 0.15,callbacks = [checkpoint],verbose =1)

model.layers[0].trainable =False
model.layers[2].trainable =False
model.layers[4].trainable =False
model.compile(optimizer=Adagrad(0.003),loss = 'sparse_categorical_crossentropy',metrics= ['accuracy'])

history = model.fit(x_train,y_train,epochs =20,batch_size =32,validation_split = 0.15,callbacks = [checkpoint],verbose =1)




index = 5
lebel_map ={0:1,1:3,2:5,3:7,4:9}

predict_level = np.argmax(model.predict(x_test[index].reshape(1,28,28,1)))
plt.imshow(x_test[index].reshape(28,28),cmap ='gray')
plt.title(f"predict:{lebel_map[predict_level]}")

plt.show();




print(model.evaluate(x_test,y_test))
