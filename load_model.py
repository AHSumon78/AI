from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test) = mnist.load_data()
odd=[1,3,5,7,9]
filter = np.isin(y_test,odd)
x_test = x_test[filter]
y_test = y_test[filter]
#x_test = x_test/255.0
#x_test =x_test.reshape(-1,28,28,1)

label_map ={0:1,1:3,2:5,3:7,4:9}

model = load_model("best_model.h5")

indexes = np.random.choice(len(x_test),20,replace =False)

plt.figure(figsize =(24,6))

for i,idx in enumerate(indexes):
	sample = x_test[idx].reshape(1,28,28,1)
	pred = np.argmax(model.predict(sample))
	true_label = y_test[idx]
	predicted_label = label_map[pred]
	if true_label == predicted_label:
		color = "green"
	else:
		color ="red"
	plt.subplot(2,10,i+1)
	plt.imshow(x_test[idx].squeeze(),cmap='gray')
	plt.title(f"pred:{predicted_label}|true:{true_label}",color=color)
plt.show()



