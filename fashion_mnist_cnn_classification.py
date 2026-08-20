
import tensorflow as tf
from tensorflow import keras
from keras.datasets import fashion_mnist

(x_train,y_train),(x_test,y_test)=fashion_mnist.load_data()

x_train.shape

x_test.shape

import matplotlib.pyplot as plt
idx=6

plt.imshow(x_train[idx])
plt.gray()
print(y_train[idx])

"""## Data Preprocessing

The images are normalized by scaling pixel values from [0,255] to [0,1] to improve training stability.

#pre-process
"""

import numpy as np
np.min(x_train),np.max(x_train)

x_train[0]

x_train=x_train/255
x_test=x_test/255

x_train[0]

np.min(x_train),np.max(x_train)

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

"""##model definition"""

model=keras.Sequential()
model.add(keras.layers.Input(shape=(28,28)))
model.add(keras.layers.Flatten())
model.add(keras.layers.Dense(256,activation='relu'))
model.add(keras.layers.Dense(256,activation='relu'))
model.add(keras.layers.Dense(256,activation='relu'))
model.add(keras.layers.Dense(256,activation='relu'))
model.add(keras.layers.Dense(10,activation='softmax'))

model.compile(optimizer=tf.optimizers.Adam(),loss=tf.losses.sparse_categorical_crossentropy,metrics=['accuracy'])

model.summary()

hist=model.fit(x_train,y_train,epochs=500,batch_size=512,validation_data=(x_test,y_test))

"""#CNN model"""

model1=keras.Sequential()
model1.add(keras.layers.Conv2D(64,(5,5),padding='same',activation='relu',input_shape=(28,28,1)))
model1.add(keras.layers.MaxPool2D())
model1.add(keras.layers.Conv2D(128,(3,3),activation='relu'))
model1.add(keras.layers.MaxPool2D())
model1.add(keras.layers.Flatten())
model1.add(keras.layers.Dense(128,activation='relu'))
model1.add(keras.layers.Dense(128,activation='relu'))
model1.add(keras.layers.Dense(10,activation='softmax'))

model1.compile(optimizer=tf.optimizers.Adam(),loss=tf.losses.sparse_categorical_crossentropy,metrics=['accuracy'])

model1.summary()

hist1=model1.fit(x_train,y_train,epochs=50,batch_size=512,validation_data=(x_test,y_test))

"""#evaluation"""

plt.plot(hist.history['accuracy'],color='green')
plt.plot(hist1.history['accuracy'],color='blue')

plt.plot(hist.history['val_accuracy'],color='green')
plt.plot(hist1.history['val_accuracy'],color='blue')

plt.plot(hist1.history['accuracy'],color='green')
plt.plot(hist1.history['val_accuracy'],color='blue')

plt.plot(hist.history['loss'],color='green')
plt.plot(hist1.history['loss'],color='blue')
