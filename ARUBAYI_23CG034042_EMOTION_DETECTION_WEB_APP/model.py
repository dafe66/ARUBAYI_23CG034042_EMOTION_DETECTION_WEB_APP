# model.py
# Simple CNN training script for facial emotion recognition.
# Expects a CSV dataset like FER2013 or preprocessed images.

import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

IMG_SIZE = 48
BATCH = 64
EPOCHS = 30


def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=7):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


if __name__ == '__main__':
    # Example: training using image folders organized like: train/happy/, train/sad/, ...
    train_dir = 'data/train'
    val_dir = 'data/val'
    num_classes = 7

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        class_mode='categorical',
        batch_size=BATCH
    )

    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        class_mode='categorical',
        batch_size=BATCH
    )

    model = build_model(input_shape=(IMG_SIZE, IMG_SIZE, 1), num_classes=num_classes)

    os.makedirs('trained_models', exist_ok=True)
    checkpoint = ModelCheckpoint(
        'trained_models/emotion_net_v1.h5',
        monitor='val_accuracy',
        save_best_only=True
    )
    early = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)

    model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=[checkpoint, early])

    # After training, you can evaluate and export the model file already saved by checkpoint
