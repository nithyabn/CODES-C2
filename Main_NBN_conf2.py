
#### import all packagea ##########


import cv2,os
import warnings,sys,os
if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore" # Also affect subprocesses
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').disabled = True
import warnings
warnings.filterwarnings("ignore")
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)
import numpy as np
import librosa, matplotlib.pyplot as plt
rn=0
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import models
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from other.root import *
from  other.Confusion_matrix import *
from tensorflow.keras.layers import AveragePooling2D, Input, Flatten
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Layer
from tensorflow.keras.layers import Bidirectional,GlobalAveragePooling1D,GlobalMaxPooling1D,Conv2D,MaxPooling2D,Conv2D, MaxPool2D, GlobalAveragePooling2D, Dropout
from tensorflow.keras.layers import LSTM, GRU,Flatten,Concatenate, Add, Input, Dense, Layer,SimpleRNN
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.utils import to_categorical
vv=1000




one = (1, 1)
two = (2, 2)
three = (3, 3)
five = (5, 5)
seven = (7, 7)
thirteen = (13, 13)


class FireModule(object):
    """
    Fire Module computed as per the SqueezeNet paper
    """

    def __init__(self, layer_number: int, activation: str, kernel_initializer: str) -> None:
        """
        Constructor

        Arguments:
          layer_number       : Index of the Fire Module
          activation         : Activation to be used
          kernel_initializer : Kernel Weight Initialization technique

        Returns:
          None
        """

        self.layer_number = layer_number
        self.activation = activation
        self.kernel_initializer = kernel_initializer

    def build_module(self, fire_input: Layer) -> Layer:
        """
        Build the SqueezeNet

        Arguments:
          fire_input       : Input to Fire Module

        Returns:
          model            : SqueezeNet
        """

        global one, three, five

        output_size = 128 * (1 + (self.layer_number // 2))

        squeeze_1x1_filters = 16 * (1 + (self.layer_number // 2))
        expand_1x1_filters = expand_3x3_filters = output_size // 2

        squeeze_1x1 = Conv2D(name=f'fire_{self.layer_number + 2}_squeeze_1x1',
                             filters=squeeze_1x1_filters, kernel_size=one, strides=1, padding='valid',
                             activation=self.activation,
                             kernel_initializer=self.kernel_initializer)(fire_input)
        expand_1x1 = Conv2D(name=f'fire_{self.layer_number + 2}_expand_1x1',
                            filters=expand_1x1_filters, kernel_size=one, strides=1, padding='valid',
                            activation=self.activation,
                            kernel_initializer=self.kernel_initializer)(squeeze_1x1)
        expand_3x3 = Conv2D(name=f'fire_{self.layer_number + 2}_expand_3x3',
                            filters=expand_3x3_filters, kernel_size=three, strides=1, padding='same',
                            activation=self.activation,
                            kernel_initializer=self.kernel_initializer)(squeeze_1x1)

        fire = Concatenate(name=f'fire_{self.layer_number + 2}')([expand_1x1, expand_3x3])

        return fire

class SqueezeNet(object):
    """
    SqueezeNet Architecture
    """

    def __init__(self, activation: str = 'relu', kernel_initializer: str = 'glorot_uniform') -> None:
        """
        Constructor

        Arguments:
          activation         : Activation to be used
          kernel_initializer : Kernel Weight Initialization technique

        Returns:
          None
        """

        self.activation = activation
        self.kernel_initializer = kernel_initializer

    def vanilla_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 2) -> None:
        """
        Vanilla Implementation of SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes

        Returns:
          None
        """
        from tensorflow.keras.layers import Input
        inp = Input(shape=input_shape, name='Input')

        # Conv1 Layer
        conv_1 = Conv2D(name="Conv_1",
                        filters=96, kernel_size=seven, strides=2, padding='same', activation=self.activation,
                        kernel_initializer=self.kernel_initializer)(inp)
        maxpool_1 = MaxPool2D(name="MaxPool_1",
                              pool_size=three, strides=2)(conv_1)

        # Fire 2-4
        fire_2 = FireModule(layer_number=0, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_1)
        fire_3 = FireModule(layer_number=1, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_2)
        fire_4 = FireModule(layer_number=2, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_3)

        # Max Pool after Fire4 Module
        maxpool_2 = MaxPool2D(name="MaxPool_2",
                              pool_size=three, strides=2)(fire_4)

        # Fire 5-8
        fire_5 = FireModule(layer_number=3, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_2)
        fire_6 = FireModule(layer_number=4, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_5)
        fire_7 = FireModule(layer_number=5, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_6)
        fire_8 = FireModule(layer_number=6, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_7)

        # Max Pool after Fire8 Module
        maxpool_3 = MaxPool2D(name="MaxPool_3",
                              pool_size=three, strides=2)(fire_8)

        fire_9 = FireModule(layer_number=7, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_3)

        # Dropout
        dropout = Dropout(0.5, name="Dropout")(fire_9)

        # Conv10 layer
        conv_10 = Conv2D(name="Conv_10",
                         filters=1000, kernel_size=one, strides=1, padding='valid', activation=self.activation,
                         kernel_initializer=self.kernel_initializer)(dropout)
        gap_11 = GlobalAveragePooling2D()(conv_10)

        # Add Dense(n_classes) and ouput == Dense layer
        out = Dense(n_classes, activation='softmax')(gap_11)

        self.model = Model(inputs=inp, outputs=out)

    def bypass_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 2) -> None:
        """
        Residual Inspired Bypass Implementation of SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes

        Returns:
          None
        """

        inp = Input(shape=input_shape, name='Input')

        # Conv1 Layer
        conv_1 = Conv2D(name="Conv_1",
                        filters=96, kernel_size=seven, strides=2, padding='same', activation=self.activation,
                        kernel_initializer=self.kernel_initializer)(inp)
        maxpool_1 = MaxPool2D(name="MaxPool_1",
                              pool_size=three, strides=2)(conv_1)

        # Fire 2-4
        fire_2 = FireModule(layer_number=0, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_1)
        fire_3 = FireModule(layer_number=1, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_2)
        bypass_1 = Add(name="Bypass_1")([fire_2, fire_3])
        fire_4 = FireModule(layer_number=2, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_1)

        # Max Pool after Fire4 Module
        maxpool_2 = MaxPool2D(name="MaxPool_2",
                              pool_size=three, strides=2)(fire_4)

        # Fire 5-8
        fire_5 = FireModule(layer_number=3, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_2)
        bypass_2 = Add(name="Bypass_2")([maxpool_2, fire_5])
        fire_6 = FireModule(layer_number=4, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_2)
        fire_7 = FireModule(layer_number=5, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_6)
        bypass_3 = Add(name="Bypass_3")([fire_6, fire_7])
        fire_8 = FireModule(layer_number=6, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_3)

        # Max Pool after Fire8 Module
        maxpool_3 = MaxPool2D(name="MaxPool_3",
                              pool_size=three, strides=2)(fire_8)

        fire_9 = FireModule(layer_number=7, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_3)
        bypass_4 = Add(name="Bypass_4")([maxpool_3, fire_9])

        # Dropout
        dropout = Dropout(0.5, name="Dropout")(bypass_4)

        # Conv10 layer
        conv_10 = Conv2D(name="Conv_10",
                         filters=1000, kernel_size=one, strides=1, padding='valid', activation=self.activation,
                         kernel_initializer=self.kernel_initializer)(dropout)
        gap_11 = GlobalAveragePooling2D()(conv_10)

        out = Dense(4, activation='softmax')(gap_11)

        self.model = Model(inputs=inp, outputs=out)

    def build_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 4, choice: str = 'vanilla') -> Model:
        """
        Build SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes
          choice              : Type of architecture (vanilla/bypass)
        Returns:
          model               : SqueezeNet Model
        """

        if choice == "vanilla":
            self.vanilla_model(input_shape, n_classes)
        else:
            self.bypass_model(input_shape, n_classes)

        return self.model

def csqueezenet_(X_train, Y_train, X_test, Y_test, db):
    tr_data, tr_lab, tst_data, tst_lab = X_train, Y_train, X_test, Y_test
    target = np.concatenate((tr_lab, tst_lab), axis=0)
    ln = len(set(Y_train.flatten()))
    xx = 500
    snet = SqueezeNet()
    model = snet.build_model(n_classes=ln, choice='vanilla')
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # model.summary()
    tr_lab_init = tr_lab
    tr_lab = tf.keras.utils.to_categorical(tr_lab)
    tr_data = np.resize(tr_data, (xx, 32, 32, 3))
    tr_lab = np.resize(tr_lab, (xx, ln))
    from tensorflow.keras.models import load_model
    if rn == 1: model.fit(tr_data, tr_lab, batch_size=64, epochs=ep,
                          verbose=0)  # model.save('saved data/squeezenet_model.h5')
    model = load_model('saved data/squeezenet_model.h5')
    # plot_model(model, to_file='model_squeezenet.jpg', show_shapes=True, dpi=800)
    tst_data = np.resize(tst_data, (X_test.shape[0], 32, 32, 3))
    y_pred = model.predict(tst_data)
    y_pred = y_pred.argmax(axis=-1)
    # y_pred = np.resize(y_pred, (tr_lab_init.shape))
    y_pred = array(y_pred, axis=[2, db])
    out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]


def bigru_(X_train, Y_train, X_test, Y_test, db):
    # fix random seed for reproducibility
    np.random.seed(7)
    # load the dataset but only keep the top n words, zero the rest
    top_words, n = 5000, 2
    train_X = X_train.reshape(-1, X_train.shape[1], 1)
    test_X = X_test.reshape(-1, X_train.shape[1], 1)
    train_X = train_X.astype('float32')
    test_X = test_X.astype('float32')
    train_X = train_X / train_X.max()
    test_X = test_X / train_X.max()
    # Change the labels from categorical to one-hot encoding
    train_Y = to_categorical(Y_train)
    test_Y = to_categorical(Y_test)
    Lab = np.concatenate((Y_train, Y_test))
    # Final evaluation of the model
    model = Sequential()
    model.add(Bidirectional(GRU(124, return_sequences=True), input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Bidirectional(GRU(64)))
    model.add(Dropout(0.5))
    # number of features on the output
    model.add(Dropout(0.2))
    model.add(Dense(train_Y.shape[1], activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    rnn_train = model.fit(train_X, train_Y, batch_size=128, epochs=ep, verbose=0)
    sv_weight = np.array(model.get_weights())  # save weights in a np.array of np.arrays
    pred = model.predict(test_X)
    y_pred = array(np.argmax(pred, axis=1), axis=[3, db])
    out, cm = multi_confu_matrix(Y_test, y_pred, ll, mm)
    return out, y_pred, cm[0], cm[1]

def bilstm_(X_train, y_train,X_test, y_test,db):
    import numpy
    from keras.models import Sequential
    from keras.layers import Dense
    from keras.layers import LSTM
    from keras.layers import Dropout
    # fix random seed for reproducibility
    numpy.random.seed(7)
    # load the dataset but only keep the top n words, zero the rest
    top_words = 5000
    train_X = X_train.reshape(-1, X_train.shape[1], 1)
    test_X = X_test.reshape(-1, X_train.shape[1], 1)
    train_X = train_X.astype('float32')
    test_X = test_X.astype('float32')
    train_X = train_X / train_X.max()
    test_X = test_X / train_X.max()
    # Change the labels from categorical to one-hot encoding
    train_Y = to_categorical(y_train)
    test_Y = to_categorical(y_test)
    n_outputs =  train_Y.shape[1]
    # Final evaluation of the model
    model = Sequential()
    model.add(Bidirectional(LSTM(128,activation='relu', return_sequences=True), input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Dropout(0.5))
    model.add(Bidirectional(LSTM(128)))
    model.add(Dropout(0.2))
    # number of features on the output
    model.add(Dense(n_outputs, activation='sigmoid'))
    model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
    model.summary()
    bilstm_train = model.fit(train_X, train_Y, batch_size=128, epochs=10, verbose=0)
    pred = model.predict(test_X)
    y_pred = array(np.argmax(pred, axis=1), axis=[0, db])
    out, cm = multi_confu_matrix(y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]


def linknet_(x_train, y_train, x_test, y_test, db):
        def reshape_(data):
            # Convert the data to the appropriate data type (e.g., uint8)
            data_uint8 = (data * 255).astype(np.uint8)
            # Reshape and resize the data
            resized_data = np.zeros((len(data), 32, 32, 1), dtype=np.uint8)
            for i in range(len(data_uint8)):
                img = data_uint8[i].reshape(1, data_uint8.shape[1])  # Reshape each feature for processing
                img_resized = cv2.resize(img, (32, 32))  # Resize the feature to the desired shape
                img_resized_3d = np.repeat(img_resized[:, :, np.newaxis], 1, axis=2)  # Convert to 3 channels
                resized_data[i] = img_resized_3d  # Assign the resized image to the corresponding index in the new array
            return resized_data

        def encoder_block(inputs, num_filters, name):
            x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv1')(inputs)
            x = layers.BatchNormalization(name=f'{name}_bn1')(x)
            x = layers.ReLU(name=f'{name}_relu1')(x)
            x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv2')(x)
            x = layers.BatchNormalization(name=f'{name}_bn2')(x)
            shortcut = x
            x = layers.ReLU(name=f'{name}_relu2')(x)
            x = layers.MaxPooling2D((2, 2))(x)
            return x

        def LinkNetClassification(num_classes, input_shape=(128, 128, 3)):
            inputs = tf.keras.Input(shape=input_shape)
            encoder1 = encoder_block(inputs, 32, 'enc1')
            encoder2 = encoder_block(encoder1, 64, 'enc2')
            encoder3 = encoder_block(encoder2, 128, 'enc3')
            encoder4 = encoder_block(encoder3, 256, 'enc4')

            # Global Average Pooling
            x = layers.GlobalAveragePooling2D()(encoder4)

            # Classification output layer
            outputs = layers.Dense(num_classes, activation='softmax')(x)

            return models.Model(inputs, outputs, name='linknet_classification')

        print("linknet")
        x_train = reshape_(x_train)
        x_test = reshape_(x_test)
        # Instantiate the LinkNet-like classification model
        ln = len(set(y_train.flatten()))
        num_classes = ln  # Define the number of classes for your classification task
        input_shape = (32, 32, 1)
        model = LinkNetClassification(num_classes, input_shape)
        # Compile the model with appropriate loss and metrics
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        y_train = tf.keras.utils.to_categorical(y_train, num_classes)
        # Train the model
        if rn==1:model.fit(x_train, y_train, batch_size=64, epochs=ep, verbose=0)
        y_predict = model.predict(x_test)
        # y_predict = np.argmax(y_predict, axis=1)
        y_pred = array(np.argmax(y_predict, axis=1), axis=[0, db])
        out, cm = multi_confu_matrix(y_test, y_pred, ll, mm)
        return out, y_pred, cm[0], cm[1]


def cnn_(X_train, Y_train, X_test, Y_test, db):
    ln = len(set(Y_train.flatten()))
    Lab = np.concatenate((Y_train, Y_test))
    yy = Y_train
    cnn_X_train = X_train.reshape((X_train.shape[0], 1, 1, X_train.shape[1]))
    cnn_X_test = X_test.reshape((X_test.shape[0], 1, 1, X_train.shape[1]))
    model = Sequential()
    model.add(Conv2D(32, (1, 1), padding='valid', input_shape=cnn_X_train[0].shape, activation='relu'))
    model.add(MaxPooling2D(pool_size=(1, 1)))
    model.add(Dropout(0.2))

    model.add(Flatten())
    model.add(Dense(ln, activation='sigmoid'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    print('\n DCNN model')
    model.summary()
    model.fit(cnn_X_train, Y_train, epochs=ep, batch_size=28, verbose=0)
    print(model)
    pred = model.predict(cnn_X_test)
    y_pred = array(np.argmax(pred, axis=1), axis=[3, db])
    out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]


def lstm_(X_train, Y_train, X_test, Y_test, db):
    ln = len(set(Y_train.flatten()))
    # fix random seed for reproducibility
    np.random.seed(7)
    # load the dataset but only keep the top n words, zero the rest
    train_X = X_train.reshape(-1, X_train.shape[1], 1)
    test_X = X_test.reshape(-1, X_train.shape[1], 1)
    train_X = train_X.astype('float32')
    test_X = test_X.astype('float32')
    train_X = train_X / train_X.max()
    test_X = test_X / train_X.max()
    Lab = np.concatenate((Y_train, Y_test))
    # Change the labels from categorical to one-hot encoding
    train_Y = to_categorical(Y_train)
    test_Y = to_categorical(Y_test)
    embedding_vecor_length = 32

    # Final evaluation of the model
    model = Sequential()
    model.add(LSTM(128, input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Dropout(0.2))
    # number of features on the output
    model.add(Dense(ln, activation='sigmoid'))
    model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
    model.summary()
    rnn_train = model.fit(train_X, train_Y, batch_size=128, epochs=ep, verbose=0)
    pred = model.predict(test_X)
    y_pred = array(np.argmax(pred, axis=1), axis=[2, db])
    out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
    return out, y_pred, cm[0], cm[1]


save_to ='signal results/'
def read_audio_signal():
    path = 'Database//Data'
    dir_list =os.listdir(path)


    tar=[]
    pp_signal=[]
    for ii in range(len(dir_list)):
        audio_pth = os.path.join(path,dir_list[ii])
        list_audio = os.listdir(audio_pth)
        tar.extend(np.zeros(len(list_audio))+ii)  ### 0,1 (healthy, voice disease )
        for jj in range(len(list_audio)):
            audio_pth_li = os.path.join(audio_pth, list_audio[jj])

            ############  READ AUDIO SIGNAL ######
            def read_wav_file(file_path):
                """Reads a .wav file using librosa.

                Args:
                  file_path: Path to the .wav file.

                Returns:
                  A tuple containing the audio data as a NumPy array and the sampling rate.
                """

                audio, sr = librosa.load(file_path)
                return audio, sr

            signal, sr = read_wav_file(audio_pth_li)
            signal=signal[:5000]
            plt.figure(1)
            plt.plot(signal,'m')
            plt.axis('off')
            plt.savefig(save_to+ str(jj)+ 'input_signal.png',dpi=800)


            ############  STEP1::PREPROCESSING AUDIO SIGNAL ######

            from scipy.signal import savgol_filter
            # Apply Savitzky-Golay filter
            window_length = 5  # length of the filter window (must be odd)
            polyorder = 3  # order of the polynomial used to fit the samples

            y_smooth = savgol_filter(signal, window_length, polyorder)
            plt.figure(2)
            plt.plot(y_smooth,'b')
            plt.axis('off')
            plt.savefig(save_to+ str(jj)+ 'savgol_filtered_signal.png',dpi=800)
            pp_signal.append(y_smooth)

    if rn==1:
        np.save('saved data/pp_signal',pp_signal)
        np.save('saved data/label', tar)


def load_data():
    xx=np.load('saved data/pp_signal.npy', allow_pickle=True)
    ff =[]
    for x in xx:ff.append(x[:vv])
    yy= np.load('saved data/label.npy')
    return ff, yy






def full_analysis_vd_identification(db):


    if rn==1: read_audio_signal()

    feat, label = load_data()



    def imp_bilstm_(X_train, Y_train, X_test, Y_test, db):
        train_X = X_train.reshape(-1, 1, X_train.shape[1])
        test_X = X_test.reshape(-1, 1, X_test.shape[1])
        train_X = train_X.astype('float32')
        test_X = test_X.astype('float32')
        train_X = train_X / train_X.max()
        test_X = test_X / train_X.max()
        # train_Y = to_categorical(Y_train)
        # test_Y = to_categorical(Y_test)
        # Change the labels from categorical to one-hot encoding
        ln = len(set(Y_train.flatten()))
        model = Sequential()

        input_shape = train_X[0].shape
        x = Input(shape=input_shape)
        Lab = np.concatenate((Y_train, Y_test))
        hidden_units = 1
        ln = len(set(Y_train.flatten()))

        # Apply Bidirectional GRU over embedded inputs
        bilstm_out = Bidirectional(LSTM(units=64, return_sequences=True))(x)

        class attention(Layer):
            def __init__(self, **kwargs):
                super(attention, self).__init__(**kwargs)

            def build(self, input_shape):
                self.W = self.add_weight(name='attention_weight', shape=(input_shape[-1], 1),
                                         initializer='random_normal', trainable=True)
                self.b = self.add_weight(name='attention_bias', shape=(input_shape[1], 1),
                                         initializer='zeros', trainable=True)
                super(attention, self).build(input_shape)



            def call(self, x):
                # Alignment scores. Pass them through tanh function
                e = K.tanh(K.dot(x, self.W) + self.b)
                # Remove dimension of size 1
                e = K.squeeze(e, axis=-1)
                # Compute the weights
                alpha = K.softmax(e)
                # beta = self.chebyshev()
                # m = K.max(x)
                # W = m + K.log(K.sum(K.exp(x)) - m)
                print('alpha:', alpha)

                alpha = K.log(1/ (1+K.exp(-e)))  + K.exp(e) /K.sum( K.exp(e))  ########## updated  softmax

                print('alpha new:', alpha)
                # print('x', x)
                # Reshape to tensorFlow format
                alpha = K.expand_dims(alpha, axis=-1)
                print('alpha:', alpha)
                print('x', x)
                # Reshape to tensorFlow format
                alpha = K.expand_dims(alpha, axis=-1)
                # Compute the context vector
                context = x * alpha
                context = K.sum(context, axis=1)
                return context

        attention_layer = attention()(bilstm_out)
        # attention_layer= K.expand_dims(attention_layer,axis=-1)

        # Global average pooling
        avg_pool = GlobalAveragePooling1D()(attention_layer)
        # Global maximum pooling
        max_pool = GlobalMaxPooling1D()(attention_layer)
        # Concatenate both global pooling layers
        concatenated = Concatenate()([avg_pool, max_pool])

        # fully connected layers #
        outputs = Dense(ln, trainable=True, activation='tanh')(concatenated)
        model = Model(x, outputs)

        model.compile(loss='binary_crossentropy', optimizer='adam')
        print(model.summary())

        rnn_train = model.fit(train_X, Y_train, batch_size=128, epochs=ep, verbose=0)
        pred = model.predict(test_X)
        y_predict = array(np.argmax(model.predict(test_X), axis=-1), axis=[1, db])
        return y_predict



    def prop_lb(X_train, X_test, Y_train, Y_test, db):
        # --------<<<<<<<<<<STEP2:Detection >>>>>>>>>>>>-------------#
        print('proposed Bilstm Model \n')
        y_pred = imp_bilstm_(X_train, Y_train, X_test, Y_test, db)
        return y_pred


    def Testing_process(feat, label, db):
        def comp(X_train, X_test, Y_train, Y_test, db):
            pred = [bigru_,csqueezenet_, cnn_, lstm_,linknet_,bilstm_]
            pos = len(pred)
            lp = np.load('pre_evaluated/tp.npy')
            pred_out = []
            for i in range(0, pos):
                print('lp=' + str(lp) + '_method=' + str(i))
                out, y_pred, cm, ttn = pred[i](X_train, Y_train, X_test, Y_test, db)
                pred_out.append(y_pred)
            return pred_out

        def metrices_(pred, Y_test):
            out = multi_confu_matrix(Y_test, pred)
            return out

        def method(X_train, X_test, Y_train, Y_test):
            vv = []
            vv.extend(comp(X_train, X_test, Y_train, Y_test, db))
            vv.append(prop_lb(X_train, X_test, Y_train, Y_test, db))
            return vv

        learn_percent, learning_percentage = [0.6, 0.7, 0.8, 0.9], ['60', '70', '80', '90']
        for lp, lpstr in zip(learn_percent, learning_percentage):
            feat = feat / np.max(feat)
            X_train, X_test, Y_train, Y_test = train_test_split(feat, label, train_size=lp, random_state=0)
            np.save(f'pre_evaluated/Actual-' + str(lpstr) + str(db), Y_test)
            np.save('pre_evaluated/Y_test', Y_test)
            np.save('pre_evaluated/tp', lp)
            pred_va = np.array(method(X_train, X_test, Y_train, Y_test))
            np.save('pre_evaluated/Predicted-' + str(lpstr) + str(db), pred_va)
            out = np.array([metrices_(pre, Y_test) for idx, pre in enumerate(pred_va)])
            result_ = np.array([out[i][0] for i in range(len(out))])
            TPTN = np.array([out[i][1][0] for i in range(len(out))])
            CM = np.array([out[i][1][1] for i in range(len(out))])
            # bigru_,csqueezenet_, cnn_, lstm_,linknet_,bilstm_
            clmn = ['BIGRU', 'SqueezeNet',  'CNN','LSTM',  'LINKNET','BiLSTM', 'PROPOSED']
            indx = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f_measure', 'mcc', 'npv', 'fpr', 'fnr']
            globals()['df' + lpstr] = pd.DataFrame(result_.transpose(), columns=clmn, index=indx)
            indx1 = ['TP', 'TN', 'FP', 'FN']
            globals()['df_' + lpstr] = pd.DataFrame(TPTN.transpose(), columns=clmn, index=indx1)
            np.save('pre_evaluated/cm-' + str(lpstr) + str(db), CM)
        key = ['60', '70', '80', '90']
        frames = [df_60, df_70, df_80, df_90]
        df1 = pd.concat(frames, keys=key, axis=0)
        df1.to_csv(f'pre_evaluated/TP_TN-' + str(db) + '.csv')
        key = ['60', '70', '80', '90']
        frames = [df60, df70, df80, df90]
        df1 = pd.concat(frames, keys=key, axis=0)
        df1.to_csv(f'pre_evaluated/Performance-' + str(db) + '.csv')


    Testing_process(feat, label, db)





tt,db=0,1
from other import popup
vvv = popup.PopupYesNo('')
if vvv == "Full analysis + Plots":
    # db = int(input('Enter database you want to execute: 1 or 2:'))
    full_analysis_vd_identification(db)
    plotresult(db)
    plt.show()
else:
    plotresult(db)
    plt.show()


# full_analysis_vd_identification(db)



