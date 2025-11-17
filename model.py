import tensorflow as tf
from keras import Input
from keras import backend as K
from keras.models import Model
from keras.layers import Conv2D, concatenate, add, Lambda, BatchNormalization, \
    Dropout, MaxPooling2D, UpSampling2D, AveragePooling2D, LeakyReLU, Add
from keras.layers.convolutional import Conv2DTranspose
from keras.optimizers import Adam
from keras.applications.vgg19 import VGG19, preprocess_input
from keras.applications.vgg16 import VGG16
from keras import losses
import keras.backend as K
import numpy as np
from utils import SSIM, SSIM_3, edge, edge1, CosineLayer


def pooling_func(x, pooltype=0):
    '''
    Pooling function used in VGG

    Args:
        x: previous layer
        pooltype: int, 1 refers to AveragePooling2D. All other values refer to MaxPooling2D

    Returns:

    '''
    if pooltype == 1:
        return AveragePooling2D((2, 2), strides=(2, 2))(x)
    else:
        return MaxPooling2D((2, 2), strides=(2, 2))(x)


def get_f(input):
    vgg = VGG16(include_top=False, weights='imagenet', input_shape=(None, None, 3))
    model = Model(inputs=vgg.input, outputs=vgg.get_layer('block3_conv3').output)
    model.trainable = False
    feature = model(input)

    return feature


def perceptual_loss(y_true, y_pred):  # y_true and y_pred's pixels are scaled between 0 to 255
    y_true = preprocess_input(y_true)
    y_pred = preprocess_input(y_pred)
    vgg = VGG16(include_top=False, weights='imagenet', input_shape=(None, None, 3))
    loss_model = Model(inputs=vgg.input, outputs=vgg.get_layer('block3_conv3').output)
    loss_model.trainable = False
    return losses.mean_squared_error(loss_model(y_true), loss_model(y_pred))


def content_loss_vartion(y_true, y_pred):  # y_true and y_pred's pixels are scaled between 0 to 255
    y_true = preprocess_input(y_true)
    # y_pred = preprocess_input(y_pred)
    vgg = VGG16(include_top=False, weights='imagenet', input_shape=(None, None, 3))
    loss_model = Model(inputs=vgg.input, outputs=vgg.get_layer('block3_pool').output)
    loss_model.trainable = False
    return losses.mean_squared_error(loss_model(y_true), y_pred)


def gram_matrix(x):
    assert K.ndim(x) == 3
    if K.image_data_format() == 'channels_first':
        features = K.batch_flatten(x)
    else:
        features = K.batch_flatten(K.permute_dimensions(x, (2, 0, 1)))
    gram = K.dot(features, K.transpose(features))
    return gram


def get_feature(input, layer_name):
    vgg = VGG16(include_top=False, weights='imagenet', input_shape=(None, None, 3))
    model = Model(inputs=vgg.input, outputs=vgg.get_layer(layer_name).output)
    model.trainable = False
    feature1 = model(input[0])
    feature2 = model(input[1])
    gram1 = gram_matrix(feature1[0])
    gram2 = gram_matrix(feature2[0])
    gram = K.sum(K.square(gram1 - gram2))
    return gram


width = 64
height = 64
img_nrows = 100
img_ncols = int(width * img_nrows / height)



def mem_net_1(input_I, block_num=None, in_c=64):
    convI1 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True, kernel_initializer='TruncatedNormal',
                    )(input_I)

    conv1_1 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(convI1)
    conv1_2 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv1_1)
    add1_1 = add([convI1, conv1_2])

    conv1_3 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(add1_1)
    conv1_4 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv1_3)
    add1_2 = add([add1_1, conv1_4])

    conv1_5 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(add1_2)
    conv1_6 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv1_5)
    add1_3 = add([add1_2, conv1_6])
    concat1 = concatenate([convI1, add1_1, add1_2, add1_3])
    # concat1 = BatchNormalization(momentum=0.9, epsilon=0.001)(concat1)
    # concat1 = Activation('relu')(concat1)
    gate1 = Conv2D(in_c, 1, activation='relu', border_mode='same', use_bias=True, kernel_initializer='TruncatedNormal',
                   )(concat1)

    conv2_1 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(gate1)
    conv2_2 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv2_1)
    add2_1 = add([gate1, conv2_2])

    conv2_3 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(add2_1)
    conv2_4 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv2_3)
    add2_2 = add([add2_1, conv2_4])

    conv2_5 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(add2_2)
    conv2_6 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv2_5)
    add2_3 = add([add2_2, conv2_6])
    concat2 = concatenate([convI1, gate1, add2_1, add2_2, add2_3])
    gate2 = Conv2D(in_c, 1, activation='relu', border_mode='same', use_bias=True, kernel_initializer='TruncatedNormal',
                   )(concat2)

    conv3_1 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(gate2)
    conv3_2 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv3_1)
    add3_1 = add([gate2, conv3_2])

    conv3_3 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(add3_1)
    conv3_4 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv3_3)
    add3_2 = add([add3_1, conv3_4])

    conv3_5 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(add3_2)
    conv3_6 = Conv2D(in_c, 3, activation='relu', border_mode='same', use_bias=True,
                     kernel_initializer='TruncatedNormal',
                     )(conv3_5)
    add3_3 = add([add3_2, conv3_6])
    concat3 = concatenate([convI1, gate1, gate2, add3_1, add3_2, add3_3])
    # concat3 = BatchNormalization(momentum=0.9, epsilon=0.001)(concat3)
    # concat3 = Activation('relu')(concat3)
    gate3 = Conv2D(in_c, 1, activation='relu', border_mode='same', use_bias=True, kernel_initializer='TruncatedNormal',
                   )(concat3)
    if block_num == 1:
        return gate1
    if block_num == 2:
        return gate2
    if block_num == 3:
        return gate3


def mem_net(input, out_c):
    x1 = Conv2D(out_c, 3, activation='relu', padding='same')(input)
    x1 = Conv2D(out_c, 3, activation='relu', padding='same')(x1)
    x1 = Conv2D(out_c, 3, activation='relu', padding='same')(x1)

    x2 = concatenate([input, x1])
    x2 = Conv2D(out_c, 3, activation='relu', padding='same')(x2)
    x2 = Conv2D(out_c, 3, activation='relu', padding='same')(x2)

    x3 = concatenate([input, x1, x2])
    x3 = Conv2D(out_c, 3, activation='relu', padding='same')(x3)
    x3 = Conv2D(out_c, 3, activation='relu', padding='same')(x3)

    x4 = concatenate([input, x1, x2, x3])
    x4 = Conv2D(out_c, 3, activation='relu', padding='same')(x4)
    x4 = Conv2D(out_c, 3, activation='relu', padding='same')(x4)

    x5 = concatenate([input, x1, x2, x3, x4])

    x5 = Conv2D(out_c, 3, activation='relu', padding='same')(x5)

    return x5
def mem_net2(input, out_c):
    x1 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_1')(input)
    x1 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_2')(x1)
    x1 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_3')(x1)

    x2 = concatenate([input, x1])
    x2 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_4')(x2)
    x2 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_5')(x2)

    x3 = concatenate([input, x1, x2])
    x3 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_6')(x3)
    x3 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_7')(x3)

    x4 = concatenate([input, x1, x2, x3])
    x4 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_8')(x4)
    x4 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_9')(x4)

    x5 = concatenate([input, x1, x2, x3, x4])

    x5 = Conv2D(out_c, 3, activation='relu', border_mode='same',name = 'convy_10')(x5)

    return x5

def copy(x):
    return x


def Ada(inputs):
    content_feature, style_feature = inputs
    content_mean = K.mean(content_feature, keepdims=True)
    content_variance = K.var(content_feature)
    style_mean = K.mean(style_feature, keepdims=True)
    style_variance = K.var(style_feature)
    ada_feature = K.batch_normalization(content_feature, content_mean, content_variance,
                                        style_mean, K.sqrt(style_variance), 1e-3)
    return ada_feature


# vgg = VGG19(include_top=False, weights='imagenet', input_shape=(None, None, 3))
# loss_model = Model(inputs=vgg.input, outputs=vgg.get_layer('block3_pool').output)
# loss_model.trainable = False



def skip(x, y, pool_type=0):
    # y channel
    # z = mem_net2(x,out_c = 64)
    # z = Conv2D(1, 3, padding='same', use_bias=True,activation='relu',name='output_y')(z)
    # encoder
    x1 = mem_net(x, out_c=64)
    x2 = pooling_func(x1, pool_type)

    x2 = mem_net(x2, out_c=128)
    # x2 = Conv2D(128, 3, activation='relu', name='conv2_2', border_mode='same')(x2)
    x3 = pooling_func(x2, pool_type)

    x3 = mem_net(x3, out_c=256)
    # x3 = Conv2D(256, 3, activation='relu', name='conv3_3', border_mode='same')(x3)
    x4 = pooling_func(x3, pool_type)

    # x = Conv2D(512, 3, activation='relu', name='conv4_1', border_mode='same')(x)
    # x = Conv2D(512, 3, activation='relu', name='conv4_2', border_mode='same')(x)
    # x = Conv2D(512, 3, activation='relu', name='conv4_3', border_mode='same')(x)
    # x = pooling_func(x, pool_type)

    x4 = mem_net(x4, out_c=512)
    # decoder
    x_seg = Conv2D(64, 7, strides=8, activation='relu')(y)

    x4 = concatenate([x4, x_seg], name='concat')

    x4 = Conv2DTranspose(256, 2, strides=2, activation='relu', name='d_conv1_1')(x4)
    concat1 = concatenate([x4, x3], name='concat1')
    x5 = mem_net(concat1, out_c=256)

    x5 = Conv2DTranspose(128, 2, strides=2, activation='relu', name='d_conv2_1')(x5)

    concat2 = concatenate([x5, x2], name='concat2')
    x6 = mem_net(concat2, out_c=128)

    x6 = Conv2DTranspose(64, 2, strides=2, activation='relu', name='d_conv3_1')(x6)
    concat3 = concatenate([x6, x1], name='concat3')
    x7 = mem_net(concat3, out_c=64)
    # x7 = Conv2D(64, 3, activation='relu', name='d_conv3_3', border_mode='same')(x7)

    # x = Deconv2D(64, 3, activation='relu', name='conv4_1', border_mode='same')(x)
    # x = Conv2D(64, 3, activation='relu', name='conv4_2', border_mode='same')(x)

    return x7


def skip_fusion(x, y,pool_type=0):
    x = concatenate([x, y], name='concat0')
    # encoder
    x1 = mem_net(x, out_c=64)
    x2 = pooling_func(x1, pool_type)

    x2 = mem_net(x2, out_c=128)
    # x2 = Conv2D(128, 3, activation='relu', name='conv2_2', border_mode='same')(x2)
    x3 = pooling_func(x2, pool_type)

    x3 = mem_net(x3, out_c=256)
    # x3 = Conv2D(256, 3, activation='relu', name='conv3_3', border_mode='same')(x3)
    x4 = pooling_func(x3, pool_type)

    # x = Conv2D(512, 3, activation='relu', name='conv4_1', border_mode='same')(x)
    # x = Conv2D(512, 3, activation='relu', name='conv4_2', border_mode='same')(x)
    # x = Conv2D(512, 3, activation='relu', name='conv4_3', border_mode='same')(x)
    # x = pooling_func(x, pool_type)

    x4 = mem_net(x4, out_c=512)
    # decoder

    x4_1 = Conv2DTranspose(256, 2, strides=2, activation='relu', name='d_f_conv1_1')(x4)
    concat1 = concatenate([x4_1, x3], name='concat_f1')
    x5 = mem_net(concat1, out_c=256)

    x5 = Conv2DTranspose(128, 2, strides=2, activation='relu', name='d_f_conv2_1')(x5)

    concat2 = concatenate([x5, x2], name='concat_f2')
    x6 = mem_net(concat2, out_c=128)

    x6 = Conv2DTranspose(64, 2, strides=2, activation='relu', name='d_f_conv3_1')(x6)
    concat3 = concatenate([x6, x1], name='concat_f3')
    x7 = mem_net(concat3, out_c=64)
    # x7 = Conv2D(64, 3, activation='relu', name='d_conv3_3', border_mode='same')(x7)

    # x = Deconv2D(64, 3, activation='relu', name='conv4_1', border_mode='same')(x)
    # x = Conv2D(64, 3, activation='relu', name='conv4_2', border_mode='same')(x)
    return x7








def wfq_2():
    # input_rgb = Input(shape=(None, None, 3))
    input_nir = Input(shape=(None, None, 1))
    seg_nir = Input(shape=(None, None, 3))
    x1 = skip(input_nir, seg_nir, 3)
    output_rgb = Conv2D(3, 3, padding='same', use_bias=True, kernel_initializer='TruncatedNormal', name='output')(x1)
    output_copy_g_1 = Lambda(copy, output_shape=lambda input_shape: input_shape, name='output_copy_g_1')(output_rgb)
    output_copy_g_2 = Lambda(copy, output_shape=lambda input_shape: input_shape, name='output_copy_g_2')(output_rgb)
    model = Model(inputs=[input_nir, seg_nir], outputs=[output_rgb,output_copy_g_1,output_copy_g_2])
    # cosine = CosineLayer()

    model.compile(optimizer=Adam(lr=1e-4),
                  loss={'output': SSIM, 'output_copy_g_1': 'mean_squared_error', 'output_copy_g_2': edge1},
                  loss_weights=[1, 1, 1])
    return model
def wfq_fusion():
    input_rgb = Input(shape=(None, None, 3))
    input_nir = Input(shape=(None, None, 1))
    x1 = skip_fusion(input_nir,input_rgb, 3)
    # x2 = decoder(x1,3)
    output = Conv2D(3, 3, padding='same', use_bias=True, kernel_initializer='TruncatedNormal', name='output')(x1)
    output_copy_1 = Lambda(copy, output_shape=lambda input_shape: input_shape, name='output_copy_1')(output)
    output_copy_2 = Lambda(copy, output_shape=lambda input_shape: input_shape, name='output_copy_2')(output)
    model =Model(inputs=[input_nir,input_rgb], outputs=[output, output_copy_1, output_copy_2])
    # model.compile(optimizer=Adam(lr=1e-4),
    #               loss={'output': SSIM,'output_copy':edge1},
    #               loss_weights=[1,1])
    model.compile(optimizer=Adam(lr=1e-4),
                  loss={'output': SSIM, 'output_copy_1': 'mean_squared_error', 'output_copy_2': edge1},
                  loss_weights=[1, 1, 1])
    return model



