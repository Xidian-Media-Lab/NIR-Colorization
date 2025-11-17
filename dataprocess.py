import glob
import os
import cv2
import numpy as np
from keras.models import load_model
import tensorflow as tf
import scipy.io as scio
import random


def datagene_fusion(root_path1):
    Nir_only = []

    Label_rgb = []
    Seg_img = []
    # input_rgb_path = glob.glob(os.path.join(root_path, '*rgbn.tiff'))
    input_nir_path = glob.glob(os.path.join(root_path1+"/NIR/", '*nir.png'))
    seg_nir_path= glob.glob(os.path.join(root_path1+"/result1st/", '*fusion*.png'))
    label_rgb_path = glob.glob(os.path.join(root_path1+"/RGB-Registered/", '*.png'))
    # input_rgb_path.sort()
    label_rgb_path.sort()
    input_nir_path.sort()
    seg_nir_path.sort()
    # seg_nir_path = seg_nir_path[1:]
    for i in range(len(label_rgb_path)):
        nir = cv2.imread(input_nir_path[i], 0).astype(np.float32)
        nir *= 1.0 / 255
        input_nir = np.expand_dims(nir, axis=-1)
        Nir_only.append(input_nir)

        seg_nir = cv2.imread(seg_nir_path[i]).astype(np.float32)
        seg_nir *= 1.0 / 255
        Seg_img.append(seg_nir)
        # print(Seg_img)

        label_img = cv2.imread(label_rgb_path[i]).astype(np.float32)
        label_img *= 1.0 / 255
        Label_rgb.append(label_img)

    return [Nir_only, Seg_img, Label_rgb]


#
# dvimenoise_model = load_model('denoise_alone.h5')
# def denoise(x):
#     x=np.expand_dims(x,axis=0)
#     x=denoise_model.predict(x)
#     x=x[0]
#     return x
def datagene_rgb(root_path):
    # Nir_color = []
    gray_only = []
    Label_rgb = []
    rgb_seg = []
    input_rgb_path = glob.glob(
        os.path.join(root_path, 'Images/spatial_envelope_256x256_static_8outdoorcategories/', '*.jpg'))
    # label_rgb_path = glob.glob(os.path.join(root_path, '*reg.png'))
    seg_rgb_path = glob.glob(
        os.path.join(root_path, 'SemanticLabels/spatial_envelope_256x256_static_8outdoorcategories/', '*.mat'))
    input_rgb_path.sort()
    seg_rgb_path.sort()
    for i in range(len(input_rgb_path)):
        gray = cv2.imread(input_rgb_path[i], 0).astype(np.float32)
        gray *= 1.0 / 255
        input_gray = np.expand_dims(gray, axis=-1)
        gray_only.append(input_gray)

        seg_nir = scio.loadmat(seg_rgb_path[i])
        seg_nir = seg_nir['S'] * 7
        seg_nir = cv2.applyColorMap(cv2.convertScaleAbs(seg_nir, alpha=1), cv2.COLORMAP_RAINBOW).astype(np.float32)

        seg_nir *= 1.0 / 255
        rgb_seg.append(seg_nir)

        label_img = cv2.imread(input_rgb_path[i]).astype(np.float32)
        label_img *= 1.0 / 255
        Label_rgb.append(label_img)

    # return [Nir_only, Seg_img, Label_rgb, Label_y]
    return [gray_only, rgb_seg, Label_rgb]


def datagene(root_path):
    # Nir_color = []
    Nir_only = []
    # R = []
    # G = []
    # B = []# RGB_only = []
    Label_rgb = []
    Label_y = []
    Seg_img = []
    # input_rgb_path = glob.glob(os.path.join(root_path, '*rgbn.tiff'))
    input_nir_path = glob.glob(os.path.join(root_path, '*nir.png'))
    label_rgb_path = glob.glob(os.path.join(root_path, '*reg.png'))
    seg_nir_path = glob.glob(os.path.join(root_path, '*lw152*.jpg'))
    # input_rgb_path.sort()
    label_rgb_path.sort()
    input_nir_path.sort()
    seg_nir_path.sort()
    # seg_nir_path = seg_nir_path[1:]
    for i in range(len(label_rgb_path)):
        nir = cv2.imread(input_nir_path[i], 0).astype(np.float32)
        nir *= 1.0 / 255
        input_nir = np.expand_dims(nir, axis=-1)
        Nir_only.append(input_nir)

        seg_nir = cv2.imread(seg_nir_path[i]).astype(np.float32)
        seg_nir *= 1.0 / 255
        Seg_img.append(seg_nir)

        label_img = cv2.imread(label_rgb_path[i]).astype(np.float32)
        label_img *= 1.0 / 255
        label_im = cv2.cvtColor(label_img, cv2.COLOR_BGR2YCrCb)
        label_y = label_im[:, :, 0]
        # label_img = label_img[:,:,1:]

        # l_channel, a_channel, b_channel = cv2.split(label_img)
        # print(np.min(l_channel))
        # print(np.min(l_channel))
        #
        # print(np.min(a_channel))
        # print(np.max(a_channel))
        #
        # print(np.min(b_channel))
        # print(np.max(b_channel))

        # label_img *= 1.0 / 255
        # label_y *= 1.0/255
        label_y = np.expand_dims(label_y, axis=-1)
        # r = np.expand_dims(r1,axis=-1)
        # g1 = label_img[:,:,1]
        # g = np.expand_dims(g1, axis=-1)
        # b1 = label_img[:,:,2]
        # b = np.expand_dims(b1, axis=-1)
        # R.append(r)
        # G.append(g)
        # B.append(b)
        Label_y.append(label_y)
        Label_rgb.append(label_img)

    return [Nir_only, Seg_img, Label_rgb, Label_y]
    # return [Nir_only, Label_rgb]


def submean(img):
    ybr = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    mean = cv2.mean(ybr[:, :, 0])[0]
    ybr[:, :, 0] = ybr[:, :, 0] - (mean / 2)
    img = cv2.cvtColor(ybr, cv2.COLOR_YCrCb2RGB)
    return img


def change_bright(img_nir, img_rgb, label, value):
    im_nir_sample = []
    im_rgb_sample = []
    label_ = []
    a, b = value
    for i in range(len(img_nir)):
        immnir = img_nir[i]
        immrgb = img_rgb[i]
        label_rgb = label[i]
        ybr = cv2.cvtColor(immrgb, cv2.COLOR_BGR2YCrCb)
        for j in range(3):
            new_nir = np.copy(immnir)
            new_rgb = np.copy(ybr)
            v = random.uniform(a, b)
            new_rgb[:, :, 0] = new_rgb[:, :, 0] * v
            new_nir[:, :, 0] = new_nir[:, :, 0] * v
            im_rgb_sample.append(cv2.cvtColor(new_rgb, cv2.COLOR_YCrCb2BGR))
            im_nir_sample.append(new_nir)
            label_.append(label_rgb)

    return np.array(im_nir_sample), np.array(im_rgb_sample), np.array(label_)


def addnoise(nir_only, rgb_only, label):
    im_nir_sample = []
    im_rgb_sample = []
    label_ = []
    shape = [256, 256, 1]
    for i in range(len(nir_only)):
        nir = nir_only[i]
        rgb = rgb_only[i]
        label_new = label[i]
        noise = np.random.normal(0, 0.3, shape)
        im_rgb_sample.append(rgb)
        im_nir_sample.append(nir)
        label_.append(label_new)

        im_rgb_sample.append(rgb)
        im_nir_sample.append(nir + noise)
        label_.append(label_new)
    return np.array(im_nir_sample), np.array(im_rgb_sample), np.array(label_)


def sample_aug(img_list, size, stride):
    img_sample = []
    # img_list.sort()
    for i in range(len(img_list)):
        imm = np.copy(img_list[i])
        for h in range(1, imm.shape[0] - size + 1, stride):
            for w in range(1, imm.shape[1] - size + 1, stride):
                sub_img = np.array(imm[h:h + size, w:w + size])
                img_sample.append(sub_img)
    return np.array(img_sample)


def _tf_fspecial_gauss(size, sigma):
    """Function to mimic the 'fspecial' gaussian MATLAB function
    """
    x_data, y_data = np.mgrid[-size // 2 + 1:size // 2 + 1, -size // 2 + 1:size // 2 + 1]

    x_data = np.expand_dims(x_data, axis=-1)
    x_data_ = np.concatenate((x_data, x_data), axis=2)
    x_data = np.concatenate((x_data, x_data_), axis=2)
    x_data = np.expand_dims(x_data, axis=-1)

    y_data = np.expand_dims(y_data, axis=-1)
    y_data_ = np.concatenate((y_data, y_data), axis=2)
    y_data = np.concatenate((y_data, y_data_), axis=2)
    y_data = np.expand_dims(y_data, axis=-1)

    x = tf.constant(x_data, dtype=tf.float32)
    y = tf.constant(y_data, dtype=tf.float32)

    g = tf.exp(-((x ** 2 + y ** 2) / (2.0 * sigma ** 2)))
    return g / tf.reduce_sum(g)


def SSIM(y_true, y_pred):
    # vars = tf.trainable_variables()
    # lossL1 = tf.add_n([tf.nn.l1_loss(v) for v in vars if 'bias' not in v.name]) * 0.001

    window = _tf_fspecial_gauss(size=11, sigma=1.5)  # window shape [size, size]
    K1 = 0.01
    K2 = 0.03
    L = 1  # depth of image (255 in case the image has a differnt scale)
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    mu1 = tf.nn.conv2d(y_true, window, strides=[1, 1, 1, 1], padding='VALID')
    mu2 = tf.nn.conv2d(y_pred, window, strides=[1, 1, 1, 1], padding='VALID')
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = tf.nn.conv2d(y_true * y_true, window, strides=[1, 1, 1, 1], padding='VALID') - mu1_sq
    sigma2_sq = tf.nn.conv2d(y_pred * y_pred, window, strides=[1, 1, 1, 1], padding='VALID') - mu2_sq
    sigma12 = tf.nn.conv2d(y_true * y_pred, window, strides=[1, 1, 1, 1], padding='VALID') - mu1_mu2
    value = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    # value = tf.reduce_mean(value)
    # L1 = K.mean(K.abs(y_pred - y_true))
    # L2 = K.mean(K.square(y_pred - y_true))
    loss = 1 - value
    return loss
