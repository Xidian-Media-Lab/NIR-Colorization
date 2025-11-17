from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from pylab import *
import tensorflow as tf
import cv2
from scipy import signal
import keras.backend as K
from keras.layers.core import Lambda


def _tf_fspecial_gauss1(size, sigma):
    """Function to mimic the 'fspecial' gaussian MATLAB function
    """
    x_data, y_data = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]

    x_data = np.expand_dims(x_data, axis=-1)
    # x_data_ = np.concatenate((x_data, x_data), axis=2)
    # x_data = np.concatenate((x_data, x_data_), axis=2)
    x_data = np.expand_dims(x_data, axis=-1)

    y_data = np.expand_dims(y_data, axis=-1)
    # y_data_ = np.concatenate((y_data, y_data), axis=2)
    # y_data = np.concatenate((y_data, y_data_), axis=2)
    y_data = np.expand_dims(y_data, axis=-1)

    x = tf.constant(x_data, dtype=tf.float32)
    y = tf.constant(y_data, dtype=tf.float32)

    g = tf.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g / tf.reduce_sum(g)


def _tf_fspecial_gauss(size, sigma):
    """Function to mimic the 'fspecial' gaussian MATLAB function
    """
    x_data, y_data = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]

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

    g = tf.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g / tf.reduce_sum(g)


def SSIM(y_true, y_pred):
    window = _tf_fspecial_gauss(size = 11, sigma = 1.5)  # window shape [size, size]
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
    value = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*
                    (sigma1_sq + sigma2_sq + C2))
    # value = tf.reduce_mean(value)
    # L1 = K.mean(K.abs(y_pred - y_true))
    loss = 1-value
    return loss


def SSIM_3(y_true, y_pred):
    window = _tf_fspecial_gauss(size = 11, sigma = 1.5)  # window shape [size, size]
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
    value = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*
                    (sigma1_sq + sigma2_sq + C2))
    # value = tf.reduce_mean(value)
    # L1 = K.mean(K.abs(y_pred - y_true))
    loss = 1-value
    return loss

def psnr(im1,im2):
    im1 = im1[0,:,:,:]
    im2 = im2[0,:,:,:]
    im1 = cv2.cvtColor(im1, cv2.COLOR_RGB2YCrCb)
    im1 = im1[:,:,1]
    im2 = cv2.cvtColor(im2, cv2.COLOR_RGB2YCrCb)
    im2 = im2[:, :, 1]
    diff = np.abs(im1 - im2)**2
    mse = diff.sum()/(im1.shape[0]*im1.shape[1])
    value = 10*np.log10(1/mse)
    # mse = np.mean((im1 - im2) ** 2)
    # if mse == 0:
    #     return 100
    # PIXEL_MAX = 1
    # return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))
    return value


def _FSpecialGauss(size, sigma):
    radius = size // 2
    offset = 0.0
    start, stop = -radius, radius + 1
    if size % 2 == 0:
        offset = 0.5
        stop -= 1
    x, y = np.mgrid[offset + start:stop, offset + start:stop]
    assert len(x) == size
    g = np.exp(-((x**2 + y**2)/(2.0 * sigma**2)))
    return g / g.sum()


def Cal_SSIM(img1, img2, max_val=1.0, filter_size=11,
             filter_sigma=1.5, k1=0.01, k2=0.03):
    if img1.shape != img2.shape:
        raise RuntimeError('Input images must have the same shape (%s vs. %s).',
                           img1.shape, img2.shape)
    if img1.ndim != 4:
        raise RuntimeError('Input images must have four dimensions, not %d',
                           img1.ndim)

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    _, height, width, _ = img1.shape

    # Filter size can't be larger than height or width of images.
    size = min(filter_size, height, width)

    # Scale down sigma if a smaller filter size is used.
    sigma = size * filter_sigma / filter_size if filter_size else 0

    if filter_size:
        window = np.reshape(_FSpecialGauss(size, sigma), (1, size, size, 1))
        mu1 = signal.fftconvolve(img1, window, mode='valid')
        mu2 = signal.fftconvolve(img2, window, mode='valid')
        sigma11 = signal.fftconvolve(img1 * img1, window, mode='valid')
        sigma22 = signal.fftconvolve(img2 * img2, window, mode='valid')
        sigma12 = signal.fftconvolve(img1 * img2, window, mode='valid')
    else:
        # Empty blur kernel so no need to convolve.
        mu1, mu2 = img1, img2
        sigma11 = img1 * img1
        sigma22 = img2 * img2
        sigma12 = img1 * img2

    mu11 = mu1 * mu1
    mu22 = mu2 * mu2
    mu12 = mu1 * mu2
    sigma11 -= mu11
    sigma22 -= mu22
    sigma12 -= mu12

    # Calculate intermediate values used by both ssim and cs_map.
    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2
    v1 = 2.0 * sigma12 + c2
    v2 = sigma11 + sigma22 + c2
    ssim = np.mean((((2.0 * mu12 + c1) * v1) / ((mu11 + mu22 + c1) * v2)))
    cs = np.mean(v1 / v2)
    return ssim, cs


def sobel_operator():
    x_data = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]  # window shape [size, size]
    y_data = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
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

    return x,y


def edge(y_true, y_pred):
    window_r,window_c=sobel_operator()
    t_r = tf.nn.conv2d(y_true, window_r, strides=[1, 1, 1, 1], padding='VALID')
    t_c = tf.nn.conv2d(y_true, window_c, strides=[1, 1, 1, 1], padding='VALID')
    t = K.abs(t_r) * 0.5+ K.abs(t_c) * 0.5

    y_r = tf.nn.conv2d(y_pred, window_r, strides=[1, 1, 1, 1], padding='VALID')
    y_c = tf.nn.conv2d(y_pred, window_c, strides=[1, 1, 1, 1], padding='VALID')
    y = K.abs(y_r) * 0.5 + K.abs(y_c) * 0.5
    # value = tf.reduce_mean(value)
    L1 = K.mean(K.abs(t-y))
    return L1


def edge1(y_true, y_pred):
    window_r,window_c=sobel_operator()
    t_r = tf.nn.conv2d(y_true, window_r, strides=[1, 1, 1, 1], padding='VALID')
    t_c = tf.nn.conv2d(y_true, window_c, strides=[1, 1, 1, 1], padding='VALID')
    t = K.abs(t_r) * 0.5+ K.abs(t_c) * 0.5

    y_r = tf.nn.conv2d(y_pred, window_r, strides=[1, 1, 1, 1], padding='VALID')
    y_c = tf.nn.conv2d(y_pred, window_c, strides=[1, 1, 1, 1], padding='VALID')
    y = K.abs(y_r) * 0.5 + K.abs(y_c) * 0.5
    # value = tf.reduce_mean(value)
    L2 = K.mean(K.square(t-y))
    return L2




def _cosine(x):
    dot1 = K.batch_dot(x[0], x[1], axes=1)
    dot2 = K.batch_dot(x[0], x[0], axes=1)
    dot3 = K.batch_dot(x[1], x[1], axes=1)
    max_ = K.maximum(K.sqrt(dot2 * dot3), K.epsilon())
    return dot1 / max_

# def CosineLayer(y_true, y_pred):
#     output_shape = (1,)
#     value = Lambda(_cosine,
#             output_shape=output_shape)([y_true, y_pred])
#     return value

class CosineLayer():

    def __call__(self, x1, x2):
        def _cosine(x):
            dot1 = K.batch_dot(x[0], x[1], axes=1)
            dot2 = K.batch_dot(x[0], x[0], axes=1)
            dot3 = K.batch_dot(x[1], x[1], axes=1)
            max_ = K.maximum(K.sqrt(dot2 * dot3), K.epsilon())
            return dot1 / max_

        output_shape = (1,)
        value = Lambda(
            _cosine,
            output_shape=output_shape)([x1, x2])
        return value

def image_similarity_vectors_via_numpy(image1, image2):
    # image1 = get_thum(image1)
    # image2 = get_thum(image2)
    images = [image1, image2]
    vectors = []
    norms = []
    for image in images:
        vector = []
        for pixel_tuple in image.getdata():
            vector.append(average(pixel_tuple))
        vectors.append(vector)
        # linalg=linear（线性）+algebra（代数），norm则表示范数
        # 求图片的范数？？
        norms.append(linalg.norm(vector, 2))
    a, b = vectors
    a_norm, b_norm = norms
    # dot返回的是点积，对二维数组（矩阵）进行计算
    res = dot(a / a_norm, b / b_norm)
    return res