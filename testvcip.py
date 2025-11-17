import cv2
import glob
import os
import numpy as np
from keras.models import load_model
from utils import Cal_SSIM, psnr
from utils import SSIM, edge1, CosineLayer
import time
import numpy as np
import keras.backend as K

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

root_path = "/media/media/a93cbdc8-0ee1-4e69-bf9c-9ecbf5625ec9/liulu/liulu1/codeforvcip/NIR_VCIP_Challenge_dataset/"
save_path = "/media/media/a93cbdc8-0ee1-4e69-bf9c-9ecbf5625ec9/liulu/liulu1/codeforvcip/NIR_VCIP_Challenge_dataset/resultcolWfusion/"
input_nir_path = root_path
input_seg_path = root_path
label_rgb_path = root_path

# input_rgb_path = glob.glob(os.path.join(input_rgbn_path, '*rgb.tiff'))
input_nir_path = glob.glob(os.path.join(input_nir_path+"/Validation/", '*nir.png'))
input_seg_path = glob.glob(os.path.join(input_seg_path+"/Segval/", '*.jpg'))
label_rgb_path = glob.glob(os.path.join(label_rgb_path+"/Validation/", '*reg.png'))
# input_rgb_path.sort()
input_nir_path.sort()
input_seg_path.sort()
label_rgb_path.sort()

model1 = load_model('wfq_col_1st_ws_rgb&nir.h5', {'SSIM': SSIM,
                                                      'edge1': edge1, 'mean_squared_error': 'mean_squared_error'})
model2 = load_model('wfq_col&fusion2nd.h5', {'SSIM': SSIM,
                                                      'edge1': edge1, 'mean_squared_error': 'mean_squared_error'})
PSNR_acum = []
SSIM_acum = []
AE_ = []
# if necessary
size = (1024, 680)





for i in range(len(input_nir_path)):
    # input_img = cv2.imread(input_rgb_path[i]).astype(np.float32)
    input_nir = cv2.imread(input_nir_path[i], 0)
    input_nir = input_nir.astype(np.float32)
    input_seg = cv2.imread(input_seg_path[i])
    input_seg = input_seg.astype(np.float32)
    # input_nir *= 1.0 / 255
    # input_seg *= 1.0 / 255
    label_img = cv2.imread(label_rgb_path[i])
    # label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2LAB)
    label_img = label_img.astype(np.float32)

    # if len(input_img.shape) == 3:
    #     input_img = input_img[:, :, 1]
    #     label_img = label_img[:, :, 1]

    label_img *= 1.0 / 255
    input_seg *= 1.0 / 255
    # input_img *= 1.0 / 255
    input_nir *= 1.0 / 255

    # input_img = np.expand_dims(input_img, axis=0)
    input_nir = np.expand_dims(input_nir, axis=0)
    input_nir = np.expand_dims(input_nir, axis=-1)
    input_seg = np.expand_dims(input_seg, axis=0)
    label_img = np.expand_dims(label_img, axis=0)

    # start = time.time()
    result = model1.predict([input_nir, input_seg])
    result  =model2.predict([input_nir,result[0]])
    # print(time.time()-start,'/n')
    output_img = result[0][0] * 255
    # result = cv2.cvtColor(result[0][0]*255, cv2.COLOR_YCrCb2BGR)
    # result = result*255
    # cv2.imwrite(save_path + 'result_L_' + str(i + 1) + '.jpg', output_img[0][0][:,:,0] * 255)
    cv2.imwrite(save_path + 'rgb_fusion_' + str(i + 1) + '.png', output_img)
    # print(label_img[0].shape,output_img[0][0].shape)
    # PSNR_acum.append(psnr(label_img, output_img[0]))
    PSNR_acum.append(psnr(label_img, result[0]))
    # SSIM_acum[0].append(Cal_SSIM(label_img, input_img)[0])
    SSIM_acum.append(Cal_SSIM(label_img, result[0])[0])
    # AE_.append(AE(label_img[0],output_img[0][0]))
    # r1,r2,r3 = str(PSNR_acum[i]), str(SSIM_acum[i]),str(AE_[i])
    # with open('result.txt','a') as file_:
    #    data = ('image{}:PSNR:{}     SSIM:{}     AE:{}'.format(i,r1,r2,r3))
    #    file_.write(data)
    #    file_.write('\n')
    print("==========================================================================", i)
    print(PSNR_acum[i], SSIM_acum[i])
psnr = sum(PSNR_acum) / len(PSNR_acum)
ssim = sum(SSIM_acum) / len(SSIM_acum)
# ae = sum(AE_)/len(AE_)

print("==========================================================================")
print(psnr)
print(ssim)
# print(ae)
