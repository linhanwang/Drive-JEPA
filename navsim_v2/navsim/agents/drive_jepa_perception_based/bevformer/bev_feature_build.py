import cv2
import numpy as np
from .transform3d import PhotoMetricDistortionMultiViewImage ,NormalizeMultiviewImage \
    ,RandomScaleImageMultiViewImage ,PadMultiViewImage
import torch

PhotoMetricDistortionMultiViewImage = PhotoMetricDistortionMultiViewImage(
    brightness_delta=32,
    contrast_range=(0.5, 1.5),
    saturation_range=(0.5, 1.5),
    hue_delta=18)
NormalizeMultiviewImage = NormalizeMultiviewImage(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
RandomScaleImageMultiViewImage = RandomScaleImageMultiViewImage(scales=[0.4])
PadMultiViewImage = PadMultiViewImage(size=None, size_divisor=32, pad_val=0)


def LoadMultiViewImageFromFiles(agent_input):
    image_result = {}

    lidar2img_rts = []
    lidar2cam_rts = []
    cam_intrinsics = []
   # image_result["camera2ego"] = []
    image_result["camera_intrinsics"] = []
    image_result["img"] = []

    for cameras in agent_input.cameras[-1:]:
        for cam in [cameras.cam_b0, cameras.cam_f0, cameras.cam_l0,cameras.cam_r0]:#, cameras.cam_l1, cameras.cam_r1 cameras.cam_l1, cameras.cam_l2, , cameras.cam_r1, cameras.cam_r2
            if cam.image is None:
                continue
            img = cam.image.astype(np.float32)

            image_result["img"].append(img)

            # obtain lidar to image transformation matrix
            lidar2cam_r = np.linalg.inv(cam.sensor2lidar_rotation)
            lidar2cam_t = cam.sensor2lidar_translation @ lidar2cam_r.T
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r.T
            lidar2cam_rt[3, :3] = -lidar2cam_t
            intrinsic = cam.intrinsics
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2img_rt = (viewpad @ lidar2cam_rt.T)
            lidar2img_rts.append(lidar2img_rt)

            cam_intrinsics.append(viewpad)
            lidar2cam_rts.append(lidar2cam_rt.T)

            # camera intrinsics
            camera_intrinsics = np.eye(4).astype(np.float32)
            camera_intrinsics[:3, :3] = cam.intrinsics
            image_result["camera_intrinsics"].append(camera_intrinsics)


    image_result.update(
        dict(
            lidar2img=lidar2img_rts,
            cam_intrinsic=cam_intrinsics,
            lidar2cam=lidar2cam_rts,
        ))

    return image_result



BEV_IMG_SCALE = 0.4  # RandomScaleImageMultiViewImage.scales[0]
BEV_IMG_PAD_DIVISOR = 32  # PadMultiViewImage.size_divisor


# camera -> (row0, row1, col0, col1) crop of the 1080x1920 frame before scaling; None = the full frame
IMAGE_LAYOUTS = {
    "surround": {"cam_b0": None, "cam_f0": None, "cam_l0": None, "cam_r0": None},
    "front3": {"cam_l0": (28, -28, 416, -416), "cam_f0": (28, -28, 0, 1920), "cam_r0": (28, -28, 416, -416)},
}


def _get_bev_feature(agent_input, training: bool=False, scale: float = BEV_IMG_SCALE, return_images: bool = False,
                     layout: str = "surround"):
    """
    img_shape and lidar2img of the last frame's b0/f0/l0/r0 cameras, bit-identical to _get_bev_feature_reference:
    both only depend on the image size and the calibration, so the normalized / resized / padded images that the
    reference builds and drops are skipped (~4 full-size float32 images per sample).
    return_images (ResNet backbone): also "camera_feature_<i>" per camera, the image cropped and resized by `scale`
    as uint8 (3, h_i, w_i), RGB as loaded, not padded; the model does the reference's normalization (to_rgb swap,
    ImageNet mean/std) and the zero padding to a multiple of 32 on the GPU. Differs from the reference only by
    resizing before normalizing (integer rounding of the resized pixels).
    layout (IMAGE_LAYOUTS): which cameras, in which order, with which crop. Cameras may differ in size: each runs
    through the backbone at its own size and the feature maps are zero padded to the largest; "img_valid" (N, 2)
    holds each camera's (h, w) after scaling and "img_shape" the common padded shape (a multiple of 32).
    """
    scale_factor = np.eye(4)
    scale_factor[0, 0] *= scale
    scale_factor[1, 1] *= scale
    valid, lidar2imgs, images = [], [], []
    crops = IMAGE_LAYOUTS[layout]
    for cameras in agent_input.cameras[-1:]:
        for name, crop in crops.items():
            cam = getattr(cameras, name)
            if cam.image is None:
                continue
            img = cam.image
            y0 = x0 = 0
            if crop is not None:
                y0, y1, x0, x1 = crop
                img = img[y0:y1, x0:x1]
                y0, x0 = y0 % cam.image.shape[0], x0 % cam.image.shape[1]
            h, w, c = img.shape
            h, w = int(h * scale), int(w * scale)
            if return_images:  # mmcv.imresize = cv2 INTER_LINEAR, as RandomScaleImageMultiViewImage
                images.append(cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1))
            valid.append((h, w))
            crop_shift = np.eye(4)  # pixel translation of the crop, on homogeneous image coordinates (u z, v z, z)
            crop_shift[0, 2] = -x0
            crop_shift[1, 2] = -y0

            # as LoadMultiViewImageFromFiles
            lidar2cam_r = np.linalg.inv(cam.sensor2lidar_rotation)
            lidar2cam_t = cam.sensor2lidar_translation @ lidar2cam_r.T
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r.T
            lidar2cam_rt[3, :3] = -lidar2cam_t
            intrinsic = cam.intrinsics
            viewpad = np.eye(4)
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            lidar2imgs.append(scale_factor @ crop_shift @ (viewpad @ lidar2cam_rt.T))

    hp, wp = (int(np.ceil(max(v[i] for v in valid) / BEV_IMG_PAD_DIVISOR)) * BEV_IMG_PAD_DIVISOR for i in (0, 1))
    features = {
        "img_shape": torch.FloatTensor([(hp, wp, 3)] * len(valid)),
        "lidar2img": torch.FloatTensor(np.stack(lidar2imgs)),
    }
    if return_images:
        for i, im in enumerate(images):
            features[f"camera_feature_{i}"] = torch.from_numpy(np.ascontiguousarray(im))
        features["img_valid"] = torch.tensor(valid, dtype=torch.int32)
    return features


def _get_bev_feature_reference(agent_input, training: bool=False):
    image_result=LoadMultiViewImageFromFiles(agent_input)
    # if training:
    #     image_result = PhotoMetricDistortionMultiViewImage(image_result)
    image_result = NormalizeMultiviewImage(image_result)
    image_result = RandomScaleImageMultiViewImage(image_result)  # 432,768
    image_result = PadMultiViewImage(image_result)  # 448,768
    imgs = [img.transpose(2, 0, 1) for img in image_result['img']]

    camera_feature = torch.tensor(np.ascontiguousarray(np.stack(imgs, axis=0)))

    features = {"camera_feature": camera_feature,
                "img_shape": torch.FloatTensor(np.stack(image_result["img_shape"])),#8,3
                "lidar2img": torch.FloatTensor(np.stack(image_result["lidar2img"]))#8,4,4
                }

    return features
