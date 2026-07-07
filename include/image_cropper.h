#ifndef IMAGE_CROPPER_H
#define IMAGE_CROPPER_H

#include <opencv2/opencv.hpp>
#include <vector>

/**
 * 对输入图像进行白板裁剪（去掉上半部分无关内容）
 * @param src 输入彩色图像 (BGR)
 * @param dst 输出裁剪后的图像
 * @return true 裁剪成功，false 未检测到白板
 */
bool cropImage(const cv::Mat& src, cv::Mat& dst);

#endif // IMAGE_CROPPER_H