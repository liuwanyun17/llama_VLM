#include "image_cropper.h"

#include <algorithm>
#include <cmath>
#include <vector>
#include <opencv2/opencv.hpp>

//参数配置
constexpr int    HSV_VAL_MIN      = 100;    // minimum V (brightness) for white/gray
constexpr int    HSV_SAT_MAX      = 35;     // maximum S (saturation) for white/gray
constexpr double DENSITY_THRESH   = 0.30;   // white-pixel ratio that counts as "white row"
constexpr int    MIN_REGION_HEIGHT = 30;     // ignore white regions shorter than this
constexpr int    SMOOTH_WINDOW    = 15;     // moving-average window for density smoothing
constexpr int    REFINE_RANGE     = 15;     // pixels around estimate to search with edges
constexpr int    CANNY_LOW        = 40;     // Canny low threshold
constexpr int    CANNY_HIGH       = 120;    // Canny high threshold
constexpr int    HOUGH_THRESH     = 80;     // HoughLinesP vote threshold
constexpr int    HOUGH_MIN_LENGTH = 200;    // minimum horizontal line length
constexpr int    HOUGH_MAX_GAP    = 30;     // max gap in a line

namespace{
//白色区域结构体

struct WhiteRun {
    int start;   // inclusive
    int end;     // exclusive
    int height() const { return end - start; } //lambda函数，计算run的高度（行数）
};


cv::Mat createWhiteMask(const cv::Mat &hsv) {
    cv::Mat mask;
    cv::inRange(hsv,
                cv::Scalar(0, 0, HSV_VAL_MIN),
                cv::Scalar(180, HSV_SAT_MAX, 255),
                mask);
    return mask;
}

std::vector<float> rowWhiteDensity(const cv::Mat &whiteMask) {
    const int rows = whiteMask.rows;
    const int cols = whiteMask.cols;
    std::vector<float> density(rows, 0.0f); //用于存储每行的白色像素密度

    // Count non-zero pixels per row
    for (int y = 0; y < rows; ++y) {
        int count = 0;
        const uchar *rowPtr = whiteMask.ptr<uchar>(y); //？
        for (int x = 0; x < cols; ++x) {
            if (rowPtr[x]) ++count;//非零像素计数器增加
        }
        density[y] = static_cast<float>(count) / cols;//计算每行的白色像素密度（白色像素数除以总列数）
    }
    return density;//返回每行的白色像素密度向量
}

std::vector<float> smoothSignal(const std::vector<float> &sig, int window) {
    const int n = static_cast<int>(sig.size()); //信号长度
    std::vector<float> out(n, 0.0f); //输出平滑后的信号
    const int half = window / 2;//窗口的一半，用于确定平滑范围

    for (int i = 0; i < n; ++i) {
        int lo = std::max(0, i - half);
        int hi = std::min(n - 1, i + half);
        float sum = 0.0f;
        for (int j = lo; j <= hi; ++j) sum += sig[j];
        out[i] = sum / (hi - lo + 1);
    }
    return out;
}

std::vector<WhiteRun> findHighDensityRuns(const std::vector<float> &density) {
    std::vector<WhiteRun> runs;
    const int n = static_cast<int>(density.size());
    bool inRun = false;
    int  runStart = 0;

    for (int i = 0; i < n; ++i) {
        if (density[i] > DENSITY_THRESH) {
            if (!inRun) {
                runStart = i;
                inRun = true;
            }
        } else {
            if (inRun) {
                runs.push_back({runStart, i});
                inRun = false;
            }
        }
    }
    if (inRun) {
        runs.push_back({runStart, n});
    }
    return runs;
}

WhiteRun selectWhiteBoardRun(const std::vector<WhiteRun> &runs, int imgHeight, int imgWidth) {
    const int lowerBoundary = imgHeight / 3;   // only consider runs starting below this

    // Filter: tall enough, wide white coverage, starts in lower portion
    WhiteRun best{-1, -1};
    int bestScore = 0;

    for (const auto &r : runs) {
        if (r.start < lowerBoundary) continue;        // not in the lower portion
        if (r.height() < MIN_REGION_HEIGHT) continue; // too short

        // Score = height (prefer larger regions)
        int score = r.height();
        if (score > bestScore) {
            bestScore = score;
            best = r;
        }
    }

        if (best.start < 0) {
        for (const auto &r : runs) {
            if (r.height() < MIN_REGION_HEIGHT) continue;
            if (r.height() > bestScore) {
                bestScore = r.height();
                best = r;
            }
        }
    }

    return best;
}

int refineWithEdges(const cv::Mat &gray, int estimatedRow, int imgWidth) {
    cv::Mat edges;
    cv::Canny(gray, edges, CANNY_LOW, CANNY_HIGH);

    // ROI: narrow band around the estimated row
    int roiTop  = std::max(0, estimatedRow - REFINE_RANGE);
    int roiBot  = std::min(gray.rows, estimatedRow + REFINE_RANGE);
    cv::Mat roi = edges(cv::Range(roiTop, roiBot), cv::Range::all());

    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(roi, lines, 1, CV_PI / 180,
                    HOUGH_THRESH, HOUGH_MIN_LENGTH, HOUGH_MAX_GAP);

    // Collect horizontal-ish lines
    struct HorizLine {
        int y;
        int length;
    };
    std::vector<HorizLine> hLines;

    for (const auto &l : lines) {
        int x1 = l[0], y1 = l[1] + roiTop;    // 坐标还原到原图
        int x2 = l[2], y2 = l[3] + roiTop;

        double angle = std::abs(std::atan2(y2 - y1, x2 - x1) * 180.0 / CV_PI);//计算线倾斜
        if (angle < 8.0 || angle > 172.0) {
            int len = static_cast<int>(std::hypot(x2 - x1, y2 - y1));
            hLines.push_back({(y1 + y2) / 2, len});
        }
    }

    if (hLines.empty()) {
        // No horizontal edges found — stick with the estimate
        return estimatedRow;
    }

    // Group lines by y-coordinate (±5 px)
    std::sort(hLines.begin(), hLines.end(),
              [](const HorizLine &a, const HorizLine &b) { return a.y < b.y; });

    // Merge nearby lines and sum their lengths
    struct Group { int ySum; int count; int totalLen; };
    std::vector<Group> groups;
    for (const auto &hl : hLines) {
        if (groups.empty() || hl.y - groups.back().ySum / groups.back().count > 5) {
            groups.push_back({hl.y, 1, hl.length});
        } else {
            groups.back().ySum += hl.y;
            groups.back().count += 1;
            groups.back().totalLen += hl.length;
        }
    }

    // Pick the group with the maximum total line length (most edge evidence)
    int bestY = estimatedRow;
    int bestLen = 0;
    for (const auto &g : groups) {
        if (g.totalLen > bestLen) {
            bestLen = g.totalLen;
            bestY = g.ySum / g.count;
        }
    }

    // If the refined line is too far from the estimate, revert
    if (std::abs(bestY - estimatedRow) > REFINE_RANGE + 10) {
        return estimatedRow;
    }

    return bestY;
}

}
//对外接口

bool cropImage(const cv::Mat &src, cv::Mat &dst) {
    if (src.empty()) return false;

    cv::Mat hsv;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);

    cv::Mat whiteMask = createWhiteMask(hsv);
    std::vector<float> density = rowWhiteDensity(whiteMask);
    std::vector<float> smoothDensity = smoothSignal(density, SMOOTH_WINDOW);
    std::vector<WhiteRun> runs = findHighDensityRuns(smoothDensity);
    WhiteRun boardRun = selectWhiteBoardRun(runs, src.rows, src.cols);

    if (boardRun.start < 0) {
        dst = src; // No whiteboard detected, return original
        return false;
    }
    cv::Mat gray ;
    cv::cvtColor(src, gray,cv::COLOR_BGR2GRAY);
    int refinedRow = refineWithEdges(gray, boardRun.start, src.cols);
    dst = src(cv::Range(refinedRow, src.rows), cv::Range::all()).clone();
    return true;
}