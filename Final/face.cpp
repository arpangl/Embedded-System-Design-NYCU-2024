#include <opencv2/opencv.hpp>
#include <opencv2/face.hpp>
#include <linux/fb.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cerrno>
#include <ctime>
#include <sstream>

using namespace std;
using namespace cv;
using namespace cv::face;

#define SCALE 0.5
#define RESIZE_SIZE 100
#define RECOGNIZER LBPHFaceRecognizer
#define RECOGNIZER_NAME LBPHFaceRecognizer

struct FramebufferMeta {
    uint32_t bpp = 0;          // bits_per_pixel
    uint32_t x_virtual = 0;    // xres_virtual
    uint32_t y_virtual = 0;    // yres_virtual
    uint32_t line_len = 0;     // line_length
};

FramebufferMeta fetchFramebufferMeta(const char* dev_path) {
    FramebufferMeta fb_info;

    int fdesc = open(dev_path, O_RDWR);
    if (fdesc == -1) {
        cerr << "無法開啟 framebuffer 裝置: " << dev_path << endl;
        return fb_info;
    }
    
    fb_var_screeninfo vinfo;
    fb_fix_screeninfo finfo;

    if (ioctl(fdesc, FBIOGET_VSCREENINFO, &vinfo) == -1 || ioctl(fdesc, FBIOGET_FSCREENINFO, &finfo) == -1) {
        cerr << "讀取變數參數失敗: " << dev_path << endl;
        close(fdesc);
        return fb_info;
    }

    fb_info.x_virtual = vinfo.xres_virtual;
    fb_info.y_virtual = vinfo.yres_virtual;
    fb_info.bpp       = vinfo.bits_per_pixel;
    fb_info.line_len  = finfo.line_length;

    cout << fb_info.x_virtual << endl;
    cout << fb_info.y_virtual << endl;
    cout << fb_info.bpp << endl;
    cout << fb_info.line_len << endl;
    close(fdesc);
    return fb_info;
}

int findMaxFaceIndex(const vector<Rect>& regionList) {
    int idx_max = 0;
    int largest_area = 0;
    for (int i = 0; i < static_cast<int>(regionList.size()); i++) {
        int area_calc = regionList[i].width * regionList[i].height;
        if (area_calc > largest_area) {
            largest_area = area_calc;
            idx_max = i;
        }
    }
    return idx_max;
}

void runTraining(Ptr<RECOGNIZER>& model, CascadeClassifier& detector, vector<Mat>& trainingSet, vector<int>& labelSet) {

    for (int i = 0; i < 15; i++) {
        string filename = "./313581040/" + to_string(i) + ".jpg";
        cout << "Reading... " << filename << endl;
        Mat grayscaleImg = imread(filename, IMREAD_GRAYSCALE);
        if (grayscaleImg.empty()) {
            cerr << "Read file failed: " << filename << endl;
            continue;
        }
        vector<Rect> foundFaces;
        detector.detectMultiScale(grayscaleImg, foundFaces);
        if (foundFaces.empty()) {
            cerr << "Unable to detect face on:" << filename << endl;
            continue;
        }
        Rect largestRect = foundFaces[findMaxFaceIndex(foundFaces)];
        Mat subFace = grayscaleImg(largestRect);
        resize(subFace, subFace, Size(RESIZE_SIZE, RESIZE_SIZE));
        trainingSet.push_back(subFace);
        labelSet.push_back(0);
    }

    for (int i = 0; i < 15; i++) {
        string filename = "./313581041/" + to_string(i) + ".jpg";
        cout << "Reading... " << filename << endl;
        Mat grayscaleImg = imread(filename, IMREAD_GRAYSCALE);
        if (grayscaleImg.empty()) {
            cerr << "Read file failed: " << filename << endl;
            continue;
        }
        vector<Rect> foundFaces;
        detector.detectMultiScale(grayscaleImg, foundFaces);
        if (foundFaces.empty()) {
            cerr << "Unable to detect face on:" << filename << endl;
            continue;
        }
        Rect largestRect = foundFaces[findMaxFaceIndex(foundFaces)];
        Mat subFace = grayscaleImg(largestRect);
        resize(subFace, subFace, Size(RESIZE_SIZE, RESIZE_SIZE));
        trainingSet.push_back(subFace);
        labelSet.push_back(1);
    }

    model->train(trainingSet, labelSet);
}

int main() {

    VideoCapture cam(2);
    cam.set(CAP_PROP_FRAME_WIDTH, 1280);
    cam.set(CAP_PROP_FRAME_HEIGHT, 720);
    if (!cam.isOpened()) {
        cerr << "Unable to open camera" << endl;
        return -1;
    }

    // 取得 framebuffer 資訊並開啟
    FramebufferMeta info = fetchFramebufferMeta("/dev/fb0");
    int fd = open("/dev/fb0", O_RDWR);
    if (fd == -1) {
        cerr << "Unable to open framebuffer" << endl;
        return -1;
    }

    // 根據取得的資訊計算要映射到記憶體的大小
    size_t frameSize = info.y_virtual * info.line_len;
    uint8_t* bufferPtr = static_cast<uint8_t*>(
        mmap(nullptr, frameSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
    );

    if (bufferPtr == MAP_FAILED) {
        cerr << "mmap failed" << endl;
        close(fd);
        return -1;
    }

    // 載入人臉檢測分類器
    CascadeClassifier faceDet;
    if (!faceDet.load("haarcascade_frontalface_default.xml")) {
        cerr << "Unable to load classifier xml." << endl;
        return -1;
    }

    Ptr<RECOGNIZER> rec = RECOGNIZER_NAME::create();
    vector<Mat> imagePool;
    vector<int> labelPool;

    string fileName = "face_model.xml";
    ifstream file(fileName);
    if (file.is_open()){
        cout << "Model exists, Loaded" << endl;
        rec->read(fileName);
    } else {
        cout << "Start training" << endl;
        runTraining(rec, faceDet, imagePool, labelPool);
        cout << "Training finished!" << endl;
        rec->save(fileName);
    }
    
    // 進行影像讀取和預測
    while (true) {
        Mat currentFrame;
        cam >> currentFrame;
        if (currentFrame.empty()) {
            cerr << "Failed on opening cam." << endl;
            break;
        }

        // 轉灰階
        Mat grayMat;
        cvtColor(currentFrame, grayMat, COLOR_BGR2GRAY);

        // 縮小尺寸加快人臉偵測
        Mat scaledMat;
        resize(grayMat, scaledMat, Size(), SCALE, SCALE);

        // 偵測人臉
        vector<Rect> faceCandidates;
        faceDet.detectMultiScale(scaledMat, faceCandidates, 1.25, 2);

        if (!faceCandidates.empty()) {
            // 先以面積做排序，擷取最前面幾張
            sort(faceCandidates.begin(), faceCandidates.end(), [](const Rect& a, const Rect& b) {
                return a.area() > b.area();
            });

            double revertScale = 1 / SCALE; // 與上述縮小比例相對
            int faceCount = min(static_cast<int>(faceCandidates.size()), 5);
            for (int i = 0; i < faceCount; i++) {
                Rect faceBox = faceCandidates[i];
                faceBox.x      = static_cast<int>(faceBox.x * revertScale);
                faceBox.y      = static_cast<int>(faceBox.y * revertScale);
                faceBox.width  = static_cast<int>(faceBox.width * revertScale);
                faceBox.height = static_cast<int>(faceBox.height * revertScale);

                // 確保不超出圖像邊界
                faceBox &= Rect(0, 0, grayMat.cols, grayMat.rows);

                // 取得人臉區域並縮放
                Mat singleFace = grayMat(faceBox);
                resize(singleFace, singleFace, Size(RESIZE_SIZE, RESIZE_SIZE));

                // 執行預測
                int outLabel = -1;
                long actualLabel = -1;
                double outConfidence = 0.0;
                rec->predict(singleFace, outLabel, outConfidence);
                if (outLabel == 0){
                    actualLabel = 313581040;
                } else if (outLabel == 1){
                    actualLabel = 313581041;
                }
                // 判定結果
                if (outConfidence > 92) {
                    rectangle(currentFrame, faceBox, Scalar(255, 0, 0), 2);
                    putText(currentFrame, "?????",
                            Point(faceBox.x, faceBox.y - 10),
                            FONT_HERSHEY_SIMPLEX, 0.9, Scalar(255, 0, 0), 2);
                } else {
                    rectangle(currentFrame, faceBox, Scalar(255, 0, 0), 2);
                    putText(currentFrame, to_string(actualLabel),
                            Point(faceBox.x, faceBox.y - 10),
                            FONT_HERSHEY_SIMPLEX, 0.9, Scalar(255, 0, 0), 2);
                }

                cout << "Result: " << actualLabel 
                     << ", Confidience: " << outConfidence << endl;
            }
        }

        // 顯示 debug 用訊息
        cout << "---- new frame ----" << endl;

        // 轉換成 BGR565 後，額外做一次縮放到螢幕大小
        Mat convBGR565;
        cvtColor(currentFrame, convBGR565, COLOR_BGR2BGR565);

        Mat outputMat; 
        cout << info.x_virtual << " " << info.y_virtual << endl;
        resize(currentFrame, outputMat, Size(info.x_virtual, info.y_virtual));
        for (int y = 0; y < convBGR565.rows; y++) {
            memcpy(bufferPtr + y * info.line_len, 
                   convBGR565.ptr(y), 
                   convBGR565.cols * 2);
        }

    }

    cam.release();
    return 0;
}
