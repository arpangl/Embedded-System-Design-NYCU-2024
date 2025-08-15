#include<opencv2/opencv.hpp>
#include<opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include<istream>
#include<string>

using namespace std;
using namespace cv;
using namespace dnn;

vector<string> loadClassNames(const string& file) {
    vector<string> classNames;
    ifstream ifs(file.c_str());
    string line;
    while (getline(ifs, line)) {
        classNames.push_back(line);
    }
    return classNames;
}

float confThreshold = 0.001; 
float nmsThreshold = 0.4;  
int inpWidth = 416;        
int inpHeight = 416;      

string classesFile = "coco.names";
string modelConfiguration = "yolov4-tiny.cfg";
string modelWeights = "yolov4-tiny.weights";
string inputImageFile = "input.png";
string outputImageFile = "output.png";


int main()
{

    vector<string> classNames = loadClassNames(classesFile);

    // 初始化 DNN 網路
    Net net = readNetFromDarknet(modelConfiguration, modelWeights);
    net.setPreferableBackend(DNN_BACKEND_DEFAULT);
    net.setPreferableTarget(DNN_TARGET_CPU);
    Mat frame = imread("input.png");
    if (frame.empty())
    {
        cout << "Image read error, please check again!" << endl;
    }
    
    Mat blob;
    blobFromImage(frame, blob, 1 / 255.0, Size(416, 416), Scalar(0, 0, 0), true, false);
    net.setInput(blob);

    // 執行前向傳播
    vector<Mat> outs;
    vector<String> outNames = net.getUnconnectedOutLayersNames(); // 使用 OpenCV 3.4 的 API
    net.forward(outs, outNames);

    vector<int> classIds;
    vector<float> confidences;
    vector<Rect> boxes;

    for (size_t i = 0; i < outs.size(); ++i) {
        float* data = (float*)outs[i].data;
        for (int j = 0; j < outs[i].rows; ++j, data += outs[i].cols) {
            Mat scores = Mat(1, outs[i].cols - 5, CV_32FC1, data + 5);
            Point classIdPoint;
            double confidence;
            minMaxLoc(scores, NULL, &confidence, NULL, &classIdPoint);
            if (confidence > confThreshold) {
                int centerX = static_cast<int>(data[0] * frame.cols);
                int centerY = static_cast<int>(data[1] * frame.rows);
                int width = static_cast<int>(data[2] * frame.cols);
                int height = static_cast<int>(data[3] * frame.rows);
                int left = centerX - width / 2;
                int top = centerY - height / 2;

                classIds.push_back(classIdPoint.x);
                confidences.push_back(static_cast<float>(confidence));
                boxes.push_back(Rect(left, top, width, height));
            }
        }
    }

    // 非極大值抑制 (NMS)
    vector<int> indices;
    NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

    // 繪製 Bounding Box 並輸出偵測結果
    if (indices.empty()) {
        cout << "No objects detected." << endl;
    } else {
        for (int idx : indices) {
            Rect box = boxes[idx];
            string label = classNames.empty() ? "Unknown" : classNames[classIds[idx]];
            float confidence = confidences[idx];

            // 繪製邊界框
            rectangle(frame, box, Scalar(0, 255, 0), 2);

            // 顯示類別與信心值
            string labelText = label + ": " + format("%.2f", confidence);
            int baseLine;
            Size labelSize = getTextSize(labelText, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            int top = max(box.y, labelSize.height);
            rectangle(frame, Point(box.x, top - labelSize.height),
                      Point(box.x + labelSize.width, top + baseLine), Scalar(255, 255, 255), FILLED);
            putText(frame, labelText, Point(box.x, top), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0));

            // 在終端輸出偵測結果
            cout << "Detected: " << label
                 << " | Confidence: " << confidence
                 << " | Box: ["
                 << "x: " << box.x << ", y: " << box.y
                 << ", width: " << box.width << ", height: " << box.height
                 << "]" << endl;
        }
    }

    // 儲存結果影像
    imwrite(outputImageFile, frame);
    cout << "Result saved to " << outputImageFile << endl;
    return 0;
}
