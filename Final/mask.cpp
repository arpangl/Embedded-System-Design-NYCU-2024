#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <vector>

using namespace cv;
using namespace cv::dnn;
using namespace std;

int main(int argc, char* argv[]) {
    

    if (argc < 2) {
        cerr << "Provide image path!" << endl;
        return 1;
    }

    string cfg_path = "yolov3.cfg"; 
    string weights_path = "yolov3_face_mask.weights"; 

    vector<string> labels = {"no_mask", "mask"};

    Net net = readNetFromDarknet(cfg_path, weights_path);

    string image_path = argv[1];

    Mat image = imread(image_path);
    if (image.empty()) {
        cerr << "Could not read the image: " << image_path << endl;
        return -1;
    }
    int height = image.rows;
    int width = image.cols;


    Mat blob;
    blobFromImage(image, blob, 1 / 255.0, Size(416, 416), Scalar(), true, false);
    net.setInput(blob);


    vector<String> layer_names = net.getLayerNames();
    vector<String> output_layers;
    for (int i : net.getUnconnectedOutLayers()) {
        output_layers.push_back(layer_names[i - 1]);
    }


    vector<Mat> outputs;
    net.forward(outputs, output_layers);


    vector<Rect> boxes;
    vector<float> confidences;
    vector<int> class_ids;


    for (const auto& output : outputs) {
	    for (int j = 0; j < output.rows; ++j) {
		const float* data = output.ptr<float>(j);
		float confidence = data[4];

		if (confidence > 0.1) { 
		    const float* scores = data + 5;
		    int class_id = max_element(scores, scores + labels.size()) - scores;

		    int center_x = static_cast<int>(data[0] * width);
		    int center_y = static_cast<int>(data[1] * height);
		    int box_width = static_cast<int>(data[2] * width);
		    int box_height = static_cast<int>(data[3] * height);
		    int x = center_x - box_width / 2;
		    int y = center_y - box_height / 2;

		    boxes.emplace_back(x, y, box_width, box_height);
		    confidences.push_back(confidence);
		    class_ids.push_back(class_id); 
		}
	    }
	}

    vector<int> indices;
    NMSBoxes(boxes, confidences, 0.5, 0.4, indices);


    for (int idx : indices) 
    {
        Rect box = boxes[idx];
        Scalar color = Scalar(0, 255, 0); 
        if(class_ids[idx] == 0)
        {
            color = Scalar(0, 0, 255);
        }

        rectangle(image, box, color, 2);
    }

    imwrite("output.jpg", image);

    return 0;
}
