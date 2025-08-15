# Documentation
### Face Detection and Recognition usage
#### 說明
- based on Cascade Classifier and LPBHRecognizer
- need to build opencv with opencv_contrib 
- opencv_contrib 教學網路上有，我就不附上
- 記得勾選 option 'BUILD_opencv_face'
    

#### usage
- 每人準備 15 張影像，放在與程式同一個目錄下，以各自的學號命名資料夾
- 檔案名稱為 0.jpg, 1.jpg ..., 15.jpg
- 執行 ./face
- 第一次執行時會進行訓練，第二次以後讀取到模型檔案就會直接載入


### Mask Detection
#### 說明
- based on OpenCV's DNN compatibility
- use yolov3-face-mask
- need to build opencv with 'WITH_DNN' option 網路上一樣有教學

#### usage
- 執行 ./mask <影像檔案> 
- 輸出會放在同一個目錄底下 output.jpg