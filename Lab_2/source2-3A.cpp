
#include <fcntl.h>
#include <fstream>
#include <linux/fb.h>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <sys/ioctl.h>
#include <iostream>
#include <unistd.h>
#include <termios.h>
#include <sys/select.h>

struct framebuffer_info
{
    uint32_t bits_per_pixel;    // framebuffer depth
    uint32_t xres_virtual;      // how many pixel in a row in virtual screen
};

struct framebuffer_info get_framebuffer_info(const char *framebuffer_device_path);

// 設定圖片的顯示寬度及滑動步長
constexpr int SCREEN_WIDTH = 1920;
constexpr int IMAGE_WIDTH = 3840;
constexpr int STEP_SIZE = 100; // 每次滑動的像素數

// 用來儲存起始位置及方向
int start_x = 0;
int direction = 1; // 初始為自動向右移動

// 非阻塞鍵盤輸入
int get_key()
{
    struct termios oldt, newt;
    int ch = -1;
    fd_set fds;
    struct timeval tv;

    // 設置非阻塞模式
    tcgetattr(STDIN_FILENO, &oldt);
    newt = oldt;
    newt.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);

    // 使用 select 進行非阻塞鍵盤輸入檢查
    FD_ZERO(&fds);
    FD_SET(STDIN_FILENO, &fds);
    tv.tv_sec = 0;
    tv.tv_usec = 0; // 無等待時間，立即返回

    if (select(STDIN_FILENO + 1, &fds, NULL, NULL, &tv) > 0) {
        ch = getchar();
    }

    // 恢復原始的 terminal 設置
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    return ch;
}

int main(int argc, const char *argv[])
{
    cv::Mat image;
    cv::Size2f image_size;
    framebuffer_info fb_info = get_framebuffer_info("/dev/fb0");
    std::ofstream ofs("/dev/fb0");

    image = cv::imread("/root/picture.png");
    image_size = image.size();

    if (image.empty()) {
        std::cout << "Error: Image not loaded successfully!" << std::endl;
        return -1;
    }

    cv::cvtColor(image, image, cv::COLOR_BGR2BGR565);

    // 初次顯示圖片
    while (true)
    {
        // 輸出圖片到framebuffer
        for (int y = 0; y < image_size.height; y++)
        {
            ofs.seekp(y * fb_info.xres_virtual * fb_info.bits_per_pixel / 8);
            ofs.write(reinterpret_cast<const char*>(image.ptr(y) + start_x * fb_info.bits_per_pixel / 8), SCREEN_WIDTH * fb_info.bits_per_pixel / 8);
        }

        // 自動滑動
        start_x += direction * STEP_SIZE;
        if (start_x <= 0) {
            start_x = 0;
            direction = 1; // 達到左邊界後改為向右
        } else if (start_x >= IMAGE_WIDTH - SCREEN_WIDTH) {
            start_x = IMAGE_WIDTH - SCREEN_WIDTH;
            direction = -1; // 達到右邊界後改為向左
        }

        // 偵測按鍵
        int key = get_key();
        if (key == 'j' || key == 'J') {
            direction = -1; // 向左自動滑動
        } else if (key == 'l' || key == 'L') {
            direction = 1; // 向右自動滑動
        }

        usleep(30000); // 控制滑動速度，避免滑動過快
    }

    return 0;
}

struct framebuffer_info get_framebuffer_info(const char *framebuffer_device_path)
{
    struct framebuffer_info fb_info;
    struct fb_var_screeninfo screen_info;
    int fb_fd = open(framebuffer_device_path, O_RDWR);
    if (fb_fd == -1)
    {
        perror("Error: cannot open framebuffer device");
        exit(1);
    }

    if (ioctl(fb_fd, FBIOGET_VSCREENINFO, &screen_info))
    {
        perror("Error reading variable information");
        exit(2);
    }

    fb_info.xres_virtual = screen_info.xres_virtual;
    fb_info.bits_per_pixel = screen_info.bits_per_pixel;

    return fb_info;
}
